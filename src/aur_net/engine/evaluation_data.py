"""Read held-out expert images and the complete external cohort in manifest order."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pydicom
from pydicom.pixels import apply_modality_lut
import torch
from torch.utils.data import Dataset

from aur_net.data.transforms import IMAGENET_MEAN, IMAGENET_STD, image_to_tensor
from aur_net.metrics.metric_vector import CLASSES
from aur_net.metrics.prediction_provenance import file_sha256


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def vindr_image(path):
    ds = pydicom.dcmread(path)
    raw = ds.pixel_array
    if raw.ndim != 2 or ds.PhotometricInterpretation not in ("MONOCHROME1", "MONOCHROME2"):
        raise ValueError("Expected a single monochrome projection")
    valid = np.ones(raw.shape, dtype=bool)
    if "PixelPaddingValue" in ds:
        pad = int(ds.PixelPaddingValue)
        limit = int(getattr(ds, "PixelPaddingRangeLimit", pad))
        valid = (raw < min(pad, limit)) | (raw > max(pad, limit))
    if not valid.any():
        raise ValueError("External image contains only padding")
    data = apply_modality_lut(raw, ds)
    lo, hi = np.percentile(data[valid], [0.5, 99.5])
    if not hi > lo:
        raise ValueError("Constant external image intensity range")
    image = np.clip((data.astype(np.float32) - lo) / (hi - lo), 0, 1)
    if ds.PhotometricInterpretation == "MONOCHROME1":
        image = 1 - image
    image[~valid] = 0
    height, width = image.shape
    side = max(height, width)
    top, left = (side - height) // 2, (side - width) // 2
    square = np.zeros((side, side), dtype=np.uint8)
    square[top:top+height, left:left+width] = np.rint(image * 255).astype(np.uint8)
    return cv2.resize(square, (224, 224), interpolation=cv2.INTER_AREA), (height, width, top, left, side)


class HeldOutImages(Dataset):
    def __init__(self, root, cohort, *, external=None):
        self.cohort = cohort
        self.root = Path(root)
        if cohort == "expert":
            base = self.root / "expert_test_v1"
            self.rows = read_rows(base / "processed_224_v1/expert_processed_manifest.csv")
            self.sources = {
                "main": np.load(self.root / "processed_224_v1/images.npy", mmap_mode="r"),
                "expert_new": np.load(base / "processed_224_v1/expert_new_images.npy", mmap_mode="r"),
            }
            labels = base / "evaluation_labels_v1/image/strict"
            self.targets = np.load(labels / "targets.npy")
            self.mask = np.load(labels / "evaluation_mask.npy")
            assert all(int(r["expert_index"]) == i for i, r in enumerate(self.rows))
        elif cohort == "external":
            self.external = Path(external) if external else self.root.parent / "VinDr-CXR"
            manifest = self.root / "vindr_external_v1/vindr_test_manifest.csv"
            self.rows = read_rows(manifest)
            if len(self.rows) != 3000 or len({r["image_id"] for r in self.rows}) != 3000:
                raise ValueError("Unexpected external test manifest")
            cache = self.root / "project/outputs/preprocessing/vindr"
            receipt = cache / "integrity.json"
            self.cached_images = None
            if receipt.is_file():
                approved = json.loads(receipt.read_text("utf-8"))
                if not approved["complete"]:
                    raise FileNotFoundError("VinDr-CXR preparation is incomplete")
                expected = {"manifest": file_sha256(manifest), "analysis": file_sha256(self.root / "project/configs/publication_analysis_v1.json"),
                            "conversion_source": file_sha256(Path(__file__))}
                if approved["binding"] != expected or file_sha256(cache / "images.npy") != approved["images_sha256"]:
                    raise ValueError("VinDr-CXR preparation digest mismatch")
                self.cached_images = np.load(cache / "images.npy", mmap_mode="r")
            elif not all((self.external / r["relative_path"]).is_file() for r in self.rows):
                raise FileNotFoundError("Incomplete VinDr-CXR test cohort")
            self.targets = np.array([[int(r[k]) for k in CLASSES] for r in self.rows], dtype=np.uint8)
            if not np.isin(self.targets, [0, 1]).all():
                raise ValueError("Nonbinary external reference labels")
            self.mask = np.ones_like(self.targets, dtype=bool)
        else:
            raise ValueError(f"Unknown evaluation population {cohort}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if self.cohort == "expert":
            image = self.sources[row["image_source"]][int(row["source_index"])]
        elif self.cached_images is not None:
            image = self.cached_images[index]
        else:
            image, _ = vindr_image(self.external / row["relative_path"])
        return {"image": image_to_tensor(image), "array_index": index,
                "evaluation_targets": torch.from_numpy(self.targets[index].copy()),
                "evaluation_mask": torch.from_numpy(self.mask[index].copy())}


def study_probabilities(image_probs, mapping, n_studies):
    mapping = np.asarray(mapping)
    if mapping.shape != (len(image_probs),) or mapping.dtype.kind not in "iu" or (
        mapping.min() < 0 or mapping.max() >= n_studies
    ):
        raise ValueError("Invalid image-to-study map")
    counts = np.bincount(mapping, minlength=n_studies)
    if np.any(counts == 0):
        raise ValueError("Study missing from inference")
    sums = np.zeros((n_studies, image_probs.shape[1]), dtype=np.float64)
    np.add.at(sums, mapping, image_probs)
    return sums / counts[:, None]


class StressedImages(Dataset):
    def __init__(self, dataset, kind, policy):
        self.dataset, self.kind, self.policy = dataset, kind, policy
        self.mean = torch.tensor(IMAGENET_MEAN)[:, None, None]
        self.std = torch.tensor(IMAGENET_STD)[:, None, None]

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        batch = self.dataset[i]
        gray = (batch["image"][:1] * self.std[:1] + self.mean[:1]).clamp(0, 1)
        if self.kind == "gamma":
            gray = gray.pow(self.policy["gamma_exponent"])
        elif self.kind == "noise":
            rng = torch.Generator().manual_seed(self.policy["noise_seed"] + int(batch["array_index"]))
            gray = (gray + self.policy["gaussian_standard_deviation_unit_range"] *
                    torch.randn(gray.shape, generator=rng)).clamp(0, 1)
        else:
            raise ValueError(f"Unknown perturbation {self.kind}")
        return {**batch, "image": (gray - self.mean) / self.std}
