"""Check cohort independence and external image availability using aggregate counts."""

import argparse
from collections import Counter
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError
from aur_net.engine.experiment import atomic_json
from aur_net.metrics.prediction_provenance import file_sha256


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def audit(root, external):
    metadata = root / "processed_224_v1/metadata.csv"
    data = rows(metadata)
    expert = rows(root / "expert_test_v1/processed_224_v1/expert_processed_manifest.csv")
    images = np.load(root / "processed_224_v1/images.npy", mmap_mode="r")
    labels = root / "labels_v1"
    targets = np.load(labels / "evaluation_targets.npy")
    mask = np.load(labels / "evaluation_mask.npy")
    classes = json.loads((labels / "config.json").read_text("utf-8"))["classes"]
    prev = root / "environment_reports/paired_bootstrap_final_acceptance_v1.json"
    previous = json.loads(prev.read_text("utf-8"))
    if not previous["passed"]:
        raise ValueError("Previous acceptance failed")
    checked = previous["verified_file_hashes"]
    parts, summary = {}, {}
    assert len(data) == len(images) == len(targets) == len(mask)
    assert len({r["dicom_id"] for r in data}) == len(data)
    assert all(int(row["array_index"]) == i for i, row in enumerate(data))
    assert all(r[k].strip() for r in data + expert for k in ("subject_id", "study_id", "dicom_id"))
    for name in ("train", "validate", "test"):
        index = np.load(labels / f"{name}_indices.npy")
        ids = np.flatnonzero([r["split"] == name for r in data])
        np.testing.assert_array_equal(np.sort(index), ids)
        group = [data[i] for i in index]
        parts[name] = {k: {r[k] for r in group} for k in ("subject_id", "study_id", "dicom_id")}
        parts[name]["image_sha256"] = {hashlib.sha256(images[i]).digest() for i in index}
        summary[name] = {
            "images": len(index), "studies": len(parts[name]["study_id"]), "patients": len(parts[name]["subject_id"]),
            "views": dict(Counter(r["view"] for r in group)),
            "explicit_label_counts": {cls: {"positive": int(((targets[index, j] == 1) & mask[index, j]).sum()),
                                            "negative": int(((targets[index, j] == 0) & mask[index, j]).sum())}
                                      for j, cls in enumerate(classes)},
        }
    assert sum(v["images"] for v in summary.values()) == len(data)
    parts["expert"] = {k: {r[k] for r in expert} for k in ("subject_id", "study_id", "dicom_id")}
    extra = np.load(root / "expert_test_v1/processed_224_v1/expert_new_images.npy", mmap_mode="r")
    sources = {"main": images, "expert_new": extra}
    parts["expert"]["image_sha256"] = {hashlib.sha256(sources[r["image_source"]][int(r["source_index"])]).digest() for r in expert}
    overlap = {f"{a}/{b}": {k: len(parts[a][k] & parts[b][k]) for k in parts[a]} for a, b in combinations(parts, 2)}
    manifest = root / "vindr_external_v1/vindr_test_manifest.csv"
    ext = rows(manifest)
    assert len(ext) == len({r["image_id"] for r in ext}) == 3000
    states = Counter()
    for row in ext:
        path = external / row["relative_path"]
        if not path.is_file():
            states["missing"] += 1
            continue
        try:
            ds = pydicom.dcmread(path)
            pixels = ds.pixel_array
            if pixels.shape != (int(ds.Rows), int(ds.Columns)) or pixels.max() == pixels.min():
                raise ValueError("Invalid or constant image")
            states["decodable"] += 1
        except (OSError, InvalidDicomError, AttributeError, RuntimeError, ValueError, NotImplementedError):
            states["unreadable"] += 1
    label_hashes = {n: file_sha256(labels / n) for n in ("train_indices.npy", "validate_indices.npy",
                    "test_indices.npy", "evaluation_mask.npy", "evaluation_targets.npy")}
    assert all(checked["labels_v1/" + k] == v for k, v in label_hashes.items())
    return {"schema": "research_cohort_audit_v1", "split_summary": summary, "overlap": overlap,
            "internal_patient_study_image_disjoint": all(not any(v.values()) for key, v in overlap.items() if key != "test/expert"),
            "expert_reference": "radiologist_annotated_reports", "expert_images": len(expert),
            "expert_studies": len(parts["expert"]["study_id"]), "expert_patients": len(parts["expert"]["subject_id"]),
            "external_manifest_count": len(ext), "external_inventory": dict(states),
            "complete_external_cohort": states["decodable"] == len(ext),
            "metadata_sha256": file_sha256(metadata), "label_sha256": label_hashes,
            "external_manifest_sha256": file_sha256(manifest), "previous_acceptance_sha256": file_sha256(prev)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--external", type=Path)
    args = parser.parse_args()
    result = audit(args.root, args.external or args.root.parent / "VinDr-CXR")
    atomic_json(args.root / "environment_reports/research_cohort_audit_v1.json", result)
    print(json.dumps({k: result[k] for k in ("internal_patient_study_image_disjoint", "overlap", "external_inventory")}))
