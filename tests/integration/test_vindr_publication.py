import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian

from aur_net.engine import evaluation_data
from aur_net.engine.experiment import atomic_json
from aur_net.engine.publication import LockedExperiment, verified_input
from aur_net.engine.vindr_cache import verified_vindr
from aur_net.explainability.localization import evaluate_localization
from aur_net.metrics.metric_vector import CLASSES
from aur_net.metrics.prediction_provenance import file_sha256


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def layout(tmp_path):
    project = tmp_path / "project"
    policy = project / "configs/publication_analysis_v1.json"
    source = project / "src/aur_net/engine/evaluation_data.py"
    manifest = tmp_path / "vindr_external_v1/vindr_test_manifest.csv"
    annotations = tmp_path / "external/annotations/annotations_test.csv"
    for path in (policy, source, manifest, annotations):
        path.parent.mkdir(parents=True, exist_ok=True)
    policy.write_text("{}", encoding="utf-8")
    source.write_bytes(Path(evaluation_data.__file__).read_bytes())
    rows = [dict(image_id=str(i), relative_path=f"{i}.dcm", download_url=f"https://example.invalid/{i}",
                 **{c: int(i == 0 and c == CLASSES[0]) for c in CLASSES}) for i in range(3000)]
    write_csv(manifest, rows[0].keys(), rows)
    box = dict(image_id="0", class_name=CLASSES[0], x_min=0, x_max=4, y_min=0, y_max=2)
    write_csv(annotations, box.keys(), [box])
    atomic_json(manifest.parent / "download_config.json",
                {"manifest_sha256": file_sha256(manifest), "bbox_labels_sha256": file_sha256(annotations)})
    return tmp_path, rows


def test_prepare_identifies_repairs_and_recovers(layout, monkeypatch):
    root, _ = layout
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from prepare_vindr_test import prepare
    raw = root / "external"
    dicom = raw / "0.dcm"
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(dicom), {}, file_meta=meta, preamble=bytes(128))
    ds.Rows, ds.Columns = 2, 4
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.PixelData = np.arange(8, dtype="<u2").tobytes()
    ds.save_as(str(dicom))
    (raw / "1.dcm").write_bytes(b"incomplete")
    receipt = prepare(root / "project", raw)
    cache = root / "project/outputs/preprocessing/vindr"
    assert receipt["counts"] == {"ready": 1, "unreadable": 1, "missing": 2998}
    assert file_sha256(cache / "retry_manifest.csv") == receipt["retry_manifest_sha256"]
    retry = evaluation_data.read_rows(cache / "retry_manifest.csv")
    assert len(retry) == 2999 and retry[0]["error_type"] == "InvalidDicomError"
    with pytest.raises(FileNotFoundError, match="tamamlanmadı"):
        with verified_vindr(root):
            pytest.fail("Eksik kohort değerlendirmeye açıldı")
    (raw / "1.dcm").write_bytes(dicom.read_bytes())
    assert prepare(root / "project", raw)["counts"] == {"ready": 2, "missing": 2998}
    assert evaluation_data.read_rows(cache / "retry_manifest.csv")[0]["image_id"] == "2"


def test_localization_uses_classification_cache_and_rejects_changes(layout):
    root, rows = layout
    cache = root / "project/outputs/preprocessing/vindr"
    cache.mkdir(parents=True)
    binding = {"analysis": file_sha256(root / "project/configs/publication_analysis_v1.json"),
               "manifest": file_sha256(root / "vindr_external_v1/vindr_test_manifest.csv"),
               "conversion_source": file_sha256(Path(evaluation_data.__file__))}
    images = np.lib.format.open_memmap(cache / "images.npy", mode="w+", dtype=np.uint8, shape=(3000, 224, 224))
    images[0] = 127
    del images
    atomic_json(cache / "index.json", {"binding": binding, "files": {
        r["image_id"]: {"status": "ready", "geometry": [2, 4, 1, 0, 4]} for r in rows}})
    receipt = {"complete": True, "binding": binding, "expected_images": 3000, "counts": {"ready": 3000},
               "index_sha256": file_sha256(cache / "index.json"), "images_sha256": file_sha256(cache / "images.npy")}
    atomic_json(cache / "integrity.json", receipt)
    output = root / "evaluation"
    (output / "external").mkdir(parents=True)
    net = torch.nn.Module()
    net.features = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(2), torch.nn.Conv2d(3, 1, 1))
    net.classifier = torch.nn.Linear(1, len(CLASSES))
    with torch.no_grad():
        net.features[1].weight.zero_()
        net.features[1].bias.fill_(1)
        net.classifier.weight.fill_(1)
    exp = SimpleNamespace(root=root, output=output, identity=SimpleNamespace(sha256="model"), model=net, device="cpu")
    digest = file_sha256(cache / "integrity.json")
    atomic_json(output / "external/complete.json", {"identity": "model", "vindr_integrity_sha256": digest})
    evaluate_localization(exp, root / "external")
    result = json.loads((output / "external_localization.json").read_text("utf-8"))
    assert result["vindr_integrity_sha256"] == digest
    assert result["classes"][CLASSES[0]]["positive_annotated_images"] == 1
    assert result["classes"][CLASSES[0]]["mean_union_box_iou"] == 1
    atomic_json(output / "external/complete.json", {"identity": "model", "vindr_integrity_sha256": "older"})
    with pytest.raises(ValueError, match="VinDr"):
        verified_input(exp, "external", None)
    with pytest.raises(ValueError, match="sınıflandırma"):
        evaluate_localization(exp, root / "external")
    (cache / "index.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="indeks"):
        LockedExperiment.evaluate(exp, "external")
