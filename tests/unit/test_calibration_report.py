import json
from pathlib import Path

import pytest

from aur_net.metrics.prediction_provenance import file_sha256


def test_report_verifies_study_level_input(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from build_calibration_report import read_metrics

    model = "e00_baseline"
    folder = tmp_path / "outputs/evaluation" / model / "expert"
    study = folder / "strict"
    study.mkdir(parents=True)
    metrics = study / "metrics.json"
    metrics.write_text('{"sample_count": 3}', encoding="utf-8")
    record = {"record": {"identity": {"research_fixture": False, "experiment_id": model}, "identity_sha256": "model"},
              "analysis_policy_sha256": "policy", "dataset_id": "mimic_expert_study_strict"}
    (study / "record.json").write_text(json.dumps(record), encoding="utf-8")
    receipt = {"identity": "model", "analysis_policy_sha256": "policy",
               "files": {"strict/" + p.name: file_sha256(p) for p in study.iterdir()}}
    (folder / "complete.json").write_text(json.dumps(receipt), encoding="utf-8")
    assert read_metrics(tmp_path, model, "expert/strict") == {"sample_count": 3}
    metrics.write_text('{"sample_count": 4}', encoding="utf-8")
    with pytest.raises(ValueError, match="özeti"):
        read_metrics(tmp_path, model, "expert/strict")
