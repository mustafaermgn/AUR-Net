"""Evaluate locked checkpoints with a validation-calibrated prediction pipeline."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from aur_net.data.dataset import AURDataset
from aur_net.engine.evaluation_data import HeldOutImages, StressedImages, read_rows, study_probabilities
from aur_net.engine.vindr_cache import verified_vindr
from aur_net.engine.experiment import atomic_json, dataset_specs, predict
from aur_net.engine.inference import draw_probabilities, fit_temperature, summarize_draws, validation_guard
from aur_net.metrics.metric_vector import CLASSES
from aur_net.metrics.bootstrap_engine import run_multilabel_bootstrap
from aur_net.metrics.bootstrap_intervals import integrate_bootstrap_intervals
from aur_net.metrics.paired_alignment import build_canonical_records
from aur_net.metrics.paired_bootstrap_engine import run_validated_paired_bootstrap
from aur_net.metrics.paired_comparison import build_paired_comparison_report
from aur_net.metrics.paired_prediction_validation import ExpectedPrediction, create_evaluation_prediction_record
from aur_net.metrics.prediction_provenance import (
    PredictionPipeline, build_prediction_identity, canonical_sha256, create_prediction_record, file_sha256,
)
from aur_net.metrics.threshold_freezing import freeze_thresholds, load_frozen_thresholds
from aur_net.metrics.unified import compute_unified_metrics
from aur_net.models.densenet import AURNet


def read_json(path):
    return json.loads(path.read_text("utf-8"))


def save_npz(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(tmp, path)


def make_loader(dataset):
    return DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)


class LockedExperiment:
    def __init__(self, config, *, device):
        self.config = config
        self.device = torch.device(device)
        self.root = Path(config["paths"]["dataset_root"])
        self.project = Path(config["paths"]["project_root"])
        self.name = config["experiment"]["name"]
        self.run = self.project / "outputs/experiments" / self.name
        self.protocol = self.run / "protocol.json"
        training = read_json(self.protocol)
        state = torch.load(self.run / "state.pt", map_location="cpu", weights_only=False)
        if not state["complete"] or state["run_hash"] != canonical_sha256(training) or training["configuration"] != config:
            raise ValueError("Expected a completed checkpoint bound to this configuration")
        self.best_epoch = state["best_epoch"]
        self.best_score = state["best_score"]
        self.samples = config["uncertainty"]["mc_samples"] or 1
        self.seed = config["training"]["seed"]
        self.policy = read_json(self.project / "configs/publication_analysis_v1.json")
        self.output = self.project / "outputs/evaluation" / self.name
        self.output.mkdir(parents=True, exist_ok=True)
        self.checkpoint = self.output / "best.pt"
        if self.checkpoint.exists():
            old = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
            if old.keys() != state["best_model"].keys() or any(
                not torch.equal(old[k], v) for k, v in state["best_model"].items()
            ):
                raise ValueError("Existing evaluation checkpoint differs from the selected model")
            del old
        else:
            tmp = self.checkpoint.with_suffix(".pt.tmp")
            torch.save(state["best_model"], tmp)
            os.replace(tmp, self.checkpoint)
        self.model = AURNet(config, pretrained=False)
        self.model.load_state_dict(state["best_model"])
        self.model.to(self.device).eval()
        del state
        self.spec = dataset_specs(config)
        prior = read_json(self.root / "environment_reports/paired_bootstrap_final_acceptance_v1.json")
        self.guard = validation_guard(self.root, prior["verified_file_hashes"], config["data"]["validate_images"])
        self.threshold_policy = file_sha256(self.project / "configs/threshold_optimization_contract_v1.json")

    def _identify(self):
        return build_prediction_identity(
            experiment_id=self.name, checkpoint_path=self.checkpoint, configuration_path=self.protocol,
            pipeline=PredictionPipeline("mc_dropout" if self.samples > 1 else "deterministic",
                                        "temperature_scaling" if self.calibration_path else "uncalibrated",
                                        self.samples, self.seed,
                                        file_sha256(self.calibration_path) if self.calibration_path else None),
            calibration_path=self.calibration_path,
        )

    def bind_validation(self):
        self.calibration_path = (self.output / "temperature.json"
                                 if self.config["uncertainty"]["temperature_scaling_enabled"] else None)
        self.temperature = 1.
        saved = self.output / "validation.json"
        if saved.is_file():
            manifest = read_json(saved)
            if self.calibration_path:
                self.temperature = read_json(self.calibration_path)["temperature"]
            self.identity = self._identify()
            if manifest["identity"] != self.identity.to_dict() or manifest["analysis_policy_sha256"] != canonical_sha256(self.policy):
                raise ValueError("Saved validation binding differs from the current pipeline")
            self.validation_sha = manifest["prediction_record"]["record_sha256"]
            self.frozen = load_frozen_thresholds(self.output / "thresholds.json", expected_identity=self.identity,
                expected_policy_sha256=self.threshold_policy, expected_record_sha256=self.validation_sha,
                expected_artifact_sha256=manifest["threshold_artifact_sha256"])
            self.thresholds = np.array(self.frozen.thresholds)
            return
        dataset = AURDataset(self.config, self.spec, split="validate")
        try:
            val = predict(self.model, make_loader(dataset), self.device, samples=self.samples, seed=self.seed)
        finally:
            dataset.close()
        raw = draw_probabilities(val["logits"], 1.).mean(axis=1)
        self.guard.verify(split="validate", indices=val["indices"], targets=val["targets"],
                          probabilities=raw, evaluation_mask=val["mask"])
        if self.calibration_path:
            cal = fit_temperature(val, self.guard, self.policy["temperature_bounds"])
            self.temperature = cal["temperature"]
            atomic_json(self.calibration_path, cal)
        probs = draw_probabilities(val["logits"], self.temperature).mean(axis=1)
        self.identity = self._identify()
        validation_record = create_prediction_record(guard=self.guard, identity=self.identity, split="validate",
            indices=val["indices"], targets=val["targets"], evaluation_mask=val["mask"], probabilities=probs)
        self.validation_sha = validation_record.record_sha256
        self.frozen = freeze_thresholds(validation_record, guard=self.guard, expected_identity=self.identity,
                                        optimization_policy_sha256=self.threshold_policy)
        self.thresholds = np.array(self.frozen.thresholds)
        atomic_json(self.output / "thresholds.json", self.frozen.to_dict())
        atomic_json(self.output / "validation.json", {
            "identity": self.identity.to_dict(), "prediction_record": validation_record.to_dict(),
            "threshold_artifact_sha256": self.frozen.artifact_sha256,
            "selected_epoch": self.best_epoch, "selection_macro_ap": self.best_score,
            "analysis_policy_sha256": canonical_sha256(self.policy),
        })

    def infer(self, dataset):
        result = predict(self.model, make_loader(dataset), self.device, samples=self.samples, seed=self.seed)
        raw = draw_probabilities(result["logits"], 1.).mean(axis=1)
        probability, uncertainty = summarize_draws(draw_probabilities(result["logits"], self.temperature))
        return result, raw, probability, uncertainty

    def evaluate(self, cohort, *, external=None):
        if cohort == "external":
            with verified_vindr(self.root) as (dataset, _, digest):
                return self._evaluate(cohort, dataset=dataset, input_binding={"vindr_integrity_sha256": digest})
        return self._evaluate(cohort, dataset=None, input_binding={})

    def _evaluate(self, cohort, *, dataset, input_binding):
        output = self.output / cohort
        receipt = output / "complete.json"
        if receipt.exists():
            prior = read_json(receipt)
            if (prior["identity"] != self.identity.sha256 or prior["analysis_policy_sha256"] != canonical_sha256(self.policy)
                or any(prior.get(key) != value for key, value in input_binding.items())
                or not all(file_sha256(output / name) == sha for name, sha in prior["files"].items())):
                raise ValueError("Saved evaluation receipt mismatch")
            return
        if cohort == "internal":
            dataset = AURDataset(self.config, self.spec, split="test")
            meta = read_rows(self.root / "processed_224_v1/metadata.csv")
            rows = [meta[i] for i in dataset.indices]
            source_indices = dataset.indices
        else:
            if dataset is None:
                dataset = HeldOutImages(self.root, cohort)
            rows = dataset.rows
            source_indices = np.arange(len(rows))
        try:
            prediction, raw, probs, uncertainty = self.infer(dataset)
            np.testing.assert_array_equal(prediction["indices"], source_indices)
            y, mask = prediction["targets"], prediction["mask"]
            ids = np.array([r["image_id" if cohort == "external" else "dicom_id"] for r in rows])
            patients = ids if cohort == "external" else np.array([r["subject_id"] for r in rows])
            output.mkdir(exist_ok=True)
            registered = {"internal": "mimic_internal_test", "expert": "mimic_expert_image", "external": "vindr_external"}
            self.record_metrics(output, registered[cohort], ids, patients, y, mask, probs,
                                "consensus_image_labels" if cohort == "external" else "explicit_positive_negative_only")
            before = compute_unified_metrics(y, raw, mask, self.thresholds)
            after = compute_unified_metrics(y, probs, mask, self.thresholds)
            atomic_json(output / "calibration_and_uncertainty.json", {
                "mean_predictive_uncertainty_by_class": {key: dict(zip(CLASSES, array.mean(axis=0).tolist()))
                                                        for key, array in uncertainty.items()} if self.samples > 1 else None,
                "uncertainty_population": "all evaluation images", "mc_samples": self.samples,
                "macro_calibration_before_and_after": {key: [before.get_macro(key).to_dict()["value"],
                    after.get_macro(key).to_dict()["value"]] for key in ("brier_score", "ece", "nll")},
            })
            if cohort == "internal":
                self.internal_secondary(output, dataset, rows, y, mask, probs)
            if cohort == "expert":
                self.expert_studies(output, probs, rows)
            atomic_json(receipt, {**input_binding, "identity": self.identity.sha256, "analysis_policy_sha256": canonical_sha256(self.policy),
                                  "files": {p.relative_to(output).as_posix(): file_sha256(p)
                                            for p in sorted(output.rglob("*")) if p.is_file() and p != receipt}})
        finally:
            if isinstance(dataset, AURDataset):
                dataset.close()

    def record_metrics(self, output, name, ids, patients, targets, mask, probs, policy):
        output.mkdir(exist_ok=True)
        canonical = build_canonical_records(dataset_id=name, evaluation_policy=policy, record_ids=ids,
                                            patient_ids=patients, targets=targets, evaluation_mask=mask)
        record = create_evaluation_prediction_record(canonical, identity=self.identity, threshold_artifact=self.frozen,
            payload=dict(dataset_id=name, evaluation_policy=policy, record_ids=ids, patient_ids=patients,
                         targets=targets, evaluation_mask=mask, probabilities=probs, thresholds=self.thresholds))
        save_npz(output / "predictions.npz", record_ids=ids, patient_ids=patients, targets=targets,
                 evaluation_mask=mask, probabilities=probs)
        atomic_json(output / "metrics.json", compute_unified_metrics(targets, probs, mask, self.thresholds).to_dict())
        atomic_json(output / "record.json", {
            "dataset_id": name, "evaluation_policy": policy, "record": record.to_dict(),
            "threshold_policy_sha256": self.threshold_policy, "validation_record_sha256": self.validation_sha,
            "predictions_sha256": file_sha256(output / "predictions.npz"), "analysis_policy_sha256": canonical_sha256(self.policy),
        })

    def expert_studies(self, output, probs, rows):
        labels = self.root / "expert_test_v1/evaluation_labels_v1"
        studies = read_rows(labels / "study_manifest.csv")
        mapping = np.load(labels / "image_to_study.npy")
        if not all(rows[i]["study_id"] == studies[j]["study_id"] and rows[i]["subject_id"] == studies[j]["subject_id"]
                   for i, j in enumerate(mapping)):
            raise ValueError("Study identity mismatch")
        means = study_probabilities(probs, mapping, len(studies))
        ids = np.array([r["study_id"] for r in studies])
        patients = np.array([r["subject_id"] for r in studies])
        for policy in ("strict", *self.policy["expert_sensitivity"]):
            base = labels / "study" / policy
            self.record_metrics(output / policy, "mimic_expert_study_" + policy, ids, patients,
                                np.load(base / "targets.npy"), np.load(base / "evaluation_mask.npy"), means, policy)

    def internal_secondary(self, output, dataset, rows, y, mask, probs):
        views = np.array([row["view"] for row in rows])
        subgroups = {key: compute_unified_metrics(y[views == key], probs[views == key], mask[views == key],
                     self.thresholds).to_dict() for key in ("AP", "PA") if (views == key).any()}
        summary = {}
        for metric in ("auroc", "average_precision", "sensitivity", "specificity"):
            values = {v: result["macro"][metric]["value"] for v, result in subgroups.items()}
            if len(values) == 2 and all(x is not None for x in values.values()):
                worst = min(values, key=values.get)
                summary[metric] = {"lower_view": worst, "absolute_gap": abs(values["AP"] - values["PA"])}
        atomic_json(output / "projection_subgroups.json", {"groups": subgroups, "macro_gaps": summary})
        clean = compute_unified_metrics(y, probs, mask, self.thresholds)
        stress = {}
        for kind in ("gamma", "noise"):
            stressed = StressedImages(dataset, kind, self.policy["stress_tests"])
            prediction, _, other, _ = self.infer(stressed)
            np.testing.assert_array_equal(prediction["indices"], dataset.indices)
            metrics = compute_unified_metrics(y, other, mask, self.thresholds)
            stress[kind] = {
                "macro_auroc_drop": clean.secondary_metric - metrics.secondary_metric,
                "macro_ap_drop": clean.primary_metric - metrics.primary_metric,
                "mean_absolute_prediction_drift": float(np.abs(probs - other).mean()),
                "per_class_mean_absolute_drift": np.abs(probs - other).mean(axis=0).tolist(),
            }
        atomic_json(output / "stress_tests.json", stress)
        if self.model.anatomy:
            with_masks = AURDataset(self.config, self.spec, split="test", include_anatomy=True)
            try:
                with torch.inference_mode():
                    values = []
                    for batch in make_loader(with_masks):
                        _, organs = self.model.encode(batch["image"].to(self.device), organs=True)
                        pred = organs.cpu() >= 0
                        truth = batch["anatomy_masks"].bool()
                        intersection = (pred & truth).sum((-1, -2))
                        size = pred.sum((-1, -2)) + truth.sum((-1, -2))
                        present = truth.any(dim=(-1, -2))
                        values.append(torch.stack((2*intersection/size.clamp_min(1),
                                                   intersection/(size-intersection).clamp_min(1), present), -1))
                    array = torch.cat(values).numpy()
                organs = {}
                for i, name in enumerate(self.config["data"]["organs"]):
                    valid = array[:, i, 2].astype(bool)
                    organs[name] = {"nonempty_references": int(valid.sum()),
                                    "dice": float(array[valid, i, 0].mean()) if valid.any() else None,
                                    "iou": float(array[valid, i, 1].mean()) if valid.any() else None}
                atomic_json(output / "anatomy.json", {"reference": "CheXmask pseudo-masks", "organs": organs})
            finally:
                with_masks.close()


def evaluation_records(root, cohort):
    if cohort == "internal":
        metadata = read_rows(root / "processed_224_v1/metadata.csv")
        index = np.load(root / "labels_v1/test_indices.npy")
        rows = [metadata[i] for i in index]
        y = np.load(root / "labels_v1/evaluation_targets.npy")[index]
        mask = np.load(root / "labels_v1/evaluation_mask.npy")[index]
        name, policy, key = "mimic_internal_test", "explicit_positive_negative_only", "dicom_id"
    elif cohort == "external":
        rows = read_rows(root / "vindr_external_v1/vindr_test_manifest.csv")
        y = np.array([[int(r[c]) for c in CLASSES] for r in rows], dtype=np.uint8)
        mask = np.ones_like(y, dtype=bool)
        name, policy, key = "vindr_external", "consensus_image_labels", "image_id"
    elif cohort.startswith("expert/"):
        policy = cohort.split("/")[1]
        if policy not in ("strict", "no_finding_extended", "unmentioned_negative"):
            raise ValueError("Unknown expert study policy")
        base = root / "expert_test_v1/evaluation_labels_v1"
        rows = read_rows(base / "study_manifest.csv")
        y = np.load(base / "study" / policy / "targets.npy")
        mask = np.load(base / "study" / policy / "evaluation_mask.npy")
        name, key = "mimic_expert_study_" + policy, "study_id"
    else:
        raise ValueError("Unknown paired evaluation cohort")
    return build_canonical_records(dataset_id=name, evaluation_policy=policy,
        record_ids=np.array([r[key] for r in rows]), patient_ids=np.array([r[key if cohort == "external" else "subject_id"] for r in rows]),
        targets=y, evaluation_mask=mask)


def verified_input(experiment, cohort, canonical):
    folder = experiment.output / cohort
    if cohort == "external":
        with verified_vindr(experiment.root) as (_, _, digest):
            receipt = read_json(folder / "complete.json")
            if receipt.get("vindr_integrity_sha256") != digest or receipt["identity"] != experiment.identity.sha256:
                raise ValueError("Dış tahminler güncel VinDr girdileriyle uyuşmuyor")
    manifest = read_json(folder / "record.json")
    npz = folder / "predictions.npz"
    if file_sha256(npz) != manifest["predictions_sha256"] or manifest["analysis_policy_sha256"] != canonical_sha256(experiment.policy):
        raise ValueError("Evaluation predictions or policy changed")
    with np.load(npz, allow_pickle=False) as f:
        payload = dict(dataset_id=manifest["dataset_id"], evaluation_policy=manifest["evaluation_policy"],
                       thresholds=experiment.thresholds, **{k: f[k] for k in f.files})
    record = create_evaluation_prediction_record(canonical, identity=experiment.identity,
                                                 threshold_artifact=experiment.frozen, payload=payload)
    expected = ExpectedPrediction(identity=experiment.identity, threshold_policy_sha256=experiment.threshold_policy,
        validation_record_sha256=experiment.validation_sha, threshold_artifact_sha256=experiment.frozen.artifact_sha256,
        evaluation_record_sha256=manifest["record"]["record_sha256"])
    return dict(record=record, expected=expected, threshold_artifact=experiment.frozen, checkpoint_path=experiment.checkpoint,
                configuration_path=experiment.protocol, calibration_path=experiment.calibration_path)


def compare_models(candidate, reference, cohort):
    canonical = evaluation_records(candidate.root, cohort)
    left = verified_input(candidate, cohort, canonical)
    right = verified_input(reference, cohort, canonical)
    folder = candidate.project / "outputs/reports/held_out"
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / f"{candidate.name}_vs_{reference.name}_{cohort.replace('/', '_')}.json"
    if destination.exists():
        existing = read_json(destination)
        if (existing["candidate_record_sha256"] == left["expected"].evaluation_record_sha256 == left["record"].record_sha256
            and existing["reference_record_sha256"] == right["expected"].evaluation_record_sha256 == right["record"].record_sha256
            and existing["analysis_policy_sha256"] == canonical_sha256(candidate.policy)):
            return destination
        raise ValueError("A different paired result already exists")
    engine = run_validated_paired_bootstrap(canonical, candidate=left, reference=right)
    report = build_paired_comparison_report(engine, candidate=left["record"], reference=right["record"])
    report["analysis_policy_sha256"] = canonical_sha256(candidate.policy)
    report["sampling_unit"] = "image" if cohort == "external" else "patient"
    if canonical.dataset_id != candidate.policy["primary_population"]:
        for item in report["intervals"]:
            if item["contrast_role"] == "primary":
                item["contrast_role"] = "secondary"
    atomic_json(destination, report)
    return destination


def absolute_intervals(experiment, cohort):
    canonical = evaluation_records(experiment.root, cohort)
    bound = verified_input(experiment, cohort, canonical)
    record = bound["record"]
    if bound["expected"].evaluation_record_sha256 != record.record_sha256:
        raise ValueError("Standalone interval prediction record changed")
    path = experiment.output / cohort / "absolute_intervals.json"
    if path.exists():
        saved = read_json(path)
        if saved["evaluation_record_sha256"] != record.record_sha256:
            raise ValueError("Existing absolute interval source differs")
        return path
    pred = record.prediction
    engine = run_multilabel_bootstrap(canonical.targets, pred.probabilities, canonical.evaluation_mask,
                                      canonical.patient_ids, thresholds=pred.thresholds)
    result = integrate_bootstrap_intervals(engine).to_dict()
    result.update(evaluation_record_sha256=record.record_sha256, dataset_id=canonical.dataset_id,
                  sampling_unit="image" if cohort == "external" else "patient", seed=engine.seed)
    atomic_json(path, result)
    return path
