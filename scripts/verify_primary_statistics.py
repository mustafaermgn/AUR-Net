"""Independent weighted-rank reference for the macro AP and AUROC paired intervals."""

import argparse
import json
from pathlib import Path
from statistics import quantiles

import numpy as np

from aur_net.engine.experiment import atomic_json
from aur_net.metrics.prediction_provenance import file_sha256


def rank_order(y, scores, mask):
    rows = np.flatnonzero(mask)
    order = rows[np.argsort(-scores[rows], kind="stable")]
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order]) != 0) + 1]
    return order, y[order].astype(bool), starts


def ranking(weights, order):
    rows, labels, starts = order
    if rows.size == 0:
        return np.full(2, np.nan)
    w = weights[rows]
    pos = np.add.reduceat(w * labels, starts)
    neg = np.add.reduceat(w * ~labels, starts)
    total_p, total_n = pos.sum(), neg.sum()
    if not total_p or not total_n:
        return np.full(2, np.nan)
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    # Each tie block contributes its positive recall increment at its own precision.
    ap = np.sum(pos * tp / np.maximum(tp + fp, 1)) / total_p
    # Count correctly ordered positive-negative pairs and award half credit to ties.
    auc = np.sum(neg * (tp - 0.5 * pos)) / (total_p * total_n)
    return np.array([ap, auc])


def verify(project, cohort):
    a, b = "e07_aur_net", "e00_baseline"
    inputs = [project / "outputs/evaluation" / model / cohort / "predictions.npz" for model in (a, b)]
    with np.load(inputs[0]) as left, np.load(inputs[1]) as right:
        for key in ("record_ids", "patient_ids", "targets", "evaluation_mask"):
            np.testing.assert_array_equal(left[key], right[key])
        patients = left["patient_ids"].tolist()
        y, mask = left["targets"], left["evaluation_mask"]
        reference = [[rank_order(y[:, j], predictions["probabilities"][:, j], mask[:, j])
                      for j in range(y.shape[1])] for predictions in (left, right)]
    cluster_ids = {k: i for i, k in enumerate(dict.fromkeys(patients))}
    membership = np.array([cluster_ids[p] for p in patients])
    rng = np.random.Generator(np.random.PCG64(42))
    def per_class(w):
        return np.array([[ranking(w, order) for order in model] for model in reference])
    original = per_class(np.ones(len(y), dtype=np.int64))
    supported = np.isfinite(original).all(axis=(0, 2))
    original_diff = (original[0] - original[1])[supported].mean(axis=0)
    replicates = np.empty((2000, 2))
    n = len(cluster_ids)
    for k in range(2000):
        sampled = rng.integers(0, n, size=n, dtype=np.int64)
        values = per_class(np.bincount(sampled, minlength=n)[membership])
        replicates[k] = (values[0] - values[1])[supported].mean(axis=0)
    tag = cohort.replace("/", "_")
    path = project / "outputs/reports/held_out" / f"{a}_vs_{b}_{tag}.json"
    report = json.loads(path.read_text("utf-8"))
    errors, checks = [], {}
    for j, key in enumerate(("macro/average_precision", "macro/auroc")):
        row = next(row for row in report["intervals"] if row["key"] == key)
        interval = row["interval"]
        valid = replicates[np.isfinite(replicates[:, j]), j].tolist()
        errors.append(abs(original_diff[j] - interval["point_estimate"]))
        assert len(valid) == interval["valid_replicates"]
        assert interval["defined"] == (len(valid) >= 1900)
        if interval["defined"]:
            limits = quantiles(valid, n=40, method="inclusive")
            errors.extend([abs(interval["lower"] - limits[0]), abs(interval["upper"] - limits[-1])])
        else:
            assert interval["lower"] is None and interval["upper"] is None
        checks[key] = {"valid_pairs": len(valid), "point_difference": float(original_diff[j])}
    assert max(errors) <= 1e-12
    audit = {"passed": True, "cohort": cohort, "source_sha256": file_sha256(path),
             "prediction_sha256": [file_sha256(p) for p in inputs], "clusters": n, "records": len(y),
             "checks": checks, "max_absolute_error": max(errors), "absolute_tolerance": 1e-12}
    atomic_json(project.parent / "environment_reports" / f"independent_real_comparison_{tag}_v1.json", audit)
    print(cohort, n, max(errors), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohorts", nargs="+")
    for cohort in parser.parse_args().cohorts:
        verify(Path(__file__).resolve().parents[1], cohort)
