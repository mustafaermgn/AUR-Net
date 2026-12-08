"""Exploratory box localization in original VinDr-CXR image coordinates."""

from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from aur_net.engine.evaluation_data import read_rows
from aur_net.engine.vindr_cache import verified_vindr
from aur_net.engine.experiment import atomic_json
from aur_net.metrics.metric_vector import CLASSES
from aur_net.metrics.prediction_provenance import file_sha256


def score_heatmap(heatmap, geometry, boxes):
    h, w, top, left, side = geometry
    heat = cv2.resize(heatmap.astype(np.float32), (side, side), interpolation=cv2.INTER_LINEAR)
    heat = heat[top:top+h, left:left+w]
    truth = np.zeros((h, w), dtype=bool)
    for x1, y1, x2, y2 in boxes:
        if not np.isfinite([x1, y1, x2, y2]).all() or not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError("Annotation outside the original image")
        truth[int(np.floor(y1)):int(np.ceil(y2)), int(np.floor(x1)):int(np.ceil(x2))] = True
    if not truth.any():
        raise ValueError("Empty box reference")
    peak = float(heat.max())
    if peak <= 0:
        return 0., 0., float(truth.mean())
    hit = bool(truth.flat[heat.argmax()])
    selected = heat >= 0.5 * peak
    return float(hit), float((selected & truth).sum() / (selected | truth).sum()), float(truth.mean())


@torch.inference_mode()
def evaluate_localization(experiment, external):
    with verified_vindr(experiment.root) as (dataset, geometry, digest):
        receipt = json.loads((experiment.output / "external/complete.json").read_text("utf-8"))
        if receipt.get("vindr_integrity_sha256") != digest or receipt["identity"] != experiment.identity.sha256:
            raise ValueError("Lokalizasyon girdileri dış sınıflandırma sonuçlarıyla uyuşmuyor")
        return _localize(experiment, Path(external), dataset, geometry, digest)


def _localize(experiment, external, dataset, geometry, digest):
    destination = experiment.output / "external_localization.json"
    annotations = external / "annotations/annotations_test.csv"
    anno_sha = file_sha256(annotations)
    expected = json.loads((experiment.root / "vindr_external_v1/download_config.json").read_text("utf-8"))
    if anno_sha != expected["bbox_labels_sha256"]:
        raise ValueError("Bounding-box annotations differ from the recorded external reference")
    if destination.is_file():
        from aur_net.engine.publication import read_json
        prior = read_json(destination)
        if (prior["identity_sha256"] == experiment.identity.sha256 and prior["annotation_sha256"] == anno_sha
                and prior.get("vindr_integrity_sha256") == digest):
            return
        raise ValueError("Localization inputs changed")
    eligible = {cls for cls in CLASSES if cls != "Pneumonia"}
    lookup = {cls.casefold(): cls for cls in eligible}
    grouped = defaultdict(lambda: defaultdict(list))
    for r in read_rows(annotations):
        cls = lookup.get(r["class_name"].casefold())
        if cls is not None:
            grouped[r["image_id"]][cls].append(tuple(float(r[key]) for key in ("x_min", "y_min", "x_max", "y_max")))
    rows = dataset.rows
    if not set(grouped).issubset({row["image_id"] for row in rows}):
        raise ValueError("Box image missing from external test manifest")
    scores = defaultdict(list)
    model = experiment.model.eval()
    for index, r in enumerate(rows):
        boxes = grouped.get(r["image_id"])
        if not boxes:
            continue
        tensor = dataset[index]["image"].unsqueeze(0).to(experiment.device)
        features = model.features(tensor).relu()[0]
        for cls, regions in boxes.items():
            if int(r[cls]) != 1:
                continue
            # With global average pooling and a linear head, positive class activation
            # maps equal Grad-CAM on the final post-ReLU activations up to a positive factor.
            weights = model.classifier.weight[CLASSES.index(cls)]
            heatmap = torch.einsum("c,chw->hw", weights, features).relu().cpu().numpy()
            scores[cls].append(score_heatmap(heatmap, geometry[index], regions))
    results = {}
    for cls in sorted(eligible):
        values = scores[cls]
        metrics = np.mean(values, axis=0).tolist() if values else [None] * 3
        results[cls] = dict(positive_annotated_images=len(values), pointing_accuracy=metrics[0],
                            mean_union_box_iou=metrics[1], mean_box_area_fraction=metrics[2])
    atomic_json(destination, {"dataset": "vindr_external", "analysis": "exploratory_deterministic_class_logit",
                              "relative_heatmap_threshold": 0.5, "zero_activation": "miss_and_zero_iou",
                              "identity_sha256": experiment.identity.sha256, "annotation_sha256": anno_sha,
                              "vindr_integrity_sha256": digest, "classes": results})
