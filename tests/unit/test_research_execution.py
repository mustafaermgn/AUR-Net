from pathlib import Path

import numpy as np
import pytest
import torch

from aur_net.engine.evaluation_data import study_probabilities
from aur_net.engine.inference import draw_probabilities, fit_temperature, summarize_draws, validation_guard
from aur_net.explainability.localization import score_heatmap
from aur_net.metrics.prediction_provenance import file_sha256
from aur_net.metrics.validation_guard import ValidationGuardError
from aur_net.models.densenet import AURNet
from aur_net.utils.config import load_config


def test_completed_checkpoint_reuses_its_recorded_protocol(tmp_path):
    from aur_net.engine.experiment import _train, atomic_json
    from aur_net.metrics.prediction_provenance import canonical_sha256

    config = {"experiment": {"name": "completed"}}
    protocol = {"configuration": config, "implementation_sha256": {"training": "historical"}}
    atomic_json(tmp_path / "protocol.json", protocol)
    history = [{"epoch": 1, "validation_macro_ap": 0.75}]
    torch.save({"complete": True, "run_hash": canonical_sha256(protocol), "history": history}, tmp_path / "state.pt")
    assert _train(config, tmp_path) == history
    assert (tmp_path / "history.json").is_file()
    with pytest.raises(ValueError, match="recorded protocol"):
        _train({"experiment": {"name": "changed"}}, tmp_path)
    atomic_json(tmp_path / "protocol.json", {**protocol, "implementation_sha256": {}})
    with pytest.raises(ValueError, match="recorded protocol"):
        _train(config, tmp_path)


def test_perfect_ordered_ranking_with_nine_positives():
    from aur_net.metrics.ranking import compute_binary_ranking

    scores = np.linspace(0., 1., 11)
    labels = np.array([0, 0] + [1] * 9)
    row = compute_binary_ranking(scores, labels, np.ones(11, dtype=bool), class_name="test")
    assert row.auroc == row.average_precision == 1.


@pytest.mark.parametrize("value", [1.0001, float("nan"), float("inf"), -0.01])
def test_ranking_still_rejects_invalid_backend_values(monkeypatch, value):
    from aur_net.metrics import ranking

    monkeypatch.setattr(ranking, "average_precision_score", lambda *_: value)
    with pytest.raises(ranking.RankingMetricsError, match="invalid result"):
        ranking.compute_binary_ranking(np.array([0.1, 0.9]), np.array([0, 1]),
                                       np.ones(2, dtype=bool), class_name="test")


def test_uncertainty_identities_and_endpoints():
    draws = np.array([[[0., 1., 0.], [1., 1., 0.]]])
    mean, result = summarize_draws(draws)
    np.testing.assert_allclose(mean[0], [0.5, 1., 0.])
    np.testing.assert_allclose(result["mutual_information"][0], [np.log(2), 0, 0])
    np.testing.assert_allclose(result["predictive_variance"][0], [.25, 0, 0])
    single = summarize_draws(draws[:, :1])[1]
    np.testing.assert_array_equal(single["mutual_information"], np.zeros_like(mean))


def test_validation_calibration_and_guard(tmp_path):
    folder = tmp_path / "labels_v1"
    folder.mkdir()
    y = np.tile((np.arange(16) % 2)[:, None], (1, 6)).astype(np.uint8)
    mask = np.ones_like(y, dtype=bool)
    ids = np.arange(len(y))
    hashes = {}
    for key, value in [("validate_indices", ids), ("evaluation_targets", y), ("evaluation_mask", mask)]:
        path = folder / f"{key}.npy"
        np.save(path, value)
        hashes["labels_v1/" + path.name] = file_sha256(path)
    guard = validation_guard(tmp_path, hashes, len(y))
    logits = np.repeat(np.where(y[:, None, :], 6., -6.), 2, axis=1)
    logits[::5] *= -1
    val = {"indices": ids, "targets": y, "mask": mask, "logits": logits}
    result = fit_temperature(val, guard, [.05, 20.])
    assert 1 < result["temperature"] <= 20
    assert result["validation_nll_after"] < result["validation_nll_before"]
    with pytest.raises(ValidationGuardError):
        fit_temperature({**val, "indices": ids + 1}, guard, [.05, 20.])
    with pytest.raises(ValueError):
        draw_probabilities(logits, 0)


def test_image_to_study_mapping_counts_each_image_once():
    data = np.array([[0.1], [0.8], [0.5]])
    np.testing.assert_allclose(study_probabilities(data, np.array([0, 1, 0]), 2), [[0.3], [0.8]])
    with pytest.raises(ValueError):
        study_probabilities(data, np.array([1, 1, 1]), 2)


def test_localization_padding_and_empty_activation():
    heat = np.zeros((8, 8))
    heat[3:5, 2:4] = 1
    hit, iou, chance = score_heatmap(heat, (4, 8, 2, 0, 8), [(2, 1, 4, 3)])
    assert (hit, iou, chance) == (1., 1., .125)
    assert score_heatmap(np.zeros_like(heat), (4, 8, 2, 0, 8), [(2, 1, 4, 3)])[:2] == (0., 0.)


@pytest.mark.parametrize("experiment,anatomy,draws", [("e00_baseline", False, 1), ("e07_aur_net", True, 20)])
def test_model_pair_and_dropout_statistics(experiment, anatomy, draws):
    torch.set_num_threads(1)
    file = Path(__file__).resolve().parents[2] / "configs/experiments" / (experiment + ".json")
    net = AURNet(load_config(experiment_path=file), pretrained=False)
    data = torch.ones(2, 3, 64, 64)
    bn = net.features.norm0
    with torch.no_grad():
        before = bn.num_batches_tracked.item()
        clean, organs, perturbed = net(data, data if anatomy else None)
        assert bn.num_batches_tracked.item() == before + 1
        if anatomy:
            torch.testing.assert_close(clean, perturbed)
            assert organs.shape == (2, 3, 64, 64)
        else:
            assert organs is None and perturbed is None
        running = bn.running_mean.clone()
        net.eval()
        prediction = net.predictive_logits(data, samples=draws)
        assert prediction.shape == (2, draws, 6)
        torch.testing.assert_close(running, bn.running_mean)
        if draws > 1:
            assert prediction.std(dim=1).max() > 0
