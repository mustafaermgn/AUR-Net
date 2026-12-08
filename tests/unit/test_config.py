"""Unit tests for AUR-Net configuration utilities."""

import json

from copy import deepcopy
from pathlib import Path

import pytest

from aur_net.utils.config import (
    ConfigError,
    DEFAULT_CONFIG,
    read_json,
    deep_merge,
    validate_config,
    resolve_data_path,
    load_config,
    config_hash,
    save_config,
)


@pytest.fixture
def base():
    return load_config(check_files=False)


# --------------------------------------------------
# JSON PARSING: 7 tests
# --------------------------------------------------

def test_read_valid_json(tmp_path):

    path = tmp_path / "valid.json"
    path.write_text(
        '{"name": "AUR-Net"}',
        encoding="utf-8"
    )

    assert read_json(path) == {
        "name": "AUR-Net"
    }


@pytest.mark.parametrize(
    "content",
    [
        '{"x":',
        '{"x": 1, "x": 2}',
        '{"x": NaN}',
        '{"x": Infinity}',
        '[1, 2, 3]',
    ]
)
def test_read_invalid_json(tmp_path, content):

    path = tmp_path / "invalid.json"
    path.write_text(
        content,
        encoding="utf-8"
    )

    with pytest.raises(ConfigError):
        read_json(path)


def test_missing_json(tmp_path):

    with pytest.raises(ConfigError):
        read_json(tmp_path / "missing.json")


# --------------------------------------------------
# DEEP MERGE: 5 tests
# --------------------------------------------------

def test_deep_merge_preserves_fields(base):

    result = deep_merge(
        base,
        {
            "training": {
                "learning_rate": 0.0002
            }
        }
    )

    assert result["training"]["learning_rate"] == 0.0002

    assert result["training"]["batch_size"] == 8


def test_deep_merge_does_not_mutate(base):

    original = deepcopy(base)

    deep_merge(
        base,
        {"training": {"batch_size": 4}}
    )

    assert base == original


def test_deep_merge_unknown_key(base):

    with pytest.raises(ConfigError):

        deep_merge(
            base,
            {"unknown_key": 123}
        )


def test_deep_merge_unknown_nested_key(base):

    with pytest.raises(ConfigError):

        deep_merge(
            base,
            {
                "training": {
                    "lerning_rate": 0.001
                }
            }
        )


def test_deep_merge_invalid_object(base):

    with pytest.raises(ConfigError):

        deep_merge(
            base,
            {"training": 10}
        )


# --------------------------------------------------
# CONFIG VALIDATION: 17 tests
# --------------------------------------------------

def test_valid_base_configuration(base):

    assert validate_config(
        base,
        check_files=False
    ) == base


@pytest.mark.parametrize(
    "override",
    [
        {"schema_version": 99},

        {"project": {"research_only": False}},

        {"training": {"batch_size": 0}},

        {"training": {"batch_size": True}},

        {"training": {"batch_size": 7}},

        {"training": {"learning_rate": -0.001}},

        {"training": {"learning_rate": float("nan")}},

        {"training": {"weight_decay": -1.0}},

        {"training": {"device": "cpu"}},

        {"data": {"train_label_strategy": "invalid"}},

        {"data": {"image_size": 512}},

        {"evaluation": {"test_tuning_allowed": True}},

        {
            "evaluation": {
                "external_test": {
                    "enabled_during_training": True
                }
            }
        },

        {
            "evaluation": {
                "expert_test": {
                    "enabled_during_training": True
                }
            }
        },

        {
            "model": {
                "anatomy_enabled": True
            }
        },

        {
            "uncertainty": {
                "mc_dropout_enabled": True,
                "mc_samples": 1
            }
        },
    ]
)
def test_invalid_configurations(base, override):

    merged = deep_merge(base, override)

    with pytest.raises(ConfigError):

        validate_config(
            merged,
            check_files=False
        )


# --------------------------------------------------
# DATA PATHS: 4 tests
# --------------------------------------------------

def test_resolve_image_path(base):

    path = resolve_data_path(
        base, "images"
    )

    assert path.is_absolute()
    assert path.name == "images.npy"


def test_unknown_data_path(base):

    with pytest.raises(ConfigError):

        resolve_data_path(
            base, "unknown_file"
        )


@pytest.mark.parametrize(
    "invalid_path",
    [
        "../outside.npy",
        "C:/outside.npy",
    ]
)
def test_invalid_data_path(base, invalid_path):

    merged = deep_merge(
        base,
        {
            "paths": {
                "files": {
                    "images": invalid_path
                }
            }
        }
    )

    with pytest.raises(ConfigError):

        resolve_data_path(
            merged, "images"
        )


# --------------------------------------------------
# HASH FUNCTIONS: 3 tests
# --------------------------------------------------

def test_hash_is_stable(base):

    assert config_hash(base) == config_hash(
        deepcopy(base)
    )

    assert len(config_hash(base)) == 64


def test_hash_ignores_key_order(base):

    reversed_config = dict(
        reversed(list(base.items()))
    )

    assert config_hash(base) == config_hash(
        reversed_config
    )


def test_hash_changes_with_parameters(base):

    modified = deep_merge(
        base,
        {
            "training": {
                "learning_rate": 0.0002
            }
        }
    )

    assert config_hash(base) != config_hash(
        modified
    )


# --------------------------------------------------
# SAVE CONFIGURATION: 4 tests
# --------------------------------------------------

def test_save_and_reload(base, tmp_path):

    path = tmp_path / "saved.json"

    save_config(base, path)

    assert path.is_file()
    assert read_json(path) == base


def test_save_identical_configuration(base, tmp_path):

    path = tmp_path / "saved.json"

    save_config(base, path)
    save_config(base, path)

    assert read_json(path) == base


def test_save_rejects_overwrite(base, tmp_path):

    path = tmp_path / "saved.json"

    save_config(base, path)

    modified = deep_merge(
        base,
        {
            "training": {
                "learning_rate": 0.0002
            }
        }
    )

    with pytest.raises(ConfigError):

        save_config(modified, path)

    assert read_json(path) == base


def test_explicit_overwrite(base, tmp_path):

    path = tmp_path / "saved.json"

    save_config(base, path)

    modified = deep_merge(
        base,
        {
            "training": {
                "learning_rate": 0.0002
            }
        }
    )

    save_config(
        modified,
        path,
        overwrite=True
    )

    assert read_json(path) == modified


# --------------------------------------------------
# EXPERIMENT CONFIGURATIONS: 10 tests
# --------------------------------------------------

EXPERIMENTS = [
    ("e00_baseline", False, False, False),
    ("e01_anatomy", True, False, False),
    ("e02_uncertainty", False, True, False),
    ("e03_robustness", False, False, True),
    ("e04_anatomy_uncertainty", True, True, False),
    ("e05_anatomy_robustness", True, False, True),
    ("e06_uncertainty_robustness", False, True, True),
    ("e07_aur_net", True, True, True),
]


@pytest.mark.parametrize(
    "name,anatomy,uncertainty,robustness",
    EXPERIMENTS
)
def test_experiment_configuration(
    base, name, anatomy, uncertainty, robustness
):

    path = (
        DEFAULT_CONFIG.parent
        / "experiments"
        / f"{name}.json"
    )

    config = load_config(
        experiment_path=path,
        check_files=False
    )

    assert config["experiment"]["name"] == name

    assert config["model"]["anatomy_enabled"] is anatomy

    assert config["model"]["uncertainty_enabled"] is uncertainty

    assert config["model"]["robustness_enabled"] is robustness

    assert config["training"] == base["training"]

    assert config["dataloader"] == base["dataloader"]

    assert config["paths"] == base["paths"]

    assert config["evaluation"] == base["evaluation"]

    assert config["loss"]["anatomy_lambda"] == (
        0.1 if anatomy else 0.0
    )

    assert config["loss"]["robustness_lambda"] == (
        0.1 if robustness else 0.0
    )

    assert config["data"]["train_label_strategy"] == (
        "aur_weighted_soft"
        if uncertainty else "u_ignore"
    )

    assert config["uncertainty"]["mc_samples"] == (
        20 if uncertainty else None
    )

    assert config["uncertainty"][
        "temperature_scaling_enabled"
    ] is uncertainty


def test_all_required_data_files():

    config = load_config(check_files=True)

    assert len(config["paths"]["files"]) == 24

    for name in config["paths"]["files"]:

        assert resolve_data_path(
            config, name
        ).is_file()


def test_experiment_hashes_unique():

    hashes = set()

    for name, _, _, _ in EXPERIMENTS:

        path = (
            DEFAULT_CONFIG.parent
            / "experiments"
            / f"{name}.json"
        )

        config = load_config(
            experiment_path=path,
            check_files=False
        )

        hashes.add(config_hash(config))

    assert len(hashes) == 8
