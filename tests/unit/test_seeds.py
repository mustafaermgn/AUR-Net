"""Ek tohum config üretimi için testler."""

from pathlib import Path

import pytest

from aur_net.engine.seeds import PRIMARY_SEED, experiment_registry, load_experiment, seeded_name, with_seed

REGISTRY = experiment_registry(Path(__file__).resolve().parents[2])


def test_registry_has_eight_ablations():
    assert len(REGISTRY) == 8


def test_primary_seed_is_unchanged_registered_config():
    for path in REGISTRY.values():
        assert load_experiment(path, check_files=False) == load_experiment(path, PRIMARY_SEED, check_files=False)
        assert load_experiment(path, check_files=False)["experiment"]["name"] == path.stem


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_extra_seed_changes_only_seed_and_name(name):
    base = load_experiment(REGISTRY[name], check_files=False)
    other = load_experiment(REGISTRY[name], 43, check_files=False)
    assert other["experiment"]["name"] == f"{name}_s43" == seeded_name(name, 43)
    assert other["training"]["seed"] == other["experiment"]["seed"] == 43
    for key in base:
        if key not in ("experiment", "training"):
            assert other[key] == base[key], key  # veri, model, kayıp: değişmez
    assert {k: v for k, v in other["training"].items() if k != "seed"} == \
           {k: v for k, v in base["training"].items() if k != "seed"}
    assert base["training"]["seed"] == PRIMARY_SEED  # özgün config kopyalanmadan bozulmadı


@pytest.mark.parametrize("seed", [-1, 2 ** 32, 1.5, "43", True])
def test_invalid_seed_rejected(seed):
    with pytest.raises(ValueError):
        load_experiment(REGISTRY["e00_baseline"], seed, check_files=False)


def test_rejects_already_seeded_config():
    seeded = load_experiment(REGISTRY["e00_baseline"], 43, check_files=False)
    with pytest.raises(ValueError):
        with_seed(seeded, 44)
