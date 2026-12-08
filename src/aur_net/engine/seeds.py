"""Kayıtlı deneyleri farklı rastgele tohumlarla çalıştırmak için config üretimi.

Tohum ``training.seed`` üzerinden şu kaynakların tamamına yayılır: global
Python/NumPy/PyTorch üreteçleri (sınıflandırıcı başının ilk ağırlıkları),
eğitim DataLoader karıştırma sırası, veri artırma ve dayanıklılık bozunumları.
Veri bölmeleri tohuma bağlı değildir; tüm tohumlar aynı hasta bazlı bölmeyi kullanır.

Birincil tohum (42) özgün deney adını korur; böylece tamamlanmış eğitimler
yeniden kullanılır. Diğer tohumlar ``<ad>_s<tohum>`` adlı ayrı bir çıktı
klasörüne yazılır ve mevcut sonuçların üzerine asla yazmaz.
"""

from copy import deepcopy
from pathlib import Path

from aur_net.utils.config import load_config, validate_config

PRIMARY_SEED = 42


def seeded_name(name, seed):
    return name if seed == PRIMARY_SEED else f"{name}_s{seed}"


def with_seed(config, seed):
    """Config'in tohumunu ve deney adını tutarlı biçimde değiştirip yeniden doğrular."""
    if type(seed) is not int or not 0 <= seed < 2 ** 32:
        raise ValueError("Seed must be an integer in uint32 range")
    if config["training"]["seed"] != PRIMARY_SEED:
        raise ValueError("Seed override expects a registered (primary-seed) configuration")
    if seed == PRIMARY_SEED:
        return config
    result = deepcopy(config)
    result["experiment"]["name"] = seeded_name(config["experiment"]["name"], seed)
    result["experiment"]["seed"] = seed
    result["training"]["seed"] = seed
    return validate_config(result, check_files=False)


def experiment_registry(project_root):
    return {p.stem: p for p in sorted((Path(project_root) / "configs/experiments").glob("e*.json"))}


def load_experiment(path, seed=PRIMARY_SEED, check_files=True):
    return with_seed(load_config(experiment_path=path, check_files=check_files), seed)
