"""Run or resume the registered AUR-Net experiments sequentially on the configured GPU.

Örnekler (``D:\\Datasets\\AUR-Net`` dizininden)::

    .\\envs\\aur-net\\python.exe project/scripts/train_experiments.py e00_baseline --seed 43
    .\\envs\\aur-net\\python.exe project/scripts/train_experiments.py --seed 43 --seed 44   # 8 deney x 2 tohum

Tohum verilmezse birincil tohum (42) kullanılır ve özgün çıktı klasörleri yeniden kullanılır.
"""

import argparse
from pathlib import Path

from aur_net.engine.experiment import run_experiment
from aur_net.engine.seeds import PRIMARY_SEED, experiment_registry, load_experiment


if __name__ == "__main__":
    registry = experiment_registry(Path(__file__).resolve().parents[1])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="*", help="Experiment IDs in execution order")
    parser.add_argument("--seed", type=int, action="append", dest="seeds",
                        help=f"Rastgele tohum (tekrarlanabilir; varsayılan {PRIMARY_SEED})")
    args = parser.parse_args()
    names = args.experiments or ["e00_baseline", "e07_aur_net", *(k for k in registry if k not in ("e00_baseline", "e07_aur_net"))]
    for name in names:
        if name not in registry:
            parser.error(f"Unregistered experiment {name}")
    for seed in args.seeds or [PRIMARY_SEED]:
        for name in names:
            config = load_experiment(registry[name], seed)
            print(f"Starting or resuming {config['experiment']['name']} (seed {seed})", flush=True)
            run_experiment(config)
