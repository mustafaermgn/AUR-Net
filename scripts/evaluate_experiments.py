"""Evaluate completed experiments, or bootstrap the primary pair from their bound records."""

import argparse
import os
from pathlib import Path

import torch
from filelock import FileLock

from aur_net.engine.publication import LockedExperiment, absolute_intervals, compare_models
from aur_net.engine.seeds import PRIMARY_SEED, load_experiment, seeded_name
from aur_net.explainability.localization import evaluate_localization


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    project = Path(__file__).resolve().parents[1]
    registry = {p.stem: p for p in (project / "configs/experiments").glob("e*.json")}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["evaluate", "compare", "intervals"])
    parser.add_argument("models", nargs="+", choices=sorted(registry))
    parser.add_argument("--cohorts", nargs="+", default=["internal", "expert"])
    parser.add_argument("--external", type=Path)
    parser.add_argument("--localize", action="store_true",
                        help="Seçilen tüm modeller için VinDr lezyon lokalizasyonunu da hesapla")
    parser.add_argument("--seed", type=int, default=PRIMARY_SEED,
                        help=f"Eğitim tohumu; {PRIMARY_SEED} dışındaki tohumlar <ad>_s<tohum> eğitimlerini değerlendirir")
    args = parser.parse_args()
    if args.localize and (args.mode != "evaluate" or "external" not in args.cohorts):
        parser.error("--localize, evaluate modunda ve external kohortuyla kullanılmalıdır")
    if args.mode == "compare" and len(args.models) != 2:
        parser.error("Comparison requires the candidate and reference in that order")
    models = []
    for name in args.models:
        folder = project / "outputs/evaluation" / seeded_name(name, args.seed)
        folder.mkdir(parents=True, exist_ok=True)
        with FileLock(str(folder / "evaluation.lock")):
            model = LockedExperiment(load_experiment(registry[name], args.seed),
                                     device="cuda:0" if args.mode == "evaluate" else "cpu")
            if args.mode != "evaluate" and not (folder / "validation.json").is_file():
                raise ValueError("Evaluate the model before comparison")
            model.bind_validation()
            if args.mode == "evaluate":
                for cohort in args.cohorts:
                    model.evaluate(cohort, external=args.external)
                    if cohort == "external" and (name in model.policy["primary_pair"] or args.localize):
                        evaluate_localization(model, args.external or model.root.parent / "VinDr-CXR")
                    print(f"{name} {cohort} complete", flush=True)
                del model
            elif args.mode == "intervals":
                for cohort in args.cohorts:
                    print(absolute_intervals(model, "expert/strict" if cohort == "expert" else cohort), flush=True)
            else:
                models.append(model)
    if args.mode == "compare":
        for cohort in args.cohorts:
            study = "expert/strict" if cohort == "expert" else cohort
            pair = "-".join(seeded_name(n, args.seed) for n in args.models)
            with FileLock(str(project / "outputs/evaluation" / f"{pair}-compare.lock"), timeout=0):
                print(compare_models(*models, study), flush=True)
