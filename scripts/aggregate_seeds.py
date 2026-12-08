"""Seed aggregation per configs/publication_analysis_v2_seeds.json: 8 configs x seeds 42/43/44 (validation, internal, expert)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(r"D:\Datasets\AUR-Net\project\outputs")
EXPS = ["e00_baseline", "e01_anatomy", "e02_uncertainty", "e03_robustness", "e04_anatomy_uncertainty",
        "e05_anatomy_robustness", "e06_uncertainty_robustness", "e07_aur_net"]
FACT = {"e00_baseline": (0, 0, 0), "e01_anatomy": (1, 0, 0), "e02_uncertainty": (0, 1, 0), "e03_robustness": (0, 0, 1),
        "e04_anatomy_uncertainty": (1, 1, 0), "e05_anatomy_robustness": (1, 0, 1),
        "e06_uncertainty_robustness": (0, 1, 1), "e07_aur_net": (1, 1, 1)}
SEEDS = [42, 43, 44]
CLASSES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Pneumonia", "Pneumothorax", "Pleural Effusion"]
run = lambda e, s: e if s == 42 else f"{e}_s{s}"


def metrics(path):
    d = json.loads(path.read_text("utf-8"))
    pc = d["per_class"]
    lift = {c: pc[c]["metrics"]["average_precision"] - pc[c]["support"]["prevalence"] for c in CLASSES}
    return {"ap": d["primary_metric"]["value"], "auroc": d["secondary_metric"]["value"],
            "lift": float(np.mean(list(lift.values()))), **{f"lift_{c}": v for c, v in lift.items()},
            **{f"ap_{c}": pc[c]["metrics"]["average_precision"] for c in CLASSES}}


rows = []
for e in EXPS:
    for s in SEEDS:
        r = run(e, s)
        hist = json.loads((OUT / "experiments" / r / "history.json").read_text("utf-8"))
        best = max(hist, key=lambda h: h["validation_macro_ap"])
        row = {"exp": e, "seed": s, "val_ap": best["validation_macro_ap"], "best_epoch": best["epoch"],
               "epochs": len(hist)}
        row.update({f"int_{k}": v for k, v in metrics(OUT / "evaluation" / r / "internal/metrics.json").items()})
        row.update({f"exp_{k}": v for k, v in metrics(OUT / "evaluation" / r / "expert/strict/metrics.json").items()
                    if k in ("ap", "auroc", "lift")})
        rows.append(row)
df = pd.DataFrame(rows)
(OUT / "reports/seeds").mkdir(parents=True, exist_ok=True); df.to_csv(OUT / "reports/seeds/all_runs_internal_expert.csv", index=False)

pd.set_option("display.width", 250)
cols = ["val_ap", "int_ap", "int_auroc", "int_lift", "exp_ap"]
print("=== Per configuration: mean (SD) over seeds 42/43/44")
agg = df.groupby("exp", sort=False)[cols].agg(["mean", "std"])
print(agg.round(4).to_string())

print("\n=== Per seed values (internal macro AP)")
print(df.pivot(index="exp", columns="seed", values="int_ap").loc[EXPS].round(4).to_string())
print("\n=== Per seed values (validation macro AP, best epoch)")
print(df.pivot(index="exp", columns="seed", values="val_ap").loc[EXPS].round(4).to_string())

print("\n=== Difference vs e00 (same seed): mean, SD, per-seed; validation and internal")
base = df[df.exp == "e00_baseline"].set_index("seed")
for metric in ["val_ap", "int_ap", "int_lift", "exp_ap"]:
    print(f"-- {metric}")
    for e in EXPS[1:]:
        d = df[df.exp == e].set_index("seed")[metric] - base[metric]
        print(f"   {e:28s} mean {d.mean():+.4f} SD {d.std():.4f} | " + " ".join(f"s{s}:{d[s]:+.4f}" for s in SEEDS))

print("\n=== Factorial main effects (mean over the 4 on minus 4 off configurations, then over seeds)")
for metric in ["val_ap", "int_ap", "int_lift", "int_auroc"]:
    out = []
    for i, name in enumerate(["anatomy", "uncertainty", "robustness"]):
        per_seed = []
        for s in SEEDS:
            sub = df[df.seed == s]
            on = sub[sub.exp.map(lambda e: FACT[e][i] == 1)][metric].mean()
            off = sub[sub.exp.map(lambda e: FACT[e][i] == 0)][metric].mean()
            per_seed.append(on - off)
        out.append(f"{name}: {np.mean(per_seed):+.4f} ({' '.join(f'{v:+.4f}' for v in per_seed)})")
    print(f"{metric:10s} " + " | ".join(out))

print("\n=== Seed SD of e00 vs typical between-config spread")
print("e00 SD internal AP:", round(base["int_ap"].std(), 4), " mean of per-config SDs:",
      round(df.groupby("exp")["int_ap"].std().mean(), 4))

print("\n=== Per-class AP-lift (internal), mean over seeds")
lc = [f"int_lift_{c}" for c in CLASSES]
t = df.groupby("exp", sort=False)[lc].mean()
t.columns = CLASSES
print(t.round(3).to_string())
print("\n=== Best epoch / epochs run")
print(df.pivot(index="exp", columns="seed", values="best_epoch").loc[EXPS].to_string())
