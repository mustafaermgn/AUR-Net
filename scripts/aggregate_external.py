"""VinDr-CXR dış test sonuçlarını 8 yapılandırma x 3 tohum için özetler (publication_analysis_v3_external)."""

import json
import statistics as st
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs"
EXPS = ["e00_baseline", "e01_anatomy", "e02_uncertainty", "e03_robustness", "e04_anatomy_uncertainty",
        "e05_anatomy_robustness", "e06_uncertainty_robustness", "e07_aur_net"]
SEEDS = [42, 43, 44]
CLASSES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Pneumonia", "Pneumothorax", "Pleural Effusion"]


def run(exp, seed):
    return exp if seed == 42 else f"{exp}_s{seed}"


def load(exp, seed, cohort):
    return json.loads((OUT / "evaluation" / run(exp, seed) / cohort / "metrics.json").read_text(encoding="utf-8"))


def ms(values):
    return f"{st.mean(values):.4f} ± {st.stdev(values):.4f}"


lines = ["=== Yapılandırma başına VinDr dış test (3 tohum, ortalama ± SS)",
         f"{'model':28s} {'dış AUROC':>18s} {'dış AP':>18s} {'dış ECE':>18s} {'dış Brier':>18s} {'iç AUROC':>18s} {'AUROC kaybı':>18s}"]
for exp in EXPS:
    ext = [load(exp, s, "external")["flat_metrics"] for s in SEEDS]
    itn = [load(exp, s, "internal")["flat_metrics"] for s in SEEDS]
    gap = [i["macro_auroc"] - e["macro_auroc"] for i, e in zip(itn, ext)]
    lines.append(f"{exp:28s} {ms([e['macro_auroc'] for e in ext]):>18s} {ms([e['macro_average_precision'] for e in ext]):>18s} "
                 f"{ms([e['macro_ece'] for e in ext]):>18s} {ms([e['macro_brier_score'] for e in ext]):>18s} "
                 f"{ms([i['macro_auroc'] for i in itn]):>18s} {ms(gap):>18s}")

lines += ["", "=== Tohum başına dış macro AUROC"]
for exp in EXPS:
    lines.append(f"{exp:28s} " + "  ".join(f"s{s}:{load(exp, s, 'external')['flat_metrics']['macro_auroc']:.4f}" for s in SEEDS))

lines += ["", "=== M7 - M0 eşleştirilmiş görüntü bootstrap (2000 tekrar, %95 GA)"]
for metric in ["macro/auroc", "macro/average_precision", "macro/ece", "macro/brier_score"]:
    diffs = []
    for s in SEEDS:
        name = "e07_aur_net_vs_e00_baseline_external.json" if s == 42 else f"e07_aur_net_s{s}_vs_e00_baseline_s{s}_external.json"
        rep = json.loads((OUT / "reports/held_out" / name).read_text(encoding="utf-8"))
        iv = next(i for i in rep["intervals"] if i["key"] == metric)["interval"]
        diffs.append(iv["point_estimate"])
        lines.append(f"  {metric:26s} s{s}: {iv['point_estimate']:+.4f} [{iv['lower']:+.4f}; {iv['upper']:+.4f}] defined={iv['defined']}")
    lines.append(f"  {metric:26s} ortalama: {st.mean(diffs):+.4f}")

lines += ["", "=== Faktöriyel ana etkiler, dış macro AUROC (4 açık - 4 kapalı; tohum başına ve ortalama)"]
for comp, idx in [("anatomi", 0), ("belirsizlik", 1), ("dayanıklılık", 2)]:
    bits = {"e00_baseline": "000", "e01_anatomy": "100", "e02_uncertainty": "010", "e03_robustness": "001",
            "e04_anatomy_uncertainty": "110", "e05_anatomy_robustness": "101", "e06_uncertainty_robustness": "011", "e07_aur_net": "111"}
    per = []
    for s in SEEDS:
        on = [load(e, s, "external")["flat_metrics"]["macro_auroc"] for e in EXPS if bits[e][idx] == "1"]
        off = [load(e, s, "external")["flat_metrics"]["macro_auroc"] for e in EXPS if bits[e][idx] == "0"]
        per.append(st.mean(on) - st.mean(off))
    lines.append(f"  {comp:12s} {st.mean(per):+.4f} (" + " ".join(f"{p:+.4f}" for p in per) + ")")

lines += ["", "=== Sınıf bazında dış AUROC ve AP (3 tohum ortalaması), pozitif sayısı"]
for c in CLASSES:
    row = []
    for exp in ["e00_baseline", "e07_aur_net"]:
        pcs = [load(exp, s, "external")["per_class"][c] for s in SEEDS]
        row.append(f"{exp[:3]} AUROC {st.mean(p['metrics']['auroc'] for p in pcs):.4f} AP {st.mean(p['metrics']['average_precision'] for p in pcs):.4f}")
    sup = load("e00_baseline", 42, "external")["per_class"][c]["support"]
    lines.append(f"  {c:17s} poz {sup['positive_support']:4d} (oran {sup['prevalence']:.3f}) | " + " | ".join(row))

text = "\n".join(lines)
(OUT / "reports/external").mkdir(parents=True, exist_ok=True)
(OUT / "reports/external/summary.txt").write_text(text + "\n", encoding="utf-8")
print(text)
