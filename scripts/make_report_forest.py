"""Durum raporu için birincil karşılaştırma şekli (AUR-Net − temel model), LNCS boyutunda ve siyah-beyaz.

Değerler outputs/reports/figures/tablo4_birincil_karsilastirma.csv ile aynıdır (iç test macro AP farkı,
tohum başına hasta kümeli eşleştirilmiş bootstrap %95 GA; uzman kohortta GA tanımsız).

Kullanım:  .\\envs\\aur-net\\python.exe project/scripts/make_report_forest.py
Çıktı:     sunum/sekil_birincil_fark.pdf ve .png
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "project/outputs/reports/figures/tablo4_birincil_karsilastirma.csv"
OUT = ROOT / "sunum"
FS = 7.0

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": FS,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "pdf.fonttype": 42})

rows = list(csv.DictReader(open(SRC, encoding="utf-8-sig")))
print("sütunlar:", list(rows[0].keys()))


def pick(cohort_key, metric_key="AP"):
    out = []
    for r in rows:
        vals = list(r.values())
        if cohort_key in vals[0] and metric_key in vals[1] and "AUROC" not in vals[1]:
            out.append(r)
    return out


def num(s):
    return float(str(s).replace("−", "-").replace(",", ".").replace("+", ""))


internal, expert = pick("İç"), pick("Uzman")
assert len(internal) == 3 and len(expert) == 3, (len(internal), len(expert))

fig, axes = plt.subplots(1, 2, figsize=(4.8, 1.55), sharey=True, gridspec_kw={"wspace": 0.08})
labels = ["tohum 42", "tohum 43", "tohum 44", "ortalama"]
ys = [3, 2, 1, 0]
for ax, data, title in [(axes[0], internal, "İç test (%95 GA)"), (axes[1], expert, "Uzman etiketli (GA tanımsız)")]:
    diffs = [num(list(r.values())[3]) for r in data]
    for y, r, d in zip(ys, data, diffs):
        ci = list(r.values())[4]
        if "[" in ci:
            lo, hi = (num(v) for v in ci.strip("[]").split(", "))   # ondalık ayracı virgül, ayırıcı ", "
            ax.plot([lo, hi], [y, y], color="black", lw=0.8)
            for v in (lo, hi):
                ax.plot([v, v], [y - 0.12, y + 0.12], color="black", lw=0.8)
        ax.plot(d, y, "o", ms=3.2, color="black")
    ax.plot(sum(diffs) / 3, 0, "D", ms=3.6, color="black", mfc="white", mew=0.8)
    ax.axvline(0, color="0.45", lw=0.6, ls="--")
    ax.set_title(title, fontsize=FS)
    ax.tick_params(labelsize=FS - 0.5, length=2)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.2f}".replace(".", ",").replace("+0,00", "0").replace("-", "−")))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_xticks([0.0, 0.02, 0.04])
axes[1].set_xticks([-0.01, 0.0, 0.01])
axes[0].set_yticks(ys, labels)
axes[0].set_ylim(-0.6, 3.6)
fig.supxlabel("macro AP farkı (AUR-Net $-$ temel model)", fontsize=FS, y=-0.12)

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "sekil_birincil_fark.pdf", bbox_inches="tight", pad_inches=0.01)
fig.savefig(OUT / "sekil_birincil_fark.png", dpi=300, bbox_inches="tight", pad_inches=0.01)
print("yazıldı:", OUT / "sekil_birincil_fark.pdf")
