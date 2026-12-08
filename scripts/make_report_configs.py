"""Durum raporu için yapılandırma karşılaştırma şekli: 8 modelin iç test macro AP değerleri, tohum bazında.

LNCS metin genişliğinde (4,8 inç) ve siyah-beyaz üretilir. Değerler
project/outputs/reports/figures/tum_egitimler.csv dosyasından okunur.

Kullanım:  .\\envs\\aur-net\\python.exe project/scripts/make_report_configs.py
Çıktı:     sunum/sekil_yapilandirma_ap.pdf ve .png
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "project/outputs/reports/figures/tum_egitimler.csv"
OUT = ROOT / "sunum"
FS = 7.0
EXPS = ["e00_baseline", "e01_anatomy", "e02_uncertainty", "e03_robustness", "e04_anatomy_uncertainty",
        "e05_anatomy_robustness", "e06_uncertainty_robustness", "e07_aur_net"]
NAMES = ["M0 temel", "M1 A", "M2 B", "M3 D", "M4 A+B", "M5 A+D", "M6 B+D", "M7 AUR-Net"]
MARK = {42: ("o", "black"), 43: ("s", "white"), 44: ("^", "0.55")}

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": FS,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "pdf.fonttype": 42})

rows = list(csv.DictReader(open(SRC, encoding="utf-8-sig")))
ap = {(r["exp"], int(r["seed"])): float(r["int_ap"]) for r in rows}
assert len(ap) == 24, len(ap)

fig, ax = plt.subplots(figsize=(4.8, 2.25))
m0 = sum(ap[("e00_baseline", s)] for s in MARK) / 3
ax.axvline(m0, color="0.45", lw=0.6, ls="--", zorder=1)
for y, e in enumerate(reversed(EXPS)):
    vals = [ap[(e, s)] for s in MARK]
    ax.plot([min(vals), max(vals)], [y, y], color="0.6", lw=0.8, zorder=1)
    for s, (m, fc) in MARK.items():
        ax.plot(ap[(e, s)], y, m, ms=3.6, mfc=fc, mec="black", mew=0.6, zorder=3)
    mean = sum(vals) / 3
    ax.plot([mean, mean], [y - 0.28, y + 0.28], color="black", lw=1.4, zorder=2)
ax.set_yticks(range(len(EXPS)), list(reversed(NAMES)))
ax.set_xlabel("İç test macro AP")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.3f}".replace(".", ",")))
ax.tick_params(labelsize=FS - 0.3, length=2)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
handles = [plt.Line2D([], [], ls="", marker=m, mfc=fc, mec="black", mew=0.6, ms=3.6, label=f"tohum {s}")
           for s, (m, fc) in MARK.items()]
handles += [plt.Line2D([], [], color="black", lw=1.4, label="ortalama"),
            plt.Line2D([], [], color="0.45", lw=0.6, ls="--", label="M0 ortalaması")]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=5, frameon=False,
          fontsize=FS - 0.5, handletextpad=0.3, columnspacing=1.0)

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "sekil_yapilandirma_ap.pdf", bbox_inches="tight", pad_inches=0.01)
fig.savefig(OUT / "sekil_yapilandirma_ap.png", dpi=300, bbox_inches="tight", pad_inches=0.01)
print("M0 ortalaması:", round(m0, 4), "| yazıldı:", OUT / "sekil_yapilandirma_ap.pdf")
