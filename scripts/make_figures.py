"""Makale için veri, eğitim ve baseline karşılaştırma tabloları/grafikleri.

Girdi: eğitim geçmişleri (outputs/experiments/*/history.json), değerlendirme çıktıları
(outputs/evaluation/*/internal|expert), eşleştirilmiş bootstrap raporları (outputs/reports/held_out).
Çıktı: outputs/reports/figures/ altında PNG (300 dpi) + PDF grafikler, CSV + LaTeX + Markdown tablolar.
VinDr-CXR dış test sonuçları kullanılmaz (karar gereği kör tutulmaktadır).

Kullanım:  .\\envs\\aur-net\\python.exe project/scripts/make_figures.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "project"
OUT = PROJECT / "outputs"
FIG = OUT / "reports/figures"
FIG.mkdir(parents=True, exist_ok=True)

CLASSES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Pneumonia", "Pneumothorax", "Pleural Effusion"]
CLASS_TR = ["Atelektazi", "Kardiyomegali", "Konsolidasyon", "Pnömoni", "Pnömotoraks", "Plevral efüzyon"]
EXPS = ["e00_baseline", "e01_anatomy", "e02_uncertainty", "e03_robustness", "e04_anatomy_uncertainty",
        "e05_anatomy_robustness", "e06_uncertainty_robustness", "e07_aur_net"]
LABEL = {"e00_baseline": "M0 Baseline", "e01_anatomy": "M1 A", "e02_uncertainty": "M2 B", "e03_robustness": "M3 D",
         "e04_anatomy_uncertainty": "M4 A+B", "e05_anatomy_robustness": "M5 A+D",
         "e06_uncertainty_robustness": "M6 B+D", "e07_aur_net": "M7 AUR-Net"}
FACT = {"e00_baseline": (0, 0, 0), "e01_anatomy": (1, 0, 0), "e02_uncertainty": (0, 1, 0), "e03_robustness": (0, 0, 1),
        "e04_anatomy_uncertainty": (1, 1, 0), "e05_anatomy_robustness": (1, 0, 1),
        "e06_uncertainty_robustness": (0, 1, 1), "e07_aur_net": (1, 1, 1)}
SEEDS = [42, 43, 44]

# Renkler: dataviz referans paleti (aydınlık mod). Tohumlar: kategorik slot 1-3 (+ farklı işaret şekli).
SEED_COLOR = {42: "#257de0", 43: "#f47230", 44: "#00b894"}
SEED_MARKER = {42: "o", 43: "s", 44: "^"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BASE_GRAY, HIGHLIGHT = "#8c8c8c", "#257de0"
POS, NEG = "#257de0", "#ec4647"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 100,
    "savefig.dpi": 300, "savefig.bbox": "tight", "axes.unicode_minus": True,
})


def tr(x, digits=3, sign=False):
    """Türkçe ondalık (virgül) biçimi."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    if round(x, digits) == 0:
        x = 0.0
    s = f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"
    if sign and x == 0:
        s = s.lstrip("+")
    return s.replace("-", "−").replace(".", ",")


def comma_axis(ax, axis="y", digits=3):
    f = FuncFormatter(lambda v, _: f"{0.0 if round(v, digits) == 0 else v:.{digits}f}".replace(".", ",").replace("-", "−"))
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    target.set_major_formatter(f)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print("grafik:", FIG / f"{name}.png")


def write_table(df, name, caption, latex_df=None):
    df.to_csv(FIG / f"{name}.csv", index=True, encoding="utf-8-sig")
    flat = df.reset_index()
    md = ["| " + " | ".join(map(str, flat.columns)) + " |", "|" + "---|" * flat.shape[1]]
    md += ["| " + " | ".join(map(str, r)) + " |" for r in flat.itertuples(index=False)]
    (FIG / f"{name}.md").write_text(f"**{caption}**\n\n" + "\n".join(md) + "\n", "utf-8")
    body = (latex_df if latex_df is not None else df).to_latex(escape=False, column_format="l" + "r" * df.shape[1])
    body = body.replace("\\toprule", "\\hline").replace("\\midrule", "\\hline").replace("\\bottomrule", "\\hline")
    tex = (f"\\begin{{table}}\n\\centering\n\\caption{{{caption}}}\n\\label{{tab:{name}}}\n\\small\n"
           f"{body}\\end{{table}}\n")
    (FIG / f"{name}.tex").write_text(tex, "utf-8")
    print("tablo :", FIG / f"{name}.csv")


run = lambda e, s: e if s == 42 else f"{e}_s{s}"

# ----------------------------------------------------------------------------------------------
# 1) VERİ
# ----------------------------------------------------------------------------------------------
meta = pd.read_csv(ROOT / "processed_224_v1/metadata.csv", low_memory=False)
states = np.load(ROOT / "labels_v1/label_states.npy")  # 0 yok, 1 neg, 2 poz, 3 belirsiz, 4 zayıf neg
SPLIT_TR = {"train": "Eğitim", "validate": "Doğrulama", "test": "İç test"}
rows = []
for split in ["train", "validate", "test"]:
    sub = meta[meta.split == split]
    st = states[sub.array_index.values]
    row = {"Bölüm": SPLIT_TR[split], "Görüntü": len(sub), "Hasta": sub.subject_id.nunique(),
           "Çalışma": sub.study_id.nunique(), "AP / PA": f"{(sub.view == 'AP').sum()} / {(sub.view == 'PA').sum()}"}
    for c, ct in zip(CLASSES, CLASS_TR):
        i = CLASSES.index(c)
        row[ct] = f"{(st[:, i] == 2).sum()} / {(st[:, i] == 1).sum()} / {(st[:, i] == 3).sum()}"
    rows.append(row)
data_tab = pd.DataFrame(rows).set_index("Bölüm")
write_table(data_tab, "tablo1_veri",
            "MIMIC-CXR-JPG çalışma kohortu. Sınıf sütunları: açık pozitif / açık negatif / belirsiz etiketli görüntü sayısı. "
            "Değerlendirmede yalnızca açık pozitif ve negatif etiketler kullanılır. Uzman etiketli alt küme: 665 görüntü, "
            "596 çalışma; VinDr-CXR dış test: 3000 görüntü (kör tutulmaktadır).")

# Grafik 1: sınıf bazında açık pozitif/negatif sayıları (bölüm başına küçük çoklu)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
y = np.arange(len(CLASSES))
for ax, split in zip(axes, ["train", "validate", "test"]):
    st = states[meta[meta.split == split].array_index.values]
    pos = np.array([(st[:, i] == 2).sum() for i in range(6)])
    neg = np.array([(st[:, i] == 1).sum() for i in range(6)])
    ax.barh(y - 0.2, pos, height=0.38, color=POS, label="Açık pozitif")
    ax.barh(y + 0.2, neg, height=0.38, color=NEG, label="Açık negatif")
    for yi, p, n in zip(y, pos, neg):
        ax.text(p, yi - 0.2, f" {p}", va="center", fontsize=7, color=INK)
        ax.text(n, yi + 0.2, f" {n}", va="center", fontsize=7, color=INK)
    n_img = int((meta.split == split).sum())
    ax.set_title(f"{SPLIT_TR[split]} (n = {n_img:,} görüntü)".replace(",", "."), loc="left")
    ax.set_xlim(0, max(pos.max(), neg.max()) * 1.22)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("görüntü sayısı")
axes[0].set_yticks(y, CLASS_TR)
axes[0].invert_yaxis()
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, fontsize=8, bbox_to_anchor=(1.0, 1.0))
fig.suptitle("Sınıf başına açık etiket sayıları", x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95))
save(fig, "grafik1_veri_etiketler")

# ----------------------------------------------------------------------------------------------
# 2) SONUÇLARI TOPLA
# ----------------------------------------------------------------------------------------------
def metrics(path):
    d = json.loads(path.read_text("utf-8"))
    pc = d["per_class"]
    out = {"ap": d["primary_metric"]["value"], "auroc": d["secondary_metric"]["value"]}
    for c in CLASSES:
        out[f"ap_{c}"] = pc[c]["metrics"]["average_precision"]
        out[f"lift_{c}"] = pc[c]["metrics"]["average_precision"] - pc[c]["support"]["prevalence"]
    return out


records, curves = [], {}
for e in EXPS:
    for s in SEEDS:
        r = run(e, s)
        hist = json.loads((OUT / "experiments" / r / "history.json").read_text("utf-8"))
        curves[(e, s)] = [h["validation_macro_ap"] for h in hist]
        best = max(hist, key=lambda h: h["validation_macro_ap"])
        rec = {"exp": e, "seed": s, "val_ap": best["validation_macro_ap"], "best_epoch": best["epoch"],
               "epochs": len(hist)}
        rec.update({f"int_{k}": v for k, v in metrics(OUT / "evaluation" / r / "internal/metrics.json").items()})
        rec.update({f"exp_{k}": v for k, v in metrics(OUT / "evaluation" / r / "expert/strict/metrics.json").items()
                    if k in ("ap", "auroc")})
        records.append(rec)
df = pd.DataFrame(records)
df.to_csv(FIG / "tum_egitimler.csv", index=False, encoding="utf-8-sig")

# Tablo 2: yapılandırma başına ortalama ± SS
def mean_sd(series, d=4):
    return f"{tr(series.mean(), d)} ± {tr(series.std(), d)}"

t2 = []
for e in EXPS:
    sub = df[df.exp == e]
    a, b, r_ = FACT[e]
    t2.append({"Model": LABEL[e], "A": "✓" if a else "", "B": "✓" if b else "", "D": "✓" if r_ else "",
               "Doğrulama macro AP": mean_sd(sub.val_ap), "İç test macro AP": mean_sd(sub.int_ap),
               "İç test macro AUROC": mean_sd(sub.int_auroc), "Uzman macro AP": mean_sd(sub.exp_ap),
               "En iyi epoch": " / ".join(str(v) for v in sub.best_epoch)})
t2 = pd.DataFrame(t2).set_index("Model")
t2_tex = t2.replace("✓", r"$\checkmark$").rename(columns=lambda c: c)
write_table(t2, "tablo2_sonuclar",
            "Sekiz yapılandırmanın üç eğitim tohumu (42, 43, 44) üzerinden ortalama ± standart sapma. "
            "A: anatomi, B: belirsizlik, D: dayanıklılık. Doğrulama değeri en iyi epoch'tur (model seçimi ölçütü). "
            "En iyi epoch sırasıyla tohum 42 / 43 / 44.", t2_tex)

# Tablo 3: M0'a göre fark (aynı tohum)
base = df[df.exp == "e00_baseline"].set_index("seed")
t3 = []
for e in EXPS[1:]:
    sub = df[df.exp == e].set_index("seed")
    row = {"Model": LABEL[e]}
    for metric, name in [("val_ap", "Doğrulama"), ("int_ap", "İç test"), ("exp_ap", "Uzman")]:
        d = sub[metric] - base[metric]
        row[f"{name} Δ ort."] = tr(d.mean(), 4, True)
        row[f"{name} Δ (42/43/44)"] = " / ".join(tr(d[s], 3, True) for s in SEEDS)
    t3.append(row)
t3 = pd.DataFrame(t3).set_index("Model")
write_table(t3, "tablo3_baseline_fark",
            "Her yapılandırmanın aynı tohumlu M0 baseline'a göre macro AP farkı (model − M0). "
            "Karşılaştırma için referans: M0'ın tohumlar arası standart sapması iç testte "
            f"{tr(base.int_ap.std(), 4)}, doğrulamada {tr(base.val_ap.std(), 4)}.")

# ----------------------------------------------------------------------------------------------
# 3) GRAFİK 2: öğrenme eğrileri (küçük çoklu)
# ----------------------------------------------------------------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(11, 5), sharex=True, sharey=True)
for ax, e in zip(axes.flat, EXPS):
    for s in SEEDS:
        c = curves[(e, s)]
        x = np.arange(1, len(c) + 1)
        ax.plot(x, c, color=SEED_COLOR[s], lw=1.6, alpha=0.95)
        b = int(np.argmax(c))
        ax.scatter(x[b], c[b], s=36, marker=SEED_MARKER[s], color=SEED_COLOR[s], edgecolor="white",
                   linewidth=1.2, zorder=3)
    ax.set_title(LABEL[e], loc="left")
    comma_axis(ax)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
for ax in axes[1]:
    ax.set_xlabel("epoch")
for ax in axes[:, 0]:
    ax.set_ylabel("doğrulama macro AP")
handles = [plt.Line2D([], [], color=SEED_COLOR[s], marker=SEED_MARKER[s], lw=1.6, label=f"tohum {s}") for s in SEEDS]
fig.legend(handles=handles, loc="upper right", ncol=3, fontsize=8, bbox_to_anchor=(1.0, 1.02))
fig.suptitle("Öğrenme eğrileri (işaret = en iyi epoch, erken durdurma sabrı 5)", x=0.01, ha="left",
             fontsize=11, color=INK)
fig.tight_layout()
save(fig, "grafik2_ogrenme_egrileri")

# ----------------------------------------------------------------------------------------------
# 4) GRAFİK 3: yapılandırma karşılaştırması (tohum noktaları + ortalama), üç metrik
# ----------------------------------------------------------------------------------------------
panels = [("val_ap", "Doğrulama macro AP"), ("int_ap", "İç test macro AP"), ("exp_ap", "Uzman etiketli macro AP")]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
y = np.arange(len(EXPS))
for ax, (metric, title) in zip(axes, panels):
    bmean = df[df.exp == "e00_baseline"][metric].mean()
    ax.axvline(bmean, color=BASE_GRAY, lw=1.2, ls="--", zorder=1)
    for yi, e in enumerate(EXPS):
        sub = df[df.exp == e].set_index("seed")
        m = sub[metric].mean()
        ax.hlines(yi, sub[metric].min(), sub[metric].max(), color="#c8c8c8", lw=2, zorder=1)
        for k, s in enumerate(SEEDS):
            ax.scatter(sub.loc[s, metric], yi + (k - 1) * 0.12, s=30, marker=SEED_MARKER[s],
                       color=SEED_COLOR[s], edgecolor="white", linewidth=1, zorder=3)
        ax.scatter(m, yi, s=110, marker="|", color=INK, linewidth=2.2, zorder=4)
        ax.text(sub[metric].max(), yi, f"  {tr(m, 3)}", va="center", fontsize=7.5, color=INK)
    ax.set_title(title, loc="left")
    comma_axis(ax, "x")
    ax.grid(axis="y", visible=False)
    lo, hi = df[metric].min(), df[metric].max()
    ax.set_xlim(lo - (hi - lo) * 0.08, hi + (hi - lo) * 0.28)
axes[0].set_yticks(y, [LABEL[e] for e in EXPS])
axes[0].invert_yaxis()
handles = [plt.Line2D([], [], color=SEED_COLOR[s], marker=SEED_MARKER[s], ls="", label=f"tohum {s}") for s in SEEDS]
handles += [plt.Line2D([], [], color=INK, marker="|", ls="", markersize=10, mew=2.2, label="3 tohum ortalaması"),
            plt.Line2D([], [], color=BASE_GRAY, ls="--", label="M0 ortalaması")]
fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.06))
fig.suptitle("Yapılandırmalar arası karşılaştırma (3 eğitim tohumu)", x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout()
save(fig, "grafik3_yapilandirma_karsilastirma")

# ----------------------------------------------------------------------------------------------
# 5) GRAFİK 4: birincil karşılaştırma M7 − M0, eşleştirilmiş bootstrap %95 GA (orman grafiği)
# ----------------------------------------------------------------------------------------------
def paired(cohort, seed):
    tag = "" if seed == 42 else f"_s{seed}"
    path = OUT / "reports/held_out" / f"e07_aur_net{tag}_vs_e00_baseline{tag}_{cohort}.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text("utf-8"))
    out = {}
    for x in d["intervals"]:
        if x["key"] in ("macro/average_precision", "macro/auroc"):
            i = x["interval"]
            out[x["key"]] = (i["point_estimate"], i["lower"], i["upper"], i["defined"])
    return out


forest = []
for cohort, cname in [("internal", "İç test"), ("expert_strict", "Uzman etiketli")]:
    for key, mname in [("macro/average_precision", "macro AP"), ("macro/auroc", "macro AUROC")]:
        for s in SEEDS:
            p = paired(cohort, s)
            if p and key in p:
                est, lo, hi, ok = p[key]
                forest.append({"Kohort": cname, "Metrik": mname, "Tohum": s, "Fark": est,
                               "Alt": lo if ok else np.nan, "Üst": hi if ok else np.nan})
fdf = pd.DataFrame(forest)
t4 = fdf.assign(**{"M7 − M0": fdf.Fark.map(lambda v: tr(v, 4, True)),
                   "%95 GA": [f"[{tr(a, 4, True)}, {tr(b, 4, True)}]" if not np.isnan(a) else "tanımsız"
                              for a, b in zip(fdf.Alt, fdf.Üst)]})[["Kohort", "Metrik", "Tohum", "M7 − M0", "%95 GA"]]
t4 = t4.set_index(["Kohort", "Metrik", "Tohum"])
write_table(t4, "tablo4_birincil_karsilastirma",
            "Birincil karşılaştırma: AUR-Net (M7) − baseline (M0), tohum başına hasta kümeli eşleştirilmiş bootstrap "
            "(2000 tekrar, yüzdelik %95 güven aralığı). Karar kuralı (analysis v2): üç tohumun ortalama farkı > 0 ve "
            "her tohumda alt sınır > 0. Sonuç: tutarlı bir iyileşme gösterilemedi.")

sub = fdf[fdf.Metrik == "macro AP"]
cohorts = ["İç test", "Uzman etiketli"]
fig, axes = plt.subplots(1, 2, figsize=(10, 2.9), sharey=True)
for ax, cname in zip(axes, cohorts):
    c = sub[sub.Kohort == cname].set_index("Tohum")
    ax.axvline(0, color=INK2, lw=1)
    for k, s in enumerate(SEEDS):
        if s not in c.index:
            continue
        r_ = c.loc[s]
        if not np.isnan(r_.Alt):
            ax.hlines(k, r_.Alt, r_.Üst, color=SEED_COLOR[s], lw=2)
            txt = f"{tr(r_.Fark, 4, True)}  [{tr(r_.Alt, 4, True)}, {tr(r_.Üst, 4, True)}]"
        else:
            txt = f"{tr(r_.Fark, 4, True)}  (GA tanımsız)"
        ax.scatter(r_.Fark, k, s=42, marker=SEED_MARKER[s], color=SEED_COLOR[s], edgecolor="white", lw=1.2, zorder=3)
        ax.text(1.02, k, txt, transform=ax.get_yaxis_transform(), va="center", fontsize=7.5, color=INK)
    mean = c.Fark.mean()
    ax.scatter(mean, len(SEEDS), s=70, marker="D", color=INK, zorder=3)
    ax.text(1.02, len(SEEDS), f"{tr(mean, 4, True)}  (ortalama)", transform=ax.get_yaxis_transform(),
            va="center", fontsize=7.5, color=INK)
    ax.set_title(f"{cname}: macro AP farkı (M7 − M0)", loc="left")
    comma_axis(ax, "x", 3)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(SEEDS) + 1), [f"tohum {s}" for s in SEEDS] + ["3 tohum ort."])
axes[0].invert_yaxis()
fig.suptitle("Birincil karşılaştırma, eşleştirilmiş bootstrap %95 GA (sıfırın sağı = AUR-Net daha iyi)",
             x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout(w_pad=9)
save(fig, "grafik4_birincil_orman")

# ----------------------------------------------------------------------------------------------
# 6) GRAFİK 5: faktöriyel ana etkiler (doğrulama ve iç test)
# ----------------------------------------------------------------------------------------------
comp = ["Anatomi", "Belirsizlik", "Dayanıklılık"]
eff = []
for metric, mname in [("val_ap", "Doğrulama macro AP"), ("int_ap", "İç test macro AP")]:
    for i, cn in enumerate(comp):
        for s in SEEDS:
            sd = df[df.seed == s]
            on = sd[sd.exp.map(lambda e: FACT[e][i] == 1)][metric].mean()
            off = sd[sd.exp.map(lambda e: FACT[e][i] == 0)][metric].mean()
            eff.append({"Metrik": mname, "Bileşen": cn, "Tohum": s, "Etki": on - off})
edf = pd.DataFrame(eff)
t5 = edf.pivot_table(index=["Metrik", "Bileşen"], columns="Tohum", values="Etki")
t5["Ortalama"] = t5.mean(axis=1)
t5_fmt = t5.map(lambda v: tr(v, 4, True))
t5_fmt.columns = [f"tohum {c}" if c != "Ortalama" else c for c in t5.columns]
write_table(t5_fmt, "tablo5_bilesen_etkileri",
            "2×2×2 faktöriyel tasarımda bileşen ana etkileri: bileşenin açık olduğu dört yapılandırmanın ortalaması "
            "eksi kapalı olduğu dördün ortalaması (macro AP).")

fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), sharey=True)
for ax, mname in zip(axes, ["Doğrulama macro AP", "İç test macro AP"]):
    e_ = edf[edf.Metrik == mname]
    ax.axvline(0, color=INK2, lw=1)
    for yi, cn in enumerate(comp):
        v = e_[e_.Bileşen == cn].set_index("Tohum").Etki
        ax.hlines(yi, v.min(), v.max(), color="#c8c8c8", lw=2)
        for k, s in enumerate(SEEDS):
            ax.scatter(v[s], yi + (k - 1) * 0.12, s=30, marker=SEED_MARKER[s], color=SEED_COLOR[s],
                       edgecolor="white", lw=1, zorder=3)
        ax.scatter(v.mean(), yi, s=110, marker="|", color=INK, linewidth=2.2, zorder=4)
        ax.text(1.01, yi, tr(v.mean(), 4, True), transform=ax.get_yaxis_transform(), va="center", fontsize=8)
    ax.set_title(mname + " ana etkisi", loc="left")
    comma_axis(ax, "x", 3)
    ax.grid(axis="y", visible=False)
    lim = max(abs(edf.Etki.min()), abs(edf.Etki.max())) * 1.15
    ax.set_xlim(-lim, lim)
axes[0].set_yticks(range(3), comp)
axes[0].invert_yaxis()
fig.legend(handles=[plt.Line2D([], [], color=SEED_COLOR[s], marker=SEED_MARKER[s], ls="", label=f"tohum {s}")
                    for s in SEEDS] + [plt.Line2D([], [], color=INK, marker="|", ls="", markersize=10, mew=2.2,
                                                  label="ortalama")],
           loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.1))
fig.suptitle("Bileşen ana etkileri (açık − kapalı)", x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout(w_pad=4)
save(fig, "grafik5_bilesen_etkileri")

# ----------------------------------------------------------------------------------------------
# 7) GRAFİK 6: sınıf bazında AP farkı (M0'a göre, 3 tohum ortalaması) - ayrık renk haritası
# ----------------------------------------------------------------------------------------------
ap_cols = [f"int_ap_{c}" for c in CLASSES]
mean_ap = df.groupby("exp")[ap_cols].mean().loc[EXPS]
diff = mean_ap.iloc[1:] - mean_ap.loc["e00_baseline"]
test_meta = meta[meta.split == "test"]
st = states[test_meta.array_index.values]
support = [f"{ct}\n(+{(st[:, i] == 2).sum()} / −{(st[:, i] == 1).sum()})" for i, ct in enumerate(CLASS_TR)]
lim = np.abs(diff.values).max()
fig, ax = plt.subplots(figsize=(9, 3.6))
im = ax.imshow(diff.values, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
    "div", [NEG, "#efefef", POS]), vmin=-lim, vmax=lim, aspect="auto")
for (i, j), v in np.ndenumerate(diff.values):
    ax.text(j, i, tr(v, 3, True), ha="center", va="center", fontsize=7.5,
            color="white" if abs(v) > lim * 0.6 else INK)
ax.set_xticks(range(6), support, fontsize=8)
ax.set_yticks(range(len(diff)), [LABEL[e] for e in diff.index])
ax.grid(False)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xticks(np.arange(-.5, 6, 1), minor=True)
ax.set_yticks(np.arange(-.5, len(diff), 1), minor=True)
ax.grid(which="minor", color="white", linewidth=2)
ax.tick_params(which="minor", length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cb.set_label("AP farkı (model − M0)")
cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: tr(v, 2, True)))
ax.set_title("İç test, sınıf bazında AP farkı (3 tohum ortalaması; parantez: açık + / − etiket sayısı)",
             loc="left", fontsize=10)
save(fig, "grafik6_sinif_bazinda_fark")

print("\nTüm çıktılar:", FIG)
