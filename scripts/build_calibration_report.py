"""MIMIC için doğrulanmış sonuçlardan Türkçe kalibrasyon şekilleri ve LaTeX tablosu üretir."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.figure import Figure

from aur_net.metrics.metric_vector import CLASSES
from aur_net.metrics.prediction_provenance import file_sha256


PROJECT = Path(__file__).resolve().parents[1]
COHORTS = {"internal": "MIMIC iç test kümesi", "expert/strict": "MIMIC uzman raporları (katı etiketler)"}
MODELS = ("e00_baseline", "e01_anatomy", "e02_uncertainty", "e03_robustness",
          "e04_anatomy_uncertainty", "e05_anatomy_robustness", "e06_uncertainty_robustness", "e07_aur_net")
SERIES = {"e00_baseline": ("M0 · Temel model", "#34495e", "o"), "e02_uncertainty": ("M2 · Belirsizlik", "#b24e26", "s"),
          "e07_aur_net": ("M7 · AUR-Net", "#087766", "^")}
LABELS = ("Atelektazi", "Kardiyomegali", "Konsolidasyon", "Pnömoni", "Pnömotoraks", "Plevral efüzyon")


def read_metrics(project, model, cohort):
    folder = project / "outputs/evaluation" / model
    root, _, group = cohort.partition("/")
    receipt = json.loads((folder / root / "complete.json").read_text("utf-8"))
    relative = Path(group) if group else Path()
    payload = {}
    for name in ("record.json", "metrics.json"):
        key = (relative / name).as_posix()
        path = folder / root / key
        if file_sha256(path) != receipt["files"][key]:
            raise ValueError(f"Sonuç dosyasının özeti uyuşmuyor: {path}")
        payload[name] = json.loads(path.read_text("utf-8"))
    record = payload["record.json"]
    identity = record["record"]["identity"]
    if (identity["research_fixture"] or identity["experiment_id"] != model
            or record["analysis_policy_sha256"] != receipt["analysis_policy_sha256"]
            or record["record"]["identity_sha256"] != receipt["identity"]
            or record["dataset_id"] != {"internal": "mimic_internal_test", "expert/strict": "mimic_expert_study_strict"}[cohort]):
        raise ValueError(f"Model veya kohort kaydı uyuşmuyor: {model}, {cohort}")
    return payload["metrics.json"]


def render_curves(results, title, path):
    fig = Figure(figsize=(10, 8.2))
    panels = fig.subplots(2, 3, sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.985, bottom=.16, top=.88, wspace=.12, hspace=.32)
    for cls, label, ax in zip(CLASSES, LABELS, panels.flat, strict=True):
        ax.plot([0, 1], [0, 1], "--", color="#a0a6a8", linewidth=1, zorder=0)
        support = results["e00_baseline"]["per_class"][cls]["support"]
        for model, (name, color, marker) in SERIES.items():
            row = results[model]["per_class"][cls]
            if row["support"] != support:
                raise ValueError(f"Karşılaştırılan örneklemler uyuşmuyor: {cls}")
            bins = row["calibration_details"]["details"]["ece"]["bins"]
            x = [b["mean_probability"] if b["count"] else np.nan for b in bins]
            y = [b["positive_frequency"] if b["count"] else np.nan for b in bins]
            ax.plot(x, y, color=color, marker=marker, markersize=3.5, linewidth=1, label=name)
        ax.set(title=f"{label}\nn = {support['valid_samples']}, pozitif = {support['positive_support']}",
               xlim=(-.025, 1.025), ylim=(-.025, 1.025), aspect="equal")
        ax.title.set_fontsize(10)
        ax.grid(alpha=.16)
    fig.suptitle(title, fontsize=15)
    fig.supxlabel("Ortalama tahmin olasılığı", y=.085)
    fig.supylabel("Gözlenen pozitif oranı", x=.015)
    fig.legend(*panels.flat[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5, .015), ncols=3, frameon=False)
    fig.savefig(path, dpi=170)


def paired_calibration(project, cohort, metrics):
    tag = cohort.replace("/", "_")
    path = project / f"outputs/reports/held_out/e07_aur_net_vs_e00_baseline_{tag}.json"
    audit = json.loads((project.parent / f"environment_reports/independent_real_comparison_{tag}_v1.json").read_text("utf-8"))
    if not audit["passed"] or audit["source_sha256"] != file_sha256(path):
        raise ValueError(f"Eşleştirilmiş rapor kayıtlı dosyayla uyuşmuyor: {tag}")
    report = json.loads(path.read_text("utf-8"))
    if report["sampling_unit"] != "patient" or report["research_fixture"] or report["confidence_level"] != .95:
        raise ValueError(f"Güven aralığı protokolü uyuşmuyor: {tag}")
    for key, label in (("brier_score", "Brier"), ("ece", "ECE")):
        row = next(r for r in report["intervals"] if r["key"] == "macro/" + key)
        for side, model in (("candidate", "e07_aur_net"), ("reference", "e00_baseline")):
            if not np.isclose(row[side + "_estimate"], metrics[model]["macro"][key]["value"], rtol=0., atol=1e-12):
                raise ValueError(f"Kalibrasyon tahmini eşleştirilmiş raporla uyuşmuyor: {model}, {key}")
        ci = row["interval"]
        delta = f"{ci['point_estimate']:+.4f}".replace(".", "{,}")
        bounds = "tanımsız"
        if ci["defined"]:
            lo, hi = [f"{ci[edge]:+.4f}".replace(".", "{,}") for edge in ("lower", "upper")]
            bounds = rf"\([{lo}\,;\,{hi}]\)"
        yield rf"{label} farkı \({delta}\) (GA {bounds})"


def build(project, output):
    reports = {c: {m: read_metrics(project, m, c) for m in MODELS} for c in COHORTS}
    output.mkdir(parents=True, exist_ok=True)
    # Bütün girdiler doğrulandıktan sonra önce geçici dizinde üret.
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        lines = [r"\subsection{Kalibrasyon analizi}",
                 "Doğrulama kümesinde sabitlenen tahmin yöntemlerini MIMIC iç testinde görüntü, "
                 "uzman raporlarında çalışma düzeyinde değerlendirdik. Her hastalık için yalnızca açık "
                 "pozitif ve negatif etiketleri kullandık. Makro ortalamada her hastalığa eşit ağırlık verdik.",
                 r"\begin{table}[tb]\centering",
                 r"\caption{Sekiz deneyde makro kalibrasyon ölçütleri. Her iki ölçütte düşük değer daha iyidir.}",
                 r"\begin{tabular}{lrrrr}\hline",
                 r" & \multicolumn{2}{c}{İç test} & \multicolumn{2}{c}{Uzman raporları} \\",
                 r"Deney & Brier & ECE & Brier & ECE \\ \hline"]
        for i, model in enumerate(MODELS):
            values = [reports[c][model]["macro"][key]["value"] for c in COHORTS for key in ("brier_score", "ece")]
            lines.append(" & ".join([f"M{i}", *(f"{v:.4f}".replace(".", "{,}") for v in values)]) + r" \\")
        lines.extend([r"\hline\end{tabular}\end{table}",
                      r"M7 eksi M0 farkları için hastaları eşleştirilmiş olarak yeniden örnekleyen "
                      r"bootstrap analizinden nominal \%95 güven aralıklarını (GA) aktarıyoruz. "
                      "Bunlar tek eğitim tohumuyla elde edilen keşifsel karşılaştırmalardır."])
        for cohort, title in COHORTS.items():
            lines.append(title + " için " + " ve ".join(paired_calibration(project, cohort, reports[cohort])) + " bulundu.")
        lines.extend([
                      "Kalibrasyon eğrileri 15 eşit genişlikte olasılık aralığı kullanır. Her nokta dolu "
                      "bir aralıkta ortalama tahmini ve gözlenen pozitif oranını gösterir. "
                      "Kesikli köşegen kusursuz kalibrasyonu gösterir. Seyrek aralıklardaki oranlar az sayıda gözleme dayanabilir."])
        for cohort, title in COHORTS.items():
            name = "kalibrasyon_" + cohort.replace("/", "_") + ".png"
            render_curves(reports[cohort], title, stage / name)
            lines.extend([r"\begin{figure}[tb]\centering", rf"\includegraphics[width=\linewidth]{{{name}}}",
                          rf"\caption{{{title} için sınıf bazlı kalibrasyon.}}\end{{figure}}"])
        (stage / "kalibrasyon.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        for path in stage.iterdir():
            os.replace(path, output / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs/reports/kalibrasyon")
    args = parser.parse_args()
    build(PROJECT, args.output)
    print(args.output)
