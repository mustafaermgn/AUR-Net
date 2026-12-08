"""Render macro differences and nominal confidence intervals from a paired report."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure


NAMES = {
    "auroc": "AUROC", "average_precision": "Average precision", "f1": "F1",
    "precision": "Precision", "sensitivity": "Sensitivity", "specificity": "Specificity",
    "accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy",
    "brier_score": "Brier score", "ece": "ECE", "nll": "NLL",
}


def plot_macro_comparison(report, destination):
    if report.get("schema") != "paired_comparison_report_v1":
        raise ValueError("Expected a paired_comparison_report_v1 report.")
    rows = [row for row in report["intervals"] if row["aggregation"] == "macro"]
    figure = Figure(figsize=(9, 6.2))
    ax = figure.subplots()
    figure.subplots_adjust(left=0.235, right=0.80, top=0.80, bottom=0.20)
    title = "Macro metric differences"
    if report["research_fixture"]:
        title += " on synthetic predictions"
    figure.text(0.055, 0.93, title, fontsize=18, weight="bold")
    candidate = report["candidate"]["identity"]["experiment_id"]
    reference = report["reference"]["identity"]["experiment_id"]
    figure.text(0.055, 0.875, f"{candidate} minus {reference}   ·   Nominal {report['confidence_level']:.0%} intervals")
    ax.axvline(0, color="#767676", linestyle="--", linewidth=1)
    labels = []
    for i, row in enumerate(rows):
        interval = row["interval"]
        label = NAMES[row["metric_name"]]
        labels.append(label + (" ↓" if row["better_value"] == "lower" else ""))
        if interval["defined"]:
            ax.hlines(i, interval["lower"], interval["upper"], color="#256782", linewidth=2)
        point = interval["point_estimate"]
        if point is not None:
            ax.plot(point, i, "o", markersize=6, markeredgecolor="#164d64",
                    markerfacecolor="#164d64" if interval["defined"] else "white")
        else:
            ax.text(0.02, i, "Undefined", transform=ax.get_yaxis_transform(), va="center", color="#606060")
        ax.text(1.035, i, f"{interval['valid_replicates']:,} / {interval['total_replicates']:,}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), labels)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel("Candidate minus reference", labelpad=10)
    ax.text(1.035, 1.03, "Valid draws", transform=ax.transAxes, fontsize=9, weight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.grid(axis="x", color="#e3e7e9", linewidth=0.7)
    ax.set_axisbelow(True)
    figure.text(0.055, 0.055, "↓  Lower values are better. Hollow points indicate an undefined interval.", fontsize=9)
    figure.savefig(destination, dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot_macro_comparison(json.loads(args.report.read_text("utf-8")), args.output)
