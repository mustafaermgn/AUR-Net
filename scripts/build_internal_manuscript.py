"""Build the internal-analysis manuscript from completed, digest-verified research outputs."""

import hashlib
import json
import os
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / "outputs"
EVAL = OUTPUT / "evaluation"
REPORTS = PROJECT.parent / "environment_reports"
CANDIDATE, BASELINE = "e07_aur_net", "e00_baseline"
PAIRED = OUTPUT / "reports/held_out"
INK, TEAL = colors.HexColor("#172e33"), colors.HexColor("#21616b")
STYLES = {
    "title": ("Times-Bold", 27, 30, 10),
    "section": ("Times-Bold", 20, 24, 8),
    "head": ("Helvetica-Bold", 11, 15, 4),
    "body": ("Times-Roman", 11.3, 15.4, 8),
    "note": ("Helvetica", 9, 12.6, 7),
}


def read(path):
    return json.loads(path.read_text("utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_cohort(name, cohort):
    folder = EVAL / name / cohort
    receipt = read(folder / "complete.json")
    validation = read(folder.parent / "validation.json")
    if (validation["identity"]["research_fixture"] or
        validation["analysis_policy_sha256"] != receipt["analysis_policy_sha256"] or
        validation["prediction_record"]["identity_sha256"] != receipt["identity"]):
        raise ValueError(f"Unbound cohort: {name} {cohort}")
    for item, expected in receipt["files"].items():
        if digest(folder / item) != expected:
            raise ValueError(f"Changed result: {name} {cohort} {item}")
    return read(folder / ("strict/metrics.json" if cohort == "expert" else "metrics.json"))


def paired(tag):
    path = PAIRED / f"{CANDIDATE}_vs_{BASELINE}_{tag}.json"
    result = read(path)
    independent = read(REPORTS / f"independent_real_comparison_{tag}_v1.json")
    if result["research_fixture"] or not independent["passed"] or independent["source_sha256"] != digest(path):
        raise ValueError(f"Unverified paired report: {tag}")
    return {row["key"]: row for row in result["intervals"]}


def ci(row):
    interval = row["interval"]
    if interval["defined"]:
        return f'{interval["lower"]:+.3f} to {interval["upper"]:+.3f}'
    return "Undefined"


def para(text, kind="body"):
    font, size, height, after = STYLES[kind]
    style = ParagraphStyle(kind, fontName=font, fontSize=size, leading=height, spaceAfter=after,
                           textColor=TEAL if kind == "head" else INK)
    return Paragraph(text, style)


def table(headers, rows, widths):
    values = [headers, *rows]
    grid = Table(values, colWidths=widths, hAlign="LEFT", repeatRows=1)
    grid.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 9.0),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f1f6f5"), colors.white]),
        ("LINEBELOW", (0, -1), (-1, -1), .6, TEAL), ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return [grid, Spacer(1, 9)]


def footer(canvas, doc):
    width, height = A4
    canvas.saveState()
    canvas.setFillColor(TEAL)
    canvas.setFont("Helvetica-Bold", 8.5)
    canvas.drawString(50, height - 37, "AUR-Net   /   Retrospective imaging study")
    canvas.setFont("Helvetica", 8.5)
    canvas.drawRightString(width - 50, height - 37, "Internal analysis   |   Research manuscript")
    canvas.setStrokeColor(colors.HexColor("#c8d8d6"))
    canvas.line(50, height - 47, width - 50, height - 47)
    canvas.line(50, 42, width - 50, 42)
    canvas.drawString(50, 28, "MIMIC-CXR-JPG   /   CheXmask")
    canvas.drawRightString(width - 50, 28, str(doc.page))
    canvas.restoreState()


def main():
    names = sorted(p.stem for p in (PROJECT / "configs/experiments").glob("e*.json"))
    if len(names) != 8:
        raise ValueError("Expected eight registered configurations")
    internal = {name: verified_cohort(name, "internal") for name in names}
    expert = {name: verified_cohort(name, "expert") for name in names}
    policies = {"Strict": "expert_strict", "No finding extended": "expert_no_finding_extended",
                "Unmentioned negative": "expert_unmentioned_negative"}
    comparison = {tag: paired(tag) for tag in ["internal", *policies.values()]}
    ap_key, roc_key = "macro/average_precision", "macro/auroc"
    ap, roc = (comparison["internal"][k] for k in (ap_key, roc_key))
    strict = comparison["expert_strict"][ap_key]
    audit = read(REPORTS / "research_cohort_audit_v1.json")
    selected = read(REPORTS / "research_cohort_selection_v1.json")
    policy = read(PROJECT / "configs/publication_analysis_v1.json")
    if policy["primary_pair"] != [CANDIDATE, BASELINE] or policy["primary_endpoint"] != ap_key:
        raise ValueError("Manuscript and analysis policy differ")
    candidate = internal[CANDIDATE]
    story = []
    def add(text, kind="body"):
        story.append(para(text, kind))

    add("Anatomy supervision, uncertainty modeling and perturbation consistency for chest radiograph classification", "title")
    add("A retrospective comparison of eight DenseNet-121 configurations", "head")
    add("Abstract", "section")
    add("<b>Objective.</b> To estimate how combining three training and inference components changes the ability of a multilabel classifier to rank six chest radiographic findings.")
    add("<b>Design.</b> We used a selected cohort of 20,000 frontal MIMIC-CXR-JPG images. We selected checkpoints on a patient-disjoint validation split and compared the full model with a common baseline on 2,000 test radiographs from 275 patients. The primary outcome was mean class-wise average precision (macro AP). We also assessed radiologist-annotated reports covering 596 studies from 268 patients.")
    add(f'<b>Results.</b> Internal macro AP was {ap["candidate_estimate"]:.3f} with AUR-Net and {ap["reference_estimate"]:.3f} with the baseline. The paired difference was {ap["interval"]["point_estimate"]:+.3f} (95% CI {ci(ap)}). The macro AUROC difference was {roc["interval"]["point_estimate"]:+.3f} (95% CI {ci(roc)}). With strict expert report labels, macro AP was {strict["candidate_estimate"]:.3f} and {strict["reference_estimate"]:.3f}, respectively. Only {strict["interval"]["valid_replicates"]:,} of 2,000 resamples supported the strict macro interval, below the required 1,900.')
    add("<b>Interpretation.</b> The full configuration improved average precision against the internal report-derived labels. The gain did not recur under the strict expert definition. The sampling intervals describe two specific fitted models. Performance in a different institution remains an open question for this internal analysis.")
    add("Study question", "head")
    add("Report-derived labels, organ pseudo-masks and intensity perturbations supply distinct forms of supervision. We asked whether they improve ranking in combination, how the component combinations compare, and how conclusions change when radiologists' report annotations supply the reference. The protocol designated full model versus baseline as the primary comparison.")
    story.append(PageBreak())

    add("Data and reference standards", "section")
    add(f'The candidate manifest contained {selected["candidate_pool_v2"]["images"]:,} frontal images from {selected["candidate_pool_v2"]["patients"]:,} patients. The retained cohort included {selected["selected_mimic"]["images"]:,} images from {selected["selected_mimic"]["patients"]:,} patients. Selection followed the saved project manifest. The available selection evidence does not establish consecutive or random sampling. Source resources were MIMIC-CXR-JPG [1] and CheXmask [2].')
    rows = []
    for label, key in [("Training", "train"), ("Validation", "validate"), ("Internal test", "test")]:
        s = audit["split_summary"][key]
        rows.append([label, *[f'{v:,}' for v in [s["images"], s["studies"], s["patients"], s["views"]["AP"], s["views"]["PA"]]]])
    story.extend(table(["MIMIC split", "Images", "Studies", "Patients", "AP views", "PA views"], rows,
                       [102, 76, 76, 73, 83, 83]))
    add("We found zero shared patient, study or image identifiers or identical processed pixel arrays across development splits. Grayscale images were supplied at 224 by 224 pixels, replicated across three channels and normalized with ImageNet statistics. AP and PA denote anteroposterior and posteroanterior projections.", "note")
    add("Outcome definition", "head")
    add(f'The six findings were atelectasis, cardiomegaly, consolidation, pneumonia, pneumothorax and pleural effusion. The internal reference used explicit positive and negative report labels. Exactly {candidate["valid_label_positions"]:,} of {candidate["total_label_positions"]:,} image-finding combinations contributed to internal performance metrics. Each class therefore has its own denominator.')
    overlap = audit["overlap"]["test/expert"]
    add(f'The expert analysis used {audit["expert_images"]} frontal images. We averaged predictions within each study before scoring. Strict labels provided {expert[CANDIDATE]["valid_label_positions"]:,} evaluable study-finding combinations. The internal and expert cohorts shared {overlap["dicom_id"]} images and {overlap["subject_id"]} patients. The expert comparison changes the label reference and the evaluation unit within MIMIC. Both expert and internal test cohorts were disjoint from development patients.')
    add("Model and training", "head")
    add("Each configuration used an ImageNet-initialized DenseNet-121 with global average pooling and six logits [3]. An auxiliary decoder predicted the lungs and heart from early and late feature maps using equal parts binary cross-entropy and soft Dice loss. CheXmask supplied organ pseudo-masks. The classifier required only the radiograph at inference.")
    add("The uncertainty configuration assigned uncertain labels a target of 0.5 with weight 0.3 and averaged 20 predictions from a head with 20% dropout [4]. A single validation-fitted temperature calibrated the logits [5]. The baseline ignored uncertain observations. The robustness loss penalized mean squared differences between clean and perturbed probabilities. Both auxiliary losses had coefficient 0.1 when active.")
    story.append(PageBreak())

    add("Statistical analysis and primary results", "section")
    add("AdamW used learning rate and weight decay of 0.0001, mixed precision and an effective batch of 16. Positive class weights were the square roots of training negative-to-positive ratios clipped to [1, 3]. We selected the epoch with highest validation macro AP, with five epochs of patience and a 20-epoch maximum. Per-class F1 thresholds used validation data. Fewer than ten positive or ten negative validation labels triggered a threshold of 0.5.")
    add("We specified the analysis during training and before held-out performance was computed, without public preregistration. We resampled patients with replacement, retained their images or studies and compared the same patients in both models. Percentile intervals used 2,000 paired draws and required at least 1,900 defined draws. AUROC was secondary. Additional comparisons have nominal intervals without multiplicity adjustment. All experiments used training seed 42.")
    add("Table 1. Internal performance, full model minus baseline", "head")
    rows = []
    for label, key in [("Macro AP", ap_key), ("Macro AUROC", roc_key), ("Macro Brier", "macro/brier_score"),
                       ("Macro ECE", "macro/ece"), ("Macro NLL", "macro/nll")]:
        r = comparison["internal"][key]
        rows.append([label, f'{r["reference_estimate"]:.3f}', f'{r["candidate_estimate"]:.3f}',
                     f'{r["interval"]["point_estimate"]:+.3f}', ci(r)])
    story.extend(table(["Metric", "Baseline", "AUR-Net", "Difference", "95% interval"], rows, [115, 77, 77, 92, 132]))
    add("Brier score, expected calibration error (ECE) and negative log likelihood (NLL) favor smaller values. They reflect the entire prediction pipeline, including validation-fitted calibration where enabled.", "note")
    add("Table 2. Internal class-specific support and ranking", "head")
    rows = []
    for cls, result in candidate["per_class"].items():
        support = result["support"]
        rows.append([cls, str(support["positive_support"]), str(support["negative_support"]),
                     f'{internal[BASELINE]["per_class"][cls]["metrics"]["average_precision"]:.3f}',
                     f'{result["metrics"]["average_precision"]:.3f}', f'{result["metrics"]["auroc"]:.3f}'])
    story.extend(table(["Finding", "Pos", "Neg", "Baseline AP", "AUR AP", "AUR AUROC"], rows, [119, 44, 43, 94, 91, 102]))
    add("AP depends on the positive proportion among evaluable observations. Atelectasis had 471 positive and 12 negative labels. A high AP for this finding coexisted with limited specificity at the frozen threshold.", "note")
    story.append(PageBreak())

    add("Component comparisons and expert labels", "section")
    add("Table 3. All eight completed experiments, reported in protocol order", "head")
    labels = ["Baseline", "Anatomy", "Uncertainty", "Robustness", "Anatomy + uncertainty", "Anatomy + robustness",
              "Uncertainty + robustness", "AUR-Net (all three)"]
    rows = []
    for n, label in zip(names, labels):
        val = read(EVAL / n / "validation.json")
        rows.append([label, str(val["selected_epoch"]), f'{val["selection_macro_ap"]:.3f}',
                     f'{internal[n]["primary_metric"]["value"]:.4f}', f'{internal[n]["secondary_metric"]["value"]:.3f}',
                     f'{expert[n]["primary_metric"]["value"]:.3f}'])
    story.extend(table(["Configuration", "Epoch", "Val AP", "Test AP", "Test AUROC", "Expert AP"], rows,
                       [162, 45, 65, 68, 82, 71]))
    add("Macro averages. Expert AP uses strict study-level labels. The anatomy-plus-uncertainty and full configurations differed by less than 0.001 in internal AP. One fitted model per configuration limits inference about the contributions of individual components.", "note")
    add("Table 4. Expert study-level AP by reference definition", "head")
    rows = []
    for label, key in policies.items():
        r = comparison[key][ap_key]
        rows.append([label, f'{r["reference_estimate"]:.3f}', f'{r["candidate_estimate"]:.3f}',
                     f'{r["interval"]["point_estimate"]:+.4f}', ci(r), str(r["interval"]["valid_replicates"])])
    story.extend(table(["Definition", "Baseline", "AUR-Net", "Delta", "95% interval", "Draws"], rows,
                       [128, 66, 68, 59, 120, 52]))
    add("Strict scoring uses explicit positives and negatives. The extended policy also infers negatives from eligible no-finding reports. The third policy treats unmentioned findings as negative. Uncertain observations stay excluded. For strict atelectasis, 172 positives and two negatives limited the number of defined resamples.", "note")
    add("Sensitivity to projection and image perturbation", "head")
    groups = read(EVAL / CANDIDATE / "internal/projection_subgroups.json")["groups"]
    stress = read(EVAL / CANDIDATE / "internal/stress_tests.json")
    add(f'AUR-Net macro AP was {groups["AP"]["primary_metric"]["value"]:.3f} on AP views and {groups["PA"]["primary_metric"]["value"]:.3f} on PA views. Compared with clean images, the macro AP decrease was {stress["gamma"]["macro_ap_drop"]:.3f} for a gamma exponent of 0.8 and {stress["noise"]["macro_ap_drop"]:.3f} for Gaussian noise with standard deviation 0.03 on the unit intensity scale. Projection groups can differ in disease mix, and these two perturbations cover a limited range of acquisition changes.')
    organs = read(EVAL / CANDIDATE / "internal/anatomy.json")["organs"]
    add("Mean Dice agreement with the pseudo-mask reference was " + ", ".join(
        f'{organs[k]["dice"]:.3f} for the {k.lower()}' for k in ("Left Lung", "Right Lung", "Heart")) + ".")
    story.append(PageBreak())

    add("Interpretation and reproducibility", "section")
    add("The gain on the primary internal endpoint was consistent with positive differences across its patient-bootstrap interval. Under strict expert scoring, the estimated AP difference changed direction. Both sensitivity intervals for expert AP included zero. Different reference definitions, study aggregation and case mix may contribute to the discrepancy. These data cannot distinguish their individual effects.")
    add("The retrospective cohort contains selected frontal images with substantial missingness in finding labels. The expert population overlaps the internal test set. Organ masks are model-derived and offer an imperfect reference for segmentation. A single initialization seed omits training-run variability. The experiment estimates ranking and calibration on recorded labels. Clinical outcomes, prospective utility and generalization to other institutions require separate evidence.")
    add("External validation and reproducibility", "head")
    add("The specified external cohort comprises the 3,000 images of the official VinDr-CXR test split [6]. This internal-analysis manuscript contains MIMIC estimates only. The external protocol uses fixed checkpoints, validation-derived thresholds and calibration. It also specifies exploratory comparison of class activation maps with available lesion boxes. Reporting that analysis requires the complete verified image cohort.")
    add("The project retains all eight training histories, saved model parameters, validation artifacts, held-out predictions and their digests. An independently implemented rank statistic reproduced macro AP and AUROC differences and the available confidence limits under each MIMIC reference policy to absolute tolerance 10<super>-12</super>. The original training sources remain archived for reproduction. The evaluation code clamps floating-point roundoff at the theoretical limits of ranking scores.")
    add("Data availability and declarations", "head")
    add("The source datasets are distributed under their respective access conditions [1,2,6]. This draft reports aggregate findings. Authorship, affiliations, funding, competing interests and the applicable institutional ethics determination require confirmation by the investigators before submission.", "note")
    add("References", "head")
    refs = [
        ("Johnson A et al. MIMIC-CXR-JPG, version 2.1.0. PhysioNet, 2024.", "https://doi.org/10.13026/jsn5-t979"),
        ("Gaggion N et al. CheXmask Database, version 1.0.0. PhysioNet.", "https://doi.org/10.13026/3705-zg36"),
        ("Huang G et al. Densely Connected Convolutional Networks. CVPR, 2017.", "https://openaccess.thecvf.com/content_cvpr_2017/html/Huang_Densely_Connected_Convolutional_CVPR_2017_paper.html"),
        ("Gal Y, Ghahramani Z. Dropout as a Bayesian Approximation. ICML, 2016.", "https://proceedings.mlr.press/v48/gal16.html"),
        ("Guo C et al. On Calibration of Modern Neural Networks. ICML, 2017.", "https://proceedings.mlr.press/v70/guo17a.html"),
        ("Nguyen HQ et al. VinDr-CXR, version 1.0.0. PhysioNet.", "https://doi.org/10.13026/3akn-b287"),
    ]
    for i, (title, url) in enumerate(refs, 1):
        add(f'{i}. {escape(title)} <link href="{url}" color="#21616b">Source</link>', "note")

    destination = OUTPUT / "reports/manuscript/aur_net_internal_analysis.pdf"
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".pdf.tmp")
    doc = SimpleDocTemplate(str(tmp), pagesize=A4, leftMargin=48, rightMargin=48, topMargin=59, bottomMargin=51,
                            title="AUR-Net: retrospective internal evaluation of six chest radiograph findings",
                            author="AUR-Net research project")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    os.replace(tmp, destination)
    print(destination)


if __name__ == "__main__":
    main()
