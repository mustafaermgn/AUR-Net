"""Report the prespecified contrasts in the paired bootstrap research protocol."""

from .bootstrap_intervals import BootstrapIntervalsError
from .calibration import METRIC_NAMES as LOWER_IS_BETTER
from .confidence_intervals import ConfidenceIntervalResult
from .metric_vector import METRICS, METRIC_POSITIONS, metric_vector_to_dict
from .paired_bootstrap_engine import PairedBootstrapEngineResult
from .paired_bootstrap_intervals import integrate_paired_bootstrap_intervals
from .paired_prediction_validation import EvaluationPredictionRecord
from .prediction_provenance import canonical_sha256
from .unified import PRIMARY_METRIC, SECONDARY_METRIC


PRIMARY_PAIR = ("e07_aur_net", "e00_baseline")


def interpret_difference_interval(metric_name: str, interval: ConfidenceIntervalResult) -> str:
    """Identify the model favored by the nominal interval, including zero at either endpoint."""
    if metric_name not in METRICS:
        raise ValueError(f"Unknown metric: {metric_name}")
    if not interval.defined:
        return "undefined"
    if interval.lower <= 0 <= interval.upper:
        return "unresolved"
    candidate_favored = (interval.lower > 0) == (metric_name not in LOWER_IS_BETTER)
    return "favors_candidate" if candidate_favored else "favors_reference"


def _contrast_role(pair, position):
    if pair == PRIMARY_PAIR and position.aggregation == "macro":
        name = f"macro_{position.metric_name}"
        if name == PRIMARY_METRIC:
            return "primary"
        if name == SECONDARY_METRIC:
            return "secondary"
    return "exploratory"


def _bound_record(record, expected_hash):
    if not isinstance(record, EvaluationPredictionRecord):
        raise BootstrapIntervalsError("An evaluation prediction record is required.")
    payload = record.to_dict()
    digest = payload.pop("record_sha256")
    if digest != expected_hash or canonical_sha256(payload) != expected_hash:
        raise BootstrapIntervalsError("Prediction record does not match this model in the run.")
    return {**payload, "record_sha256": digest}


def build_paired_comparison_report(
    engine: PairedBootstrapEngineResult,
    *,
    candidate: EvaluationPredictionRecord,
    reference: EvaluationPredictionRecord,
) -> dict:
    """Summarize a validated run and its two records as a strict JSON-compatible report.

    Each row uses the candidate and reference estimates from the original evaluation
    records. The interval uses their differences on matched patient-cluster draws.
    """
    if not isinstance(engine, PairedBootstrapEngineResult) or not engine.artifact_integrity_verified:
        raise BootstrapIntervalsError("Use an artifact-verified paired bootstrap run.")

    candidate_record = _bound_record(candidate, engine.candidate_record_sha256)
    reference_record = _bound_record(reference, engine.reference_record_sha256)
    pair = (candidate.identity.experiment_id, reference.identity.experiment_id)
    intervals = integrate_paired_bootstrap_intervals(engine)
    candidate_values = metric_vector_to_dict(engine.candidate_point_estimates)
    reference_values = metric_vector_to_dict(engine.reference_point_estimates)
    report = intervals.to_dict()
    for position, item, row in zip(METRIC_POSITIONS, intervals.intervals, report["intervals"], strict=True):
        row.update(
            key=position.key,
            candidate_estimate=candidate_values[position.key],
            reference_estimate=reference_values[position.key],
            better_value="lower" if position.metric_name in LOWER_IS_BETTER else "higher",
            contrast_role=_contrast_role(pair, position),
            nominal_direction=interpret_difference_interval(position.metric_name, item.interval),
        )

    report.update(
        schema="paired_comparison_report_v1",
        protocol="paired_bootstrap_contract_v1",
        candidate=candidate_record,
        reference=reference_record,
        original_sample_count=engine.original_sample_count,
        original_cluster_count=engine.original_cluster_count,
        original_valid_label_count=engine.original_valid_label_count,
        prediction_origin_attested=False,
        multiplicity_adjusted=False,
        includes_training_seed_variability=False,
        equivalence_claim_allowed=False,
        clinical_superiority_claim_allowed=False,
    )
    return report
