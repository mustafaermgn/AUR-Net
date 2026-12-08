"""Nominal percentile intervals for candidate-minus-reference metric differences."""

from dataclasses import dataclass

import numpy as np

from .bootstrap_intervals import (
    N_REPLICATES,
    BootstrapIntervalsError,
    BootstrapIntervalsResult,
    compute_bootstrap_intervals,
)
from .metric_vector import METRIC_POSITIONS
from .paired_bootstrap_engine import DEFAULT_SEED, PairedBootstrapEngineResult
from .paired_macro_support import PairedMacroSupport


@dataclass(frozen=True)
class PairedDifferenceIntervals(BootstrapIntervalsResult):
    def to_dict(self):
        return {
            **super().to_dict(),
            "schema": "paired_difference_intervals_v1",
            "comparison_direction": "candidate_minus_reference",
        }


def compute_paired_difference_intervals(
    point_differences: np.ndarray,
    replicate_differences: np.ndarray,
) -> PairedDifferenceIntervals:
    """Use original differences and one jointly evaluated pair per replicate row."""
    result = compute_bootstrap_intervals(point_differences, replicate_differences)
    for position in METRIC_POSITIONS:
        if position.metric_name == "nll":
            continue
        col = position.index
        if abs(point_differences[col]) > 1 or (np.abs(replicate_differences[:, col]) > 1).any():
            raise BootstrapIntervalsError(f"Difference outside [-1, 1] for {position.key}.")

    return PairedDifferenceIntervals(result.intervals)


@dataclass(frozen=True)
class PairedBootstrapIntervals(PairedDifferenceIntervals):
    seed: int
    dataset_id: str
    evaluation_policy: str
    fixed_macro_support: PairedMacroSupport
    sampling_sha256: str
    canonical_records_sha256: str
    candidate_record_sha256: str | None
    reference_record_sha256: str | None
    artifact_integrity_verified: bool
    research_fixture: bool | None

    def to_dict(self):
        return {
            **super().to_dict(),
            "schema": "paired_bootstrap_intervals_v1",
            "seed": self.seed,
            "dataset_id": self.dataset_id,
            "evaluation_policy": self.evaluation_policy,
            "fixed_macro_support": self.fixed_macro_support.to_dict(),
            "sampling_sha256": self.sampling_sha256,
            "canonical_records_sha256": self.canonical_records_sha256,
            "candidate_record_sha256": self.candidate_record_sha256,
            "reference_record_sha256": self.reference_record_sha256,
            "artifact_integrity_verified": self.artifact_integrity_verified,
            "research_fixture": self.research_fixture,
        }


def integrate_paired_bootstrap_intervals(
    engine_result: PairedBootstrapEngineResult,
) -> PairedBootstrapIntervals:
    """Summarize one paired engine run using its original fixed macro support."""
    if not isinstance(engine_result, PairedBootstrapEngineResult):
        raise BootstrapIntervalsError("A paired bootstrap engine result is required.")
    if engine_result.n_replicates != N_REPLICATES or engine_result.seed != DEFAULT_SEED:
        raise BootstrapIntervalsError(
            f"The paired protocol requires {N_REPLICATES} replicates and seed {DEFAULT_SEED}."
        )

    result = compute_paired_difference_intervals(
        engine_result.point_differences, engine_result.replicate_differences
    )
    return PairedBootstrapIntervals(
        intervals=result.intervals,
        seed=engine_result.seed,
        dataset_id=engine_result.dataset_id,
        evaluation_policy=engine_result.evaluation_policy,
        fixed_macro_support=engine_result.fixed_macro_support,
        sampling_sha256=engine_result.sampling_sha256,
        canonical_records_sha256=engine_result.canonical_records_sha256,
        candidate_record_sha256=engine_result.candidate_record_sha256,
        reference_record_sha256=engine_result.reference_record_sha256,
        artifact_integrity_verified=engine_result.artifact_integrity_verified,
        research_fixture=engine_result.research_fixture,
    )
