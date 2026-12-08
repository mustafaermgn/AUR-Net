from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .masked import prepare_masked_multilabel

from .cluster_sampling import (
    build_cluster_index,
    iter_cluster_samples,
)

from .unified import compute_unified_metrics

from .metric_vector import (
    VECTOR_SIZE,
    METRIC_POSITIONS,
    extract_metric_vector,
    metric_vector_to_dict,
)

from .fixed_macro_support import (
    FixedMacroSupport,
    build_fixed_macro_support,
    extract_fixed_metric_vector,
)


DEFAULT_REPLICATES = 2000
DEFAULT_SEED = 42


class BootstrapEngineError(ValueError):
    pass


def _readonly(array, dtype):

    result = np.array(
        array,
        dtype=dtype,
        copy=True,
        order="C",
    )

    result.setflags(write=False)

    return result


def _validate_integer(value, name, minimum, maximum=None):

    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
    ):
        raise BootstrapEngineError(
            f"{name} must be an integer"
        )

    value = int(value)

    if value < minimum:
        raise BootstrapEngineError(
            f"{name} below minimum"
        )

    if maximum is not None and value > maximum:
        raise BootstrapEngineError(
            f"{name} above maximum"
        )

    return value


@dataclass(frozen=True, eq=False)
class BootstrapEngineResult:

    point_estimates: np.ndarray
    replicate_metrics: np.ndarray
    fixed_macro_support: FixedMacroSupport
    sample_sizes: np.ndarray
    unique_cluster_counts: np.ndarray
    valid_label_counts: np.ndarray
    original_sample_count: int
    original_cluster_count: int
    original_valid_label_count: int
    thresholds: tuple[float, ...]
    n_replicates: int
    seed: int
    sampling_sha256: str

    @property
    def valid_replicate_counts(self):

        return _readonly(
            np.isfinite(
                self.replicate_metrics
            ).sum(axis=0),
            np.int64,
        )

    @property
    def undefined_replicate_counts(self):

        return _readonly(
            self.n_replicates
            - self.valid_replicate_counts,
            np.int64,
        )

    @property
    def valid_fractions(self):

        return _readonly(
            self.valid_replicate_counts
            / self.n_replicates,
            np.float64,
        )

    def to_dict(self):

        return {
            "schema": "bootstrap_engine_v1",
            "n_replicates": self.n_replicates,
            "seed": self.seed,
            "original_sample_count": (
                self.original_sample_count
            ),
            "original_cluster_count": (
                self.original_cluster_count
            ),
            "original_valid_label_count": (
                self.original_valid_label_count
            ),
            "thresholds": list(self.thresholds),
            "sampling_sha256": self.sampling_sha256,
            "point_estimates": metric_vector_to_dict(
                self.point_estimates
            ),
            "fixed_macro_support": (
                self.fixed_macro_support.to_dict()
            ),
            "replicate_shape": list(
                self.replicate_metrics.shape
            ),
            "replicate_dtype": str(
                self.replicate_metrics.dtype
            ),
            "sample_size_summary": {
                "minimum": int(self.sample_sizes.min()),
                "maximum": int(self.sample_sizes.max()),
                "mean": float(self.sample_sizes.mean()),
            },
            "valid_replicate_counts": {
                position.key: int(count)
                for position, count in zip(
                    METRIC_POSITIONS,
                    self.valid_replicate_counts,
                )
            },
            "undefined_replicate_counts": {
                position.key: int(count)
                for position, count in zip(
                    METRIC_POSITIONS,
                    self.undefined_replicate_counts,
                )
            },
        }


def run_multilabel_bootstrap(
    targets,
    probabilities,
    evaluation_mask,
    cluster_ids,
    thresholds=0.5,
    *,
    n_replicates=DEFAULT_REPLICATES,
    seed=DEFAULT_SEED,
    progress_callback=None,
):

    n_replicates = _validate_integer(
        n_replicates,
        "n_replicates",
        1,
    )

    seed = _validate_integer(
        seed,
        "seed",
        0,
        2**32 - 1,
    )

    if (
        progress_callback is not None
        and not callable(progress_callback)
    ):
        raise BootstrapEngineError(
            "Progress callback must be callable"
        )

    prepared = prepare_masked_multilabel(
        targets,
        probabilities,
        evaluation_mask,
        thresholds,
    )

    if prepared.sample_count == 0:
        raise BootstrapEngineError(
            "Bootstrap requires nonempty records"
        )

    cluster_index = build_cluster_index(
        cluster_ids
    )

    if (
        cluster_index.sample_count
        != prepared.sample_count
    ):
        raise BootstrapEngineError(
            "Cluster and record counts differ"
        )

    if cluster_index.cluster_count < 2:
        raise BootstrapEngineError(
            "At least two clusters are required"
        )

    original = compute_unified_metrics(
        prepared.targets,
        prepared.probabilities,
        prepared.evaluation_mask,
        prepared.thresholds,
    )

    point_estimates = extract_metric_vector(
        original
    )

    fixed_support = build_fixed_macro_support(
        original
    )

    replicate_metrics = np.empty(
        (n_replicates, VECTOR_SIZE),
        dtype=np.float64,
    )

    sample_sizes = np.empty(
        n_replicates,
        dtype=np.int64,
    )

    unique_cluster_counts = np.empty(
        n_replicates,
        dtype=np.int64,
    )

    valid_label_counts = np.empty(
        n_replicates,
        dtype=np.int64,
    )

    sampling_digest = hashlib.sha256()

    completed = 0

    for sample in iter_cluster_samples(
        cluster_index,
        n_replicates=n_replicates,
        seed=seed,
    ):

        if sample.replicate_index != completed:
            raise BootstrapEngineError(
                "Unexpected replicate order"
            )

        indices = sample.row_indices

        replicate = compute_unified_metrics(
            prepared.targets[indices],
            prepared.probabilities[indices],
            prepared.evaluation_mask[indices],
            prepared.thresholds,
        )

        replicate_metrics[completed] = (
            extract_fixed_metric_vector(
                replicate,
                fixed_support,
            )
        )

        sample_sizes[completed] = (
            sample.sample_count
        )

        unique_cluster_counts[completed] = (
            sample.unique_cluster_count
        )

        valid_label_counts[completed] = (
            replicate.valid_label_positions
        )

        canonical_indices = np.asarray(
            indices,
            dtype="<i8",
        )

        sampling_digest.update(
            np.asarray(
                [len(indices)],
                dtype="<i8",
            ).tobytes()
        )

        sampling_digest.update(
            canonical_indices.tobytes()
        )

        completed += 1

        if progress_callback is not None:

            progress_callback(
                completed,
                n_replicates,
            )

    if completed != n_replicates:
        raise BootstrapEngineError(
            "Incomplete bootstrap stream"
        )

    if np.isinf(replicate_metrics).any():
        raise BootstrapEngineError(
            "Infinite bootstrap metric"
        )

    return BootstrapEngineResult(
        point_estimates=_readonly(
            point_estimates,
            np.float64,
        ),
        replicate_metrics=_readonly(
            replicate_metrics,
            np.float64,
        ),
        fixed_macro_support=fixed_support,
        sample_sizes=_readonly(
            sample_sizes,
            np.int64,
        ),
        unique_cluster_counts=_readonly(
            unique_cluster_counts,
            np.int64,
        ),
        valid_label_counts=_readonly(
            valid_label_counts,
            np.int64,
        ),
        original_sample_count=prepared.sample_count,
        original_cluster_count=cluster_index.cluster_count,
        original_valid_label_count=(
            prepared.valid_label_positions
        ),
        thresholds=tuple(
            float(value)
            for value in prepared.thresholds
        ),
        n_replicates=n_replicates,
        seed=seed,
        sampling_sha256=sampling_digest.hexdigest(),
    )
