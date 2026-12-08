
from dataclasses import dataclass

import numpy as np


DEFAULT_SEED = 42
DEFAULT_REPLICATES = 2000


class ClusterSamplingError(ValueError):
    pass


def _integer(value, name, minimum, maximum=None):

    if isinstance(value, (bool, np.bool_)):

        raise ClusterSamplingError(
            f"{name} cannot be boolean"
        )

    if not isinstance(
        value, (int, np.integer)
    ):

        raise ClusterSamplingError(
            f"{name} must be an integer"
        )

    value = int(value)

    if value < minimum:

        raise ClusterSamplingError(
            f"{name} is below its minimum"
        )

    if maximum is not None and value > maximum:

        raise ClusterSamplingError(
            f"{name} exceeds its maximum"
        )

    return value


def _readonly(array):

    result = np.array(
        array,
        dtype=np.int64,
        copy=True,
    )

    result.setflags(write=False)

    return result


def _normalize_cluster_ids(cluster_ids):

    if not isinstance(
        cluster_ids, np.ndarray
    ):

        raise ClusterSamplingError(
            "cluster_ids must be a numpy array"
        )

    if cluster_ids.ndim != 1:

        raise ClusterSamplingError(
            "cluster_ids must be one-dimensional"
        )

    if cluster_ids.size == 0:

        raise ClusterSamplingError(
            "cluster_ids cannot be empty"
        )

    normalized = []
    kinds = set()

    for raw in cluster_ids:

        if isinstance(
            raw, (bool, np.bool_)
        ):

            raise ClusterSamplingError(
                "Boolean cluster identifier"
            )

        if isinstance(
            raw, (int, np.integer)
        ):

            value = int(raw)
            kinds.add("integer")

        elif isinstance(
            raw, (str, np.str_)
        ):

            value = str(raw)

            if not value.strip():

                raise ClusterSamplingError(
                    "Empty cluster identifier"
                )

            if value != value.strip():

                raise ClusterSamplingError(
                    "Whitespace in cluster identifier"
                )

            if value.casefold() in {
                "nan", "none", "null",
                "<na>", "nat"
            }:

                raise ClusterSamplingError(
                    "Missing cluster identifier"
                )

            kinds.add("string")

        else:

            raise ClusterSamplingError(
                "Invalid or missing cluster identifier"
            )

        normalized.append(value)

    if len(kinds) != 1:

        raise ClusterSamplingError(
            "Mixed cluster identifier types"
        )

    return tuple(normalized)


@dataclass(frozen=True, eq=False)
class ClusterIndex:

    cluster_ids: tuple

    row_to_cluster: np.ndarray

    cluster_sizes: np.ndarray

    grouped_rows: np.ndarray

    offsets: np.ndarray

    @property
    def sample_count(self):

        return int(self.row_to_cluster.size)

    @property
    def cluster_count(self):

        return len(self.cluster_ids)

    def rows_for_cluster(self, position):

        position = _integer(
            position,
            "cluster position",
            0,
            self.cluster_count - 1,
        )

        start = int(self.offsets[position])
        end = int(self.offsets[position + 1])

        return _readonly(
            self.grouped_rows[start:end]
        )

    def to_dict(self):

        return {
            "sample_count": self.sample_count,
            "cluster_count": self.cluster_count,
            "minimum_cluster_size":
                int(self.cluster_sizes.min()),
            "maximum_cluster_size":
                int(self.cluster_sizes.max()),
            "mean_cluster_size":
                float(self.cluster_sizes.mean()),
            "multi_record_clusters":
                int(np.sum(self.cluster_sizes > 1)),
        }


def build_cluster_index(cluster_ids):

    normalized = _normalize_cluster_ids(
        cluster_ids
    )

    unique_ids = []
    lookup = {}

    positions = np.empty(
        len(normalized),
        dtype=np.int64,
    )

    for row, identifier in enumerate(
        normalized
    ):

        if identifier not in lookup:

            lookup[identifier] = len(unique_ids)

            unique_ids.append(identifier)

        positions[row] = lookup[identifier]

    sizes = np.bincount(
        positions,
        minlength=len(unique_ids),
    ).astype(np.int64)

    grouped_rows = np.argsort(
        positions,
        kind="stable",
    )

    offsets = np.concatenate(
        (
            np.zeros(1, dtype=np.int64),
            np.cumsum(
                sizes,
                dtype=np.int64,
            ),
        )
    )

    return ClusterIndex(
        cluster_ids=tuple(unique_ids),
        row_to_cluster=_readonly(positions),
        cluster_sizes=_readonly(sizes),
        grouped_rows=_readonly(grouped_rows),
        offsets=_readonly(offsets),
    )


@dataclass(frozen=True, eq=False)
class ClusterSample:

    replicate_index: int

    drawn_cluster_positions: np.ndarray

    row_indices: np.ndarray

    cluster_multiplicity: np.ndarray

    @property
    def sample_count(self):

        return int(self.row_indices.size)

    @property
    def drawn_cluster_count(self):

        return int(
            self.drawn_cluster_positions.size
        )

    @property
    def unique_cluster_count(self):

        return int(
            np.count_nonzero(
                self.cluster_multiplicity
            )
        )

    def to_dict(self):

        return {
            "replicate_index":
                self.replicate_index,
            "sample_count":
                self.sample_count,
            "drawn_cluster_count":
                self.drawn_cluster_count,
            "unique_cluster_count":
                self.unique_cluster_count,
        }


def expand_cluster_draws(
    cluster_index,
    drawn_cluster_positions,
    *,
    replicate_index=0,
):

    if not isinstance(
        cluster_index, ClusterIndex
    ):

        raise ClusterSamplingError(
            "Invalid cluster index"
        )

    replicate_index = _integer(
        replicate_index,
        "replicate_index",
        0,
    )

    draws = drawn_cluster_positions

    if not isinstance(draws, np.ndarray):

        raise ClusterSamplingError(
            "Cluster draws must be a numpy array"
        )

    if draws.ndim != 1:

        raise ClusterSamplingError(
            "Cluster draws must be one-dimensional"
        )

    if draws.dtype.kind not in "iu":

        raise ClusterSamplingError(
            "Cluster draws must contain integers"
        )

    count = cluster_index.cluster_count

    if draws.size != count:

        raise ClusterSamplingError(
            "Incorrect cluster draw count"
        )

    if np.any(draws < 0) or np.any(draws >= count):

        raise ClusterSamplingError(
            "Cluster draw outside valid range"
        )

    draws = draws.astype(
        np.int64,
        copy=True,
    )

    multiplicity = np.bincount(
        draws,
        minlength=count,
    )

    sizes = cluster_index.cluster_sizes[draws]

    total_rows = sum(
        int(size) for size in sizes
    )

    rows = np.empty(
        total_rows,
        dtype=np.int64,
    )

    cursor = 0

    for position, size in zip(draws, sizes):

        start = int(
            cluster_index.offsets[position]
        )

        end = int(
            cluster_index.offsets[position + 1]
        )

        size = int(size)

        rows[cursor:cursor + size] = (
            cluster_index.grouped_rows[start:end]
        )

        cursor += size

    return ClusterSample(
        replicate_index=replicate_index,
        drawn_cluster_positions=_readonly(draws),
        row_indices=_readonly(rows),
        cluster_multiplicity=_readonly(
            multiplicity
        ),
    )


def iter_cluster_samples(
    cluster_index,
    *,
    n_replicates=DEFAULT_REPLICATES,
    seed=DEFAULT_SEED,
):

    if not isinstance(
        cluster_index, ClusterIndex
    ):

        raise ClusterSamplingError(
            "Invalid cluster index"
        )

    if cluster_index.cluster_count < 2:

        raise ClusterSamplingError(
            "At least two independent clusters required"
        )

    n_replicates = _integer(
        n_replicates,
        "n_replicates",
        1,
    )

    seed = _integer(
        seed,
        "seed",
        0,
        2**32 - 1,
    )

    def generate():

        rng = np.random.Generator(
            np.random.PCG64(seed)
        )

        for replicate_index in range(
            n_replicates
        ):

            draws = rng.integers(
                0,
                cluster_index.cluster_count,
                size=cluster_index.cluster_count,
                dtype=np.int64,
            )

            yield expand_cluster_draws(
                cluster_index,
                draws,
                replicate_index=replicate_index,
            )

    return generate()
