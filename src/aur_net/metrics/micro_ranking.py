from __future__ import annotations

import math

from dataclasses import dataclass

import numpy as np

from .masked import (
    CLASSES,
    MaskedMetricsError,
    prepare_masked_multilabel,
)

from .ranking import (
    RankingMetricsError,
    compute_binary_ranking,
)


class MicroRankingError(ValueError):
    pass


@dataclass(frozen=True)
class MicroRankingResult:

    auroc: float

    average_precision: float

    sample_count: int

    total_label_positions: int

    valid_support: int

    positive_support: int

    negative_support: int

    ignored_support: int

    undefined_reason: str | None

    @property
    def defined(self):

        return (
            math.isfinite(self.auroc)
            and math.isfinite(
                self.average_precision
            )
        )

    @property
    def prevalence(self):

        return (
            self.positive_support
            / self.valid_support
            if self.valid_support
            else math.nan
        )

    @property
    def aggregation(self):

        return "micro"

    def to_dict(self):

        return {
            "aggregation": self.aggregation,
            "auroc": (
                self.auroc
                if math.isfinite(self.auroc)
                else None
            ),
            "average_precision": (
                self.average_precision
                if math.isfinite(
                    self.average_precision
                )
                else None
            ),
            "sample_count":
                self.sample_count,
            "total_label_positions":
                self.total_label_positions,
            "valid_support":
                self.valid_support,
            "positive_support":
                self.positive_support,
            "negative_support":
                self.negative_support,
            "ignored_support":
                self.ignored_support,
            "prevalence": (
                self.prevalence
                if math.isfinite(
                    self.prevalence
                )
                else None
            ),
            "defined": self.defined,
            "undefined_reason":
                self.undefined_reason,
        }


def compute_micro_ranking_metrics(
    targets,
    probabilities,
    evaluation_mask,
):

    try:

        data = prepare_masked_multilabel(
            targets,
            probabilities,
            evaluation_mask,
        )

    except MaskedMetricsError as error:

        raise MicroRankingError(
            str(error)
        ) from error

    pooled_targets = data.targets[
        data.evaluation_mask
    ]

    pooled_probabilities = data.probabilities[
        data.evaluation_mask
    ]

    valid_support = int(
        pooled_targets.size
    )

    positive_support = int(
        np.count_nonzero(
            pooled_targets == 1
        )
    )

    negative_support = (
        valid_support - positive_support
    )

    if valid_support == 0:

        auroc = math.nan
        average_precision = math.nan
        undefined_reason = "zero_valid_support"

    elif positive_support == 0:

        auroc = math.nan
        average_precision = math.nan
        undefined_reason = "no_positive_support"

    elif negative_support == 0:

        auroc = math.nan
        average_precision = math.nan
        undefined_reason = "no_negative_support"

    else:

        try:

            result = compute_binary_ranking(
                pooled_probabilities,
                pooled_targets,
                np.ones(
                    valid_support,
                    dtype=bool
                ),
                class_name="Micro",
            )

        except RankingMetricsError as error:

            raise MicroRankingError(
                str(error)
            ) from error

        auroc = float(result.auroc)

        average_precision = float(
            result.average_precision
        )

        undefined_reason = None

        if not (
            math.isfinite(auroc)
            and math.isfinite(
                average_precision
            )
        ):

            raise MicroRankingError(
                "Unexpected undefined pooled ranking"
            )

    return MicroRankingResult(
        auroc=auroc,
        average_precision=average_precision,
        sample_count=data.sample_count,
        total_label_positions=(
            data.total_label_positions
        ),
        valid_support=valid_support,
        positive_support=positive_support,
        negative_support=negative_support,
        ignored_support=(
            data.ignored_label_positions
        ),
        undefined_reason=undefined_reason,
    )
