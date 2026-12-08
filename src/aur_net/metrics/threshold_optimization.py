from dataclasses import dataclass

import numpy as np

from aur_net.metrics.masked import (
    CLASSES,
    MaskedMetricsError,
    prepare_masked_multilabel
)

from aur_net.metrics.threshold_search import (
    ThresholdSearchResult,
    ThresholdSearchError,
    search_binary_threshold
)


class ThresholdOptimizationError(ValueError):
    pass


@dataclass(frozen=True)
class PerClassThresholdResult:

    class_name: str
    class_index: int
    search: ThresholdSearchResult

    @property
    def threshold(self):
        return self.search.threshold

    @property
    def optimized(self):
        return self.search.optimized

    @property
    def fallback_reason(self):
        return self.search.fallback_reason

    @property
    def default_f1(self):
        return self.search.default_f1

    @property
    def selected_f1(self):
        return self.search.selected_f1

    @property
    def f1_improvement(self):
        return self.search.f1_improvement

    def to_dict(self):
        return {
            "class_name": self.class_name,
            "class_index": self.class_index,
            **self.search.to_dict()
        }


@dataclass(frozen=True)
class MultilabelThresholdOptimizationResult:

    sample_count: int
    total_label_positions: int
    valid_label_positions: int
    ignored_label_positions: int
    per_class: tuple

    @property
    def classes(self):
        return tuple(
            item.class_name
            for item in self.per_class
        )

    @property
    def thresholds(self):
        result = np.array(
            [item.threshold for item in self.per_class],
            dtype=np.float64
        )

        result.setflags(write=False)

        return result

    @property
    def default_thresholds(self):
        result = np.full(
            len(self.per_class),
            0.5,
            dtype=np.float64
        )

        result.setflags(write=False)

        return result

    @property
    def optimized_class_count(self):
        return sum(
            item.optimized
            for item in self.per_class
        )

    @property
    def fallback_class_count(self):
        return (
            len(self.per_class)
            - self.optimized_class_count
        )

    @property
    def total_candidates(self):
        return sum(
            item.search.candidate_count
            for item in self.per_class
        )

    @property
    def optimized_classes(self):
        return tuple(
            item.class_name
            for item in self.per_class
            if item.optimized
        )

    @property
    def fallback_classes(self):
        return tuple(
            item.class_name
            for item in self.per_class
            if not item.optimized
        )

    def get_class(self, class_name):

        for item in self.per_class:

            if item.class_name == class_name:
                return item

        raise ThresholdOptimizationError(
            f"Unknown disease: {class_name}"
        )

    def to_dict(self):
        return {
            "sample_count": self.sample_count,

            "total_label_positions":
                self.total_label_positions,

            "valid_label_positions":
                self.valid_label_positions,

            "ignored_label_positions":
                self.ignored_label_positions,

            "classes":
                list(self.classes),

            "thresholds":
                self.thresholds.tolist(),

            "default_thresholds":
                self.default_thresholds.tolist(),

            "optimized_class_count":
                self.optimized_class_count,

            "fallback_class_count":
                self.fallback_class_count,

            "total_candidates":
                self.total_candidates,

            "optimized_classes":
                list(self.optimized_classes),

            "fallback_classes":
                list(self.fallback_classes),

            "per_class": {
                item.class_name: item.to_dict()
                for item in self.per_class
            }
        }


def optimize_multilabel_thresholds(
    targets,
    probabilities,
    evaluation_mask
):

    # Low-level optimization kernel.
    # Split enforcement is handled by the fitting API.

    try:

        prepared = prepare_masked_multilabel(
            targets,
            probabilities,
            evaluation_mask
        )

    except MaskedMetricsError as error:

        raise ThresholdOptimizationError(
            str(error)
        ) from error

    results = []

    for class_index, class_name in enumerate(CLASSES):

        class_data = prepared.get_class(class_name)

        try:

            search = search_binary_threshold(
                prepared.targets[:, class_index],
                prepared.probabilities[:, class_index],
                prepared.evaluation_mask[:, class_index]
            )

        except ThresholdSearchError as error:

            raise ThresholdOptimizationError(
                f"{class_name}: {error}"
            ) from error

        support = class_data.support

        if not (
            search.total_samples == support.total_samples
            and search.valid_samples == support.valid_samples
            and search.ignored_samples == support.ignored_samples
            and search.positive_support == support.positive_support
            and search.negative_support == support.negative_support
        ):

            raise ThresholdOptimizationError(
                f"Support mismatch: {class_name}"
            )

        results.append(
            PerClassThresholdResult(
                class_name=class_name,
                class_index=class_index,
                search=search
            )
        )

    if sum(
        item.search.valid_samples
        for item in results
    ) != prepared.valid_label_positions:

        raise ThresholdOptimizationError(
            "Global valid support mismatch."
        )

    if sum(
        item.search.ignored_samples
        for item in results
    ) != prepared.ignored_label_positions:

        raise ThresholdOptimizationError(
            "Global ignored support mismatch."
        )

    return MultilabelThresholdOptimizationResult(
        sample_count=prepared.sample_count,
        total_label_positions=prepared.total_label_positions,
        valid_label_positions=prepared.valid_label_positions,
        ignored_label_positions=prepared.ignored_label_positions,
        per_class=tuple(results)
    )
