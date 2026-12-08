
import math

from dataclasses import dataclass
from fractions import Fraction

import numpy as np


CONFIDENCE_LEVEL = 0.95
LOWER_QUANTILE = 0.025
UPPER_QUANTILE = 0.975
MIN_VALID_FRACTION = 0.95
DEFAULT_REPLICATES = 2000


class ConfidenceIntervalError(ValueError):
    pass


def _finite_or_none(value):

    return (
        float(value)
        if math.isfinite(value)
        else None
    )


def _validate_point_estimate(value):

    if isinstance(value, (bool, np.bool_)):

        raise ConfidenceIntervalError(
            "Boolean point estimate"
        )

    if not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):

        raise ConfidenceIntervalError(
            "Point estimate must be numeric"
        )

    try:

        value = float(value)

    except (OverflowError, ValueError) as exc:

        raise ConfidenceIntervalError(
            "Invalid point estimate"
        ) from exc

    if math.isinf(value):

        raise ConfidenceIntervalError(
            "Infinite point estimate"
        )

    return value


def _validate_replicates(values):

    if not isinstance(values, np.ndarray):

        raise ConfidenceIntervalError(
            "Replicates must be a numpy array"
        )

    if values.ndim != 1:

        raise ConfidenceIntervalError(
            "Replicates must be one-dimensional"
        )

    if values.size == 0:

        raise ConfidenceIntervalError(
            "Replicates cannot be empty"
        )

    if values.dtype.kind not in "iuf":

        raise ConfidenceIntervalError(
            "Replicates must be real numeric values"
        )

    with np.errstate(over="ignore", invalid="ignore"):

        result = np.array(
            values,
            dtype=np.float64,
            copy=True,
        )

    if np.isinf(result).any():

        raise ConfidenceIntervalError(
            "Infinite bootstrap replicate"
        )

    return result


def minimum_valid_replicates(total_replicates):

    if isinstance(
        total_replicates, (bool, np.bool_)
    ):

        raise ConfidenceIntervalError(
            "Boolean replicate count"
        )

    if not isinstance(
        total_replicates, (int, np.integer)
    ):

        raise ConfidenceIntervalError(
            "Replicate count must be integer"
        )

    total_replicates = int(total_replicates)

    if total_replicates < 1:

        raise ConfidenceIntervalError(
            "Replicate count must be positive"
        )

    return math.ceil(
        Fraction(95, 100) * total_replicates
    )


@dataclass(frozen=True)
class ConfidenceIntervalResult:

    point_estimate: float

    lower: float

    upper: float

    total_replicates: int

    valid_replicates: int

    minimum_required_replicates: int

    undefined_reason: str | None

    @property
    def confidence_level(self):

        return CONFIDENCE_LEVEL

    @property
    def method(self):

        return "percentile"

    @property
    def undefined_replicates(self):

        return (
            self.total_replicates
            - self.valid_replicates
        )

    @property
    def valid_fraction(self):

        return (
            self.valid_replicates
            / self.total_replicates
        )

    @property
    def defined(self):

        return self.undefined_reason is None

    @property
    def width(self):

        if not self.defined:

            return math.nan

        return self.upper - self.lower

    @property
    def contains_point_estimate(self):

        if not self.defined:

            return None

        return (
            self.lower
            <= self.point_estimate
            <= self.upper
        )

    def to_dict(self):

        return {
            "method": self.method,
            "confidence_level":
                self.confidence_level,
            "point_estimate":
                _finite_or_none(
                    self.point_estimate
                ),
            "lower":
                _finite_or_none(self.lower),
            "upper":
                _finite_or_none(self.upper),
            "width":
                _finite_or_none(self.width),
            "total_replicates":
                self.total_replicates,
            "valid_replicates":
                self.valid_replicates,
            "undefined_replicates":
                self.undefined_replicates,
            "minimum_required_replicates":
                self.minimum_required_replicates,
            "valid_fraction":
                self.valid_fraction,
            "defined":
                self.defined,
            "undefined_reason":
                self.undefined_reason,
            "contains_point_estimate":
                self.contains_point_estimate,
        }


def compute_percentile_interval(
    point_estimate,
    bootstrap_values,
):

    point_estimate = _validate_point_estimate(
        point_estimate
    )

    values = _validate_replicates(
        bootstrap_values
    )

    total = int(values.size)

    valid = values[np.isfinite(values)]

    valid_count = int(valid.size)

    minimum = minimum_valid_replicates(
        total
    )

    lower = math.nan
    upper = math.nan
    reason = None

    if math.isnan(point_estimate):

        reason = "undefined_point_estimate"

    elif valid_count < minimum:

        reason = "insufficient_valid_replicates"

    else:

        with np.errstate(
            over="ignore",
            invalid="ignore",
        ):

            quantiles = np.quantile(
                valid,
                [
                    LOWER_QUANTILE,
                    UPPER_QUANTILE,
                ],
                method="linear",
            )

        lower = float(quantiles[0])
        upper = float(quantiles[1])

        if not (
            math.isfinite(lower)
            and math.isfinite(upper)
            and lower <= upper
            and math.isfinite(upper - lower)
        ):

            raise ConfidenceIntervalError(
                "Invalid numerical interval"
            )

    return ConfidenceIntervalResult(
        point_estimate=point_estimate,
        lower=lower,
        upper=upper,
        total_replicates=total,
        valid_replicates=valid_count,
        minimum_required_replicates=minimum,
        undefined_reason=reason,
    )
