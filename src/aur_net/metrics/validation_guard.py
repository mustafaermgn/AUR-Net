import hashlib

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aur_net.metrics.masked import (
    CLASSES,
    MaskedMetricsError,
    prepare_masked_multilabel
)


class ValidationGuardError(ValueError):
    pass


def _file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def _array_hash(array):

    contiguous = np.ascontiguousarray(array)

    digest = hashlib.sha256()

    digest.update(
        contiguous.dtype.str.encode("ascii")
    )

    digest.update(
        repr(contiguous.shape).encode("ascii")
    )

    digest.update(
        contiguous.tobytes(order="C")
    )

    return digest.hexdigest()


def _immutable_array(array, dtype):

    contiguous = np.ascontiguousarray(
        array,
        dtype=dtype
    )

    result = np.frombuffer(
        contiguous.tobytes(order="C"),
        dtype=contiguous.dtype
    ).reshape(contiguous.shape)

    return result


@dataclass(frozen=True, eq=False)
class VerifiedValidationData:

    split: str
    classes: tuple
    indices: np.ndarray
    targets: np.ndarray
    probabilities: np.ndarray
    evaluation_mask: np.ndarray

    indices_sha256: str
    targets_sha256: str
    probabilities_sha256: str
    evaluation_mask_sha256: str

    reference_indices_sha256: str
    reference_targets_sha256: str
    reference_mask_sha256: str

    @property
    def sample_count(self):
        return int(self.indices.size)

    @property
    def valid_label_positions(self):
        return int(
            self.evaluation_mask.sum()
        )

    def to_dict(self):

        return {
            "split": self.split,
            "classes": list(self.classes),
            "sample_count": self.sample_count,
            "valid_label_positions":
                self.valid_label_positions,

            "indices_sha256":
                self.indices_sha256,

            "targets_sha256":
                self.targets_sha256,

            "probabilities_sha256":
                self.probabilities_sha256,

            "evaluation_mask_sha256":
                self.evaluation_mask_sha256,

            "reference_indices_sha256":
                self.reference_indices_sha256,

            "reference_targets_sha256":
                self.reference_targets_sha256,

            "reference_mask_sha256":
                self.reference_mask_sha256
        }


class ValidationSplitGuard:

    def __init__(
        self,
        labels_root,
        *,
        expected_hashes,
        expected_count=1766
    ):

        root = Path(labels_root)

        paths = {
            "indices":
                root / "validate_indices.npy",

            "targets":
                root / "evaluation_targets.npy",

            "mask":
                root / "evaluation_mask.npy"
        }

        if set(expected_hashes) != set(paths):

            raise ValidationGuardError(
                "Expected reference hashes are required."
            )

        actual_hashes = {}

        for name, path in paths.items():

            if not path.is_file():

                raise ValidationGuardError(
                    f"Missing reference file: {name}"
                )

            actual_hashes[name] = _file_hash(path)

            if actual_hashes[name] != expected_hashes[name]:

                raise ValidationGuardError(
                    f"Reference hash mismatch: {name}"
                )

        indices = np.load(
            paths["indices"],
            allow_pickle=False
        )

        targets = np.load(
            paths["targets"],
            mmap_mode="r",
            allow_pickle=False
        )

        mask = np.load(
            paths["mask"],
            mmap_mode="r",
            allow_pickle=False
        )

        if (
            indices.ndim != 1
            or indices.dtype.kind not in "iu"
            or indices.size != expected_count
        ):

            raise ValidationGuardError(
                "Invalid reference validation indices."
            )

        if np.unique(indices).size != indices.size:

            raise ValidationGuardError(
                "Duplicate reference indices."
            )

        if (
            targets.ndim != 2
            or targets.shape[1] != len(CLASSES)
            or targets.dtype.kind not in "biuf"
            or mask.shape != targets.shape
            or mask.dtype != np.bool_
        ):

            raise ValidationGuardError(
                "Invalid reference label arrays."
            )

        if np.any(indices < 0) or np.any(
            indices >= targets.shape[0]
        ):

            raise ValidationGuardError(
                "Reference indices out of range."
            )

        indices = indices.astype(
            np.int64,
            copy=False
        )

        selected_targets = np.array(
            targets[indices],
            copy=True
        )

        selected_mask = np.array(
            mask[indices],
            copy=True
        )

        if not np.all(
            np.isin(
                selected_targets[selected_mask],
                [0, 1]
            )
        ):

            raise ValidationGuardError(
                "Invalid active reference targets."
            )

        selected_targets = np.where(
            selected_mask,
            selected_targets,
            0
        )

        self._indices = _immutable_array(
            indices,
            np.int64
        )

        self._targets = _immutable_array(
            selected_targets,
            np.uint8
        )

        self._mask = _immutable_array(
            selected_mask,
            np.bool_
        )

        self._reference_hashes = dict(
            actual_hashes
        )

        self._positions = {
            int(index): position
            for position, index
            in enumerate(self._indices)
        }

    @property
    def expected_count(self):
        return int(self._indices.size)

    def verify(
        self,
        *,
        split,
        indices,
        targets,
        probabilities,
        evaluation_mask
    ):

        if not isinstance(split, str) or split != "validate":

            raise ValidationGuardError(
                "Threshold fitting requires the validate split."
            )

        if not isinstance(indices, np.ndarray):

            raise ValidationGuardError(
                "Indices must be a NumPy array."
            )

        if (
            indices.ndim != 1
            or indices.dtype.kind not in "iu"
        ):

            raise ValidationGuardError(
                "Indices must be a one-dimensional integer array."
            )

        if indices.size != self.expected_count:

            raise ValidationGuardError(
                "Complete validation coverage is required."
            )

        if np.unique(indices).size != indices.size:

            raise ValidationGuardError(
                "Duplicate validation indices."
            )

        if not np.array_equal(
            np.sort(indices),
            np.sort(self._indices)
        ):

            raise ValidationGuardError(
                "Indices do not match the validation split."
            )

        try:

            prepared = prepare_masked_multilabel(
                targets,
                probabilities,
                evaluation_mask
            )

        except MaskedMetricsError as error:

            raise ValidationGuardError(
                str(error)
            ) from error

        if prepared.sample_count != indices.size:

            raise ValidationGuardError(
                "Prediction and index counts differ."
            )

        positions = np.array(
            [
                self._positions[int(index)]
                for index in indices
            ],
            dtype=np.int64
        )

        expected_targets = self._targets[positions]
        expected_mask = self._mask[positions]

        if not np.array_equal(
            prepared.evaluation_mask,
            expected_mask
        ):

            raise ValidationGuardError(
                "Evaluation mask does not match reference labels."
            )

        if not np.array_equal(
            prepared.targets[expected_mask],
            expected_targets[expected_mask]
        ):

            raise ValidationGuardError(
                "Active targets do not match reference labels."
            )

        order = np.argsort(positions)

        verified_indices = _immutable_array(
            indices[order],
            np.int64
        )

        verified_targets = _immutable_array(
            prepared.targets[order],
            np.uint8
        )

        verified_probabilities = _immutable_array(
            prepared.probabilities[order],
            np.float64
        )

        verified_mask = _immutable_array(
            prepared.evaluation_mask[order],
            np.bool_
        )

        return VerifiedValidationData(
            split="validate",
            classes=tuple(CLASSES),

            indices=verified_indices,
            targets=verified_targets,
            probabilities=verified_probabilities,
            evaluation_mask=verified_mask,

            indices_sha256=
                _array_hash(verified_indices),

            targets_sha256=
                _array_hash(verified_targets),

            probabilities_sha256=
                _array_hash(verified_probabilities),

            evaluation_mask_sha256=
                _array_hash(verified_mask),

            reference_indices_sha256=
                self._reference_hashes["indices"],

            reference_targets_sha256=
                self._reference_hashes["targets"],

            reference_mask_sha256=
                self._reference_hashes["mask"]
        )
