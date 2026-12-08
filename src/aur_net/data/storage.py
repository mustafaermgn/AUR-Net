"""Read-only, lazy memory-mapped array storage."""

import os

from copy import deepcopy
from numbers import Integral

import numpy as np

from aur_net.utils.config import resolve_data_path


class StorageError(RuntimeError):
    """Raised when an array cannot be accessed safely."""


class ArrayStorage:
    """Lazy read-only access to validated NumPy arrays."""

    def __init__(self, config, specifications):

        self._config = deepcopy(config)

        self._specifications = deepcopy(
            specifications
        )

        self._arrays = {}
        self._pid = os.getpid()

    @property
    def opened_arrays(self):

        return tuple(sorted(self._arrays))

    @property
    def available_arrays(self):

        return tuple(
            sorted(self._specifications)
        )

    def _ensure_process(self):

        current_pid = os.getpid()

        if current_pid != self._pid:

            self._arrays = {}
            self._pid = current_pid

    def _open(self, name):

        self._ensure_process()

        if name not in self._specifications:

            raise StorageError(
                f"Unknown array: {name}"
            )

        if name not in self._arrays:

            spec = self._specifications[name]

            path = resolve_data_path(
                self._config, name
            )

            try:

                array = np.load(
                    path,
                    mmap_mode="r",
                    allow_pickle=False
                )

            except (OSError, ValueError, EOFError) as exc:

                raise StorageError(
                    f"Cannot open array: {name}"
                ) from exc

            if not isinstance(array, np.memmap):

                raise StorageError(
                    f"Expected memmap: {name}"
                )

            if array.flags.writeable:

                raise StorageError(
                    f"Array is writable: {name}"
                )

            if array.shape != tuple(spec["shape"]):

                raise StorageError(
                    f"Invalid shape: {name}"
                )

            if array.dtype != np.dtype(spec["dtype"]):

                raise StorageError(
                    f"Invalid dtype: {name}"
                )

            self._arrays[name] = array

        return self._arrays[name]

    def describe(self, name):

        array = self._open(name)

        return {
            "shape": tuple(array.shape),
            "dtype": str(array.dtype),
            "memory_mapped": isinstance(
                array, np.memmap
            ),
            "read_only": not array.flags.writeable
        }

    def read(self, name, index):

        if (
            isinstance(index, (bool, np.bool_))
            or not isinstance(index, Integral)
        ):

            raise TypeError(
                "Index must be an integer"
            )

        array = self._open(name)

        index = int(index)

        if index < 0 or index >= len(array):

            raise IndexError(
                f"Index out of range: {index}"
            )

        return np.array(
            array[index],
            copy=True
        )

    def read_small_array(
        self,
        name,
        max_bytes=1024 * 1024
    ):

        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, Integral)
            or max_bytes <= 0
        ):

            raise ValueError(
                "max_bytes must be a positive integer"
            )

        array = self._open(name)

        if array.nbytes > max_bytes:

            raise StorageError(
                f"Array exceeds copy limit: {name}"
            )

        return np.array(
            array,
            copy=True
        )

    def split_indices(self, split):

        if split not in (
            "train", "validate", "test"
        ):

            raise ValueError(
                f"Invalid split: {split}"
            )

        return self.read_small_array(
            f"{split}_indices"
        )

    def close(self):

        self._arrays.clear()

    def __enter__(self):

        return self

    def __exit__(
        self, exc_type, exc_value, traceback
    ):

        self.close()

        return False

    def __getstate__(self):

        state = self.__dict__.copy()

        state["_arrays"] = {}
        state["_pid"] = None

        return state
