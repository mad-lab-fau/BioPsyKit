"""Strict input conversion for the respiration algorithms.

Only real numbers are accepted. Booleans, strings, complex numbers, and temporal values are rejected instead of being
converted to plausible observations.
"""

import numbers

import numpy as np
import pandas as pd


def _is_real_number(value: object) -> bool:
    # booleans are integers in Python and ``np.timedelta64`` is a NumPy signed integer
    return isinstance(value, numbers.Real) and not isinstance(value, bool | np.bool_ | np.timedelta64)


def _as_real_scalar(value: object, name: str) -> float:
    """Return a finite real scalar as float, else raise ``ValueError``."""
    if _is_real_number(value):
        try:
            result = float(value)
        except OverflowError:
            result = np.inf
        if np.isfinite(result):
            return result
    raise ValueError(f"'{name}' must be a finite real number, got {value!r}.")


def _as_real_array(values: object, name: str) -> np.ndarray:
    """Convert array-like real data to a signed integer or float array with missing values as NaN.

    Signed integer dtypes (NumPy and pandas, including nullable ones without missing values) are retained. Unsigned
    integers are converted to float. Masked values, ``None``, and ``pd.NA`` are missing values.

    Raises
    ------
    ValueError
        If the data contains anything else than real numbers and missing values

    """
    array, mask = _to_numpy(values)
    error = f"{name} must only contain real numbers and missing values."
    if array.dtype.kind == "O":
        return _convert_objects(array, mask, error)
    if array.dtype.kind not in "iuf":
        raise ValueError(error)

    # unsigned integers would wrap around when negated
    if array.dtype.kind == "u":
        array = array.astype(float)
    if mask is not None and mask.any():
        array = array.astype(float)
        array[mask] = np.nan
    return array


def _to_numpy(values: object) -> tuple[np.ndarray, np.ndarray | None]:
    """Return the data as NumPy array without converting element types, and the mask of masked arrays."""
    if isinstance(values, np.ma.MaskedArray):
        return values.data, np.ma.getmaskarray(values)
    if isinstance(values, np.ndarray):
        return values, None
    if not isinstance(values, pd.Series):
        # keep the element types, e.g., to not turn booleans in a list into integers
        return np.asarray(values, dtype=object), None
    # nullable and Arrow dtypes provide the corresponding NumPy dtype
    numpy_dtype = getattr(values.dtype, "numpy_dtype", None)
    if numpy_dtype is None or numpy_dtype.kind not in "iuf":
        return values.to_numpy(), None
    if values.isna().any():
        return values.to_numpy(dtype=float, na_value=np.nan), None
    return values.to_numpy(dtype=numpy_dtype), None


def _convert_objects(array: np.ndarray, mask: np.ndarray | None, error: str) -> np.ndarray:
    """Convert an object array of real numbers and missing values to float."""
    converted = np.full(array.shape, np.nan)
    for index, value in np.ndenumerate(array):
        if value is None or value is pd.NA or (mask is not None and mask[index]):
            continue
        if not _is_real_number(value):
            raise ValueError(error)
        converted[index] = value
    return converted
