"""Shared validation of the number of R-peaks consumed by ECG processing steps."""

import math
from collections.abc import Callable
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd

from biopsykit.utils.dtypes import is_r_peak_result_dataframe
from biopsykit.utils.exceptions import EcgProcessingError, InsufficientRPeaksError, ValidationError

__all__ = [
    "_assert_min_rpeaks",
    "_call_backend",
    "_check_real_parameter",
    "_check_rpeak_values",
    "_validate_rpeak_columns",
    "_validate_rpeaks_schema",
    "_validate_sampling_rate_hz",
]


def _validate_sampling_rate_hz(value: object, name: str = "sampling_rate_hz") -> float:
    """Return ``value`` as float after checking that it is a finite positive real number in Hz.

    Booleans, dates, durations, and values that cannot be represented as a finite float are invalid.

    Raises
    ------
    EcgProcessingError
        If ``value`` is not a valid sampling rate. ``EcgProcessingError`` is a ``ValueError``.

    """
    message = f"Invalid ECG sampling rate in '{name}': expected a finite positive real number in Hz."
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_, np.datetime64, np.timedelta64)):
        raise EcgProcessingError(message)
    try:
        rate = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise EcgProcessingError(message) from exc
    if not math.isfinite(rate) or rate <= 0:
        raise EcgProcessingError(message)
    return rate


def _assert_min_rpeaks(rpeaks: pd.DataFrame, min_count: int, component: str, qualifier: str = "") -> None:
    """Raise :class:`~biopsykit.utils.exceptions.InsufficientRPeaksError` if ``rpeaks`` has too few rows.

    Parameters
    ----------
    rpeaks : :class:`~pandas.DataFrame`
        The R-peak data. Each row is one R-peak.
    min_count : int
        The minimum number of R-peaks the component needs.
    component : str
        Name of the component (usually its class name) used in the error message.
    qualifier : str, optional
        Text appended to the count in the message, e.g., ``" (after outlier removal)"``. Default: ""

    """
    n_rpeaks = len(rpeaks)
    if n_rpeaks < min_count:
        raise InsufficientRPeaksError(f"{component} requires at least {min_count} R-peaks, got {n_rpeaks}{qualifier}.")


def _validate_rpeaks_schema(rpeaks: object, *, require_rr_interval: bool = True) -> None:
    """Check that ``rpeaks`` is an R-peak result dataframe (structure only; values are checked by the consumers).

    Parameters
    ----------
    rpeaks : object
        The object to check.
    require_rr_interval : bool, optional
        Whether the column ``rr_interval_ms`` is required (``r_peak_sample`` is always required). Default: True

    Raises
    ------
    ValidationError
        If ``rpeaks`` is not a dataframe or a required column is missing or not real-valued numeric.
        ``ValidationError`` is a ``ValueError``.

    """
    if isinstance(rpeaks, pd.DataFrame) and isinstance(rpeaks.columns, pd.MultiIndex):
        raise ValidationError("The R-peak data must have simple (not MultiIndex) columns.")
    is_r_peak_result_dataframe(rpeaks, require_rr_interval=require_rr_interval)


def _validate_rpeak_columns(rpeaks: object, columns: tuple[str, ...] = (), *, unique_index: bool = True) -> None:
    """Check that ``rpeaks`` is a dataframe with the given real-valued numeric columns (and a unique index).

    Used by steps that only need some columns of the R-peak result dataframe (e.g., one outlier detector).

    Raises
    ------
    ValidationError
        If ``rpeaks`` is not a dataframe, a column is missing, duplicated, or not real-valued numeric, or the index
        is not unique (if ``unique_index``). ``ValidationError`` is a ``ValueError``.

    """
    if not isinstance(rpeaks, pd.DataFrame):
        raise ValidationError(f"The R-peak data must be a dataframe, got {type(rpeaks).__name__}.")
    if isinstance(rpeaks.columns, pd.MultiIndex):
        raise ValidationError("The R-peak data must have simple (not MultiIndex) columns.")
    for col in columns:
        if col not in rpeaks.columns:
            raise ValidationError(f"The R-peak data are missing the required column '{col}'.")
        if list(rpeaks.columns).count(col) > 1:
            raise ValidationError(f"Column '{col}' is duplicated!")
        dtype = rpeaks[col].dtype
        if (
            not pd.api.types.is_numeric_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_complex_dtype(dtype)
        ):
            raise ValidationError(f"Column '{col}' is not real-valued numeric!")
    if unique_index and not rpeaks.index.is_unique:
        raise ValidationError("R-peak heartbeat IDs must be unique (the index contains duplicates).")


def _check_rpeak_values(rpeaks: pd.DataFrame, require_rr_interval: bool) -> bool:
    """Check the values of schema-valid R-peaks and return whether they contain missing values.

    Raises
    ------
    ValueError
        If values are infinite, ``rr_interval_ms`` is not positive, or ``r_peak_sample`` is not strictly increasing
        (the latter is only checked for complete data).

    """
    columns = ["r_peak_sample", "rr_interval_ms"] if require_rr_interval else ["r_peak_sample"]
    values = rpeaks[columns].to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        raise ValueError("R-peak data must not contain infinite values.")
    if require_rr_interval:
        rr_valid = values[~np.isnan(values[:, 1]), 1]
        if (rr_valid <= 0).any():
            raise ValueError("'rr_interval_ms' must be positive.")
    has_missing = bool(np.isnan(values).any())
    if not has_missing and (np.diff(values[:, 0]) <= 0).any():
        raise ValueError("'r_peak_sample' must be strictly increasing.")
    return has_missing


def _check_real_parameter(
    name: str,
    value: object,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    allow_equal_minimum: bool = True,
) -> float:
    """Return ``value`` as float after checking that it is a finite real number (not a bool) within the bounds.

    Raises
    ------
    ValueError
        If ``value`` is not a finite real number or lies outside of ``[minimum, maximum]`` (the minimum is excluded if
        ``allow_equal_minimum`` is False). Wrong types are invalid parameter values as well.

    """
    bounds = ""
    if minimum is not None or maximum is not None:
        bounds = (
            f" between {minimum if minimum is not None else '-inf'} and {maximum if maximum is not None else 'inf'}"
        )
    message = f"'{name}' must be a finite real number{bounds}. Got {value!r}."
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
        raise ValueError(message)  # noqa: TRY004
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(message)
    if minimum is not None and (number < minimum or (number == minimum and not allow_equal_minimum)):
        raise ValueError(message)
    if maximum is not None and number > maximum:
        raise ValueError(message)
    return number


def _call_backend(description: str, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call a backend (e.g., NeuroKit) function; any failure on already validated input is an ``EcgProcessingError``.

    Raises
    ------
    EcgProcessingError
        If ``func`` raises. The original error is chained as ``__cause__``.

    """
    try:
        return func(*args, **kwargs)
    except Exception as e:
        raise EcgProcessingError(f"{description} failed: {e}") from e
