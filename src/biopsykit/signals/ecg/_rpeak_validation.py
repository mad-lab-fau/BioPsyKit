"""Shared validation of the number of R-peaks consumed by ECG processing steps."""

import inspect
import math
from collections.abc import Callable
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd
from tpcp import Algorithm

from biopsykit.utils.dtypes import is_r_peak_result_dataframe
from biopsykit.utils.exceptions import EcgProcessingError, InsufficientRPeaksError, ValidationError

__all__ = [
    "_assert_min_rpeaks",
    "_call_backend",
    "_check_real_parameter",
    "_check_rpeak_values",
    "_validate_ecg_input",
    "_validate_rpeak_columns",
    "_validate_rpeaks_schema",
    "_validate_sampling_rate_hz",
    "_validate_step",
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


def _validate_rpeak_columns(
    rpeaks: object,
    columns: tuple[str, ...] = (),
    *,
    unique_index: bool = True,
    other_columns: tuple[str, ...] = (),
) -> None:
    """Check that ``rpeaks`` is a dataframe with the given real-valued numeric columns (and a unique index).

    Used by steps that only need some columns of the R-peak result dataframe (e.g., one outlier detector).
    ``other_columns`` (e.g., ``r_peak_time``) must exist exactly once, but can have any dtype.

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
    for col in other_columns:
        _assert_unique_column(rpeaks, col)
    for col in columns:
        _assert_unique_column(rpeaks, col)
        dtype = rpeaks[col].dtype
        if (
            not pd.api.types.is_numeric_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_complex_dtype(dtype)
        ):
            raise ValidationError(f"Column '{col}' is not real-valued numeric!")
    if unique_index and not rpeaks.index.is_unique:
        raise ValidationError("R-peak heartbeat IDs must be unique (the index contains duplicates).")


def _assert_unique_column(data: pd.DataFrame, column: str, what: str = "R-peak data") -> None:
    if column not in data.columns:
        raise ValidationError(f"The {what} are missing the required column '{column}'.")
    if list(data.columns).count(column) > 1:
        raise ValidationError(f"Column '{column}' is duplicated!")


def _validate_ecg_input(ecg: object, *, single_column: bool = False) -> None:
    """Check that ``ecg`` is an ECG dataframe: the column ``ecg`` is real-valued numeric and has no infinite values.

    Missing values (NaN) are allowed. ``single_column`` additionally requires ``ecg`` to be the only column (raw ECG);
    processed ECG with additional annotation columns is valid otherwise.

    Raises
    ------
    ValidationError
        If ``ecg`` is not a dataframe, has MultiIndex columns, no or a duplicated column ``ecg`` (or other columns if
        ``single_column``), or the column is not real-valued numeric (e.g., strings, booleans, complex).
        ``ValidationError`` is a ``ValueError``.
    ValueError
        If the column ``ecg`` contains infinite values.

    """
    if not isinstance(ecg, pd.DataFrame):
        raise ValidationError(f"The ECG data must be a dataframe, got {type(ecg).__name__}.")
    if isinstance(ecg.columns, pd.MultiIndex):
        raise ValidationError("The ECG data must have simple (not MultiIndex) columns.")
    _assert_unique_column(ecg, "ecg", "ECG data")
    if single_column and len(ecg.columns) != 1:
        raise ValidationError("Dataframe must have only one column: the raw ECG has exactly the column 'ecg'.")
    values = ecg["ecg"]
    dtype = values.dtype
    if len(values) > 0 and (
        not pd.api.types.is_numeric_dtype(dtype)
        or pd.api.types.is_bool_dtype(dtype)
        or pd.api.types.is_complex_dtype(dtype)
    ):
        raise ValidationError("The column 'ecg' must be real-valued numeric.")
    if np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError("The ECG signal must not contain infinite values.")


#: Keyword arguments the ECG pipeline (and the HRV helpers) pass to the action method of each kind of step.
STEP_KEYWORDS: dict[str, tuple[str, ...]] = {
    "clean": ("ecg", "sampling_rate_hz"),
    "extract_rpeaks": ("ecg", "sampling_rate_hz"),
    "detect_outlier": ("ecg", "rpeaks", "sampling_rate_hz"),
    "correct_outlier": ("ecg", "rpeaks", "outlier_detection_results"),
    "correct_outlier_hrv": ("rpeaks", "sampling_rate_hz"),
    "extract_hrv": ("rpeaks", "sampling_rate_hz"),
}

_ACTION_NAMES = {"extract_rpeaks": "extract", "extract_hrv": "extract", "correct_outlier_hrv": "correct_outlier"}


def _accepts_exactly(method: object, keywords: tuple[str, ...]) -> bool:
    """Whether ``method`` can be called with exactly the keyword arguments ``keywords`` and nothing else required."""
    try:
        params = inspect.signature(method).parameters  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    has_var_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    named = {
        name
        for name, p in params.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    required = {
        name
        for name, p in params.items()
        if p.default is inspect.Parameter.empty
        and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return required <= set(keywords) and (has_var_kwargs or set(keywords) <= named)


def _validate_step(
    name: str,
    value: object,
    expected: type,
    kind: str,
    *,
    optional: bool = False,
    reject: tuple[type, ...] = (),
    hint: str = "",
) -> None:
    """Raise ``ValueError`` naming ``name`` unless ``value`` is a compatible algorithm for the step.

    A compatible algorithm is a tpcp algorithm (an instance of ``expected`` or a custom algorithm) whose action method
    can be called with exactly the keyword arguments ``STEP_KEYWORDS[kind]`` and has no other required parameter. Known
    algorithms of other steps (``reject``) are refused explicitly. The check runs before any cloning, parameter
    traversal or processing, so that a missing, wrongly typed or incompatible step is reported as an invalid
    parameter instead of an ``AttributeError`` or ``TypeError`` during the run.
    """
    if value is None and optional:
        return
    action = _ACTION_NAMES.get(kind, kind)
    keywords = STEP_KEYWORDS[kind]
    method = getattr(value, action, None) if isinstance(value, Algorithm) else None
    if not isinstance(value, reject) and callable(method) and _accepts_exactly(method, keywords):
        return
    raise ValueError(
        f"'{name}' must be a {expected.__name__} (or a tpcp algorithm with the method "
        f"'{action}({', '.join(keywords)})')"
        f"{' or None' if optional else ''}, got {value!r}.{hint}"
    )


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
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_, np.datetime64, np.timedelta64)):
        raise ValueError(message)  # noqa: TRY004
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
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
