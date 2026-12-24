"""Shared validation of the number of R-peaks consumed by ECG processing steps."""

import math
from numbers import Real

import numpy as np
import pandas as pd

from biopsykit.utils.exceptions import EcgProcessingError, InsufficientRPeaksError

__all__ = ["_assert_min_rpeaks", "_validate_sampling_rate_hz"]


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
