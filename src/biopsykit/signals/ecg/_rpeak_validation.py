"""Shared validation of the number of R-peaks consumed by ECG processing steps."""

import pandas as pd

from biopsykit.utils.exceptions import InsufficientRPeaksError

__all__ = ["_assert_min_rpeaks"]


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
