"""Module providing helper functions to convert old BioPsyKit data and export files to the current formats."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from biopsykit.io.ecg import _read_hr_phase_dict, write_hr_phase_dict
from biopsykit.utils._types_internal import path_t
from biopsykit.utils.dtypes import (
    HEART_RATE_DATAFRAME_COLUMNS,
    LEGACY_HEART_RATE_COLUMN,
    HeartRateDataFrame,
    HeartRatePhaseDict,
    HeartRateSubjectDataDict,
    RPeakResultDataFrame,
)
from biopsykit.utils.time import tz

__all__ = ["legacy_convert_hr_data", "legacy_convert_hr_phase_dict", "legacy_convert_rpeak_data"]

_LEGACY_HR_COLUMNS = ("ECG_Rate", LEGACY_HEART_RATE_COLUMN)
_LEGACY_RPEAK_COLUMNS = {
    "R_Peak_Idx": "r_peak_sample",
    "RR_Interval": "rr_interval_ms",
    "R_Peak_Quality": "r_peak_quality",
    "R_Peak_Outlier": "r_peak_outlier",
    "Heart_Rate": "heart_rate_bpm",
}


def legacy_convert_hr_phase_dict(file_path: path_t, export: bool | None = True) -> HeartRatePhaseDict | None:
    """Legacy conversion for :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict` files.

    Legacy conversion includes changing the column name from "ECG_Rate" or "Heart_Rate" into "heart_rate_bpm".
    The values are not changed. No warning is emitted.

    .. versionchanged:: 0.15.0
        The target column name is ``heart_rate_bpm`` (was ``Heart_Rate``).

    Parameters
    ----------
    file_path : :class:`~pathlib.Path` or str
        path to file
    export : bool, optional
        ``True`` to directly export the converted
        :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict` under the same file name,
        ``False`` to return the converted :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict`


    Returns
    -------
    :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict`
        The converted :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict`, if ``export`` is ``False``

    See Also
    --------
    legacy_convert_hr_data : Convert heart rate data that is already loaded

    """
    hr_phase_dict, _ = _read_hr_phase_dict(file_path, assert_format=False)
    for key, df in hr_phase_dict.items():
        if len(df.columns) != 1:
            raise ValueError(
                f"Expected exactly one heart rate column in phase '{key}' of {file_path}, got {list(df.columns)}."
            )
        hr_phase_dict[key] = df.set_axis(HEART_RATE_DATAFRAME_COLUMNS, axis="columns")
    if export:
        write_hr_phase_dict(hr_phase_dict, file_path)
        return None
    return hr_phase_dict


def legacy_convert_hr_data(
    data: pd.DataFrame | HeartRatePhaseDict | HeartRateSubjectDataDict,
) -> HeartRateDataFrame | HeartRatePhaseDict | HeartRateSubjectDataDict:
    """Convert legacy heart rate data (column ``Heart_Rate`` or ``ECG_Rate``) to column ``heart_rate_bpm``.

    ``data`` can be a single dataframe, a :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict`, a
    :obj:`~biopsykit.utils.dtypes.HeartRateSubjectDataDict`, or a nested dictionary of arbitrary depth with
    dataframes at the innermost level (e.g., the legacy ``EcgProcessor.heart_rate`` dictionary). Values and index
    are not changed and the input is not modified. Dataframes that already use ``heart_rate_bpm`` are returned as
    they are. No warning is emitted.

    .. versionadded:: 0.15.0

    Parameters
    ----------
    data : :class:`~pandas.DataFrame` or dict
        legacy heart rate data

    Returns
    -------
    :class:`~pandas.DataFrame` or dict
        converted heart rate data with the same structure as ``data``

    Raises
    ------
    ValueError
        if a dataframe has neither a legacy heart rate column nor ``heart_rate_bpm``

    Examples
    --------
    >>> from biopsykit.utils.legacy_helper import legacy_convert_hr_data
    >>> hr_phase_dict = legacy_convert_hr_data(legacy_hr_phase_dict)

    """
    if isinstance(data, Mapping):
        return {key: legacy_convert_hr_data(value) for key, value in data.items()}
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"Expected a dataframe or a (nested) dict of dataframes, got {type(data).__name__}.")
    legacy = [col for col in _LEGACY_HR_COLUMNS if col in data.columns]
    if HEART_RATE_DATAFRAME_COLUMNS[0] in data.columns:
        if legacy:
            raise ValueError(
                f"Ambiguous heart rate columns: found {legacy} and '{HEART_RATE_DATAFRAME_COLUMNS[0]}'. "
                "Remove one of them."
            )
        return data
    if len(legacy) > 1:
        raise ValueError(f"Ambiguous heart rate columns: found {legacy}. Keep only one of them.")
    if len(legacy) == 0:
        raise ValueError(
            f"No heart rate column found. Expected one of {[*_LEGACY_HR_COLUMNS, *HEART_RATE_DATAFRAME_COLUMNS]}, "
            f"got {list(data.columns)}."
        )
    return data.rename(columns={legacy[0]: HEART_RATE_DATAFRAME_COLUMNS[0]})


def legacy_convert_rpeak_data(
    data: pd.DataFrame | Mapping[Any, Any],
) -> RPeakResultDataFrame | dict[Any, Any]:
    """Convert legacy R-peak data to the :obj:`~biopsykit.utils.dtypes.RPeakResultDataFrame` format.

    Legacy R-peak data are the ``rpeaks`` outputs of the deprecated
    :class:`~biopsykit.signals.ecg.EcgProcessor` (and Excel files exported from them) with the time as index and the
    columns ``R_Peak_Quality``, ``R_Peak_Idx``, ``RR_Interval``, ``R_Peak_Outlier`` and (optionally) ``Heart_Rate``.

    The conversion is:

    * datetime index ``time`` -> column ``r_peak_time`` (timezone-aware, see below)
    * ``R_Peak_Idx`` -> ``r_peak_sample`` (``int64``, rounded, see below)
    * ``RR_Interval`` (seconds) -> ``rr_interval_ms`` (milliseconds, multiplied by 1000)
    * ``R_Peak_Quality`` -> ``r_peak_quality``
    * ``R_Peak_Outlier`` -> ``r_peak_outlier``
    * ``Heart_Rate`` -> ``heart_rate_bpm``

    All other columns, and columns that were already migrated (e.g., ``heart_rate_bpm`` in a partially migrated
    dataframe), are preserved unchanged and are placed after ``r_peak_sample`` and ``rr_interval_ms``.

    **Time.** Only a :class:`~pandas.DatetimeIndex` is converted into the column ``r_peak_time`` and replaced by the
    running index ``heartbeat_id``. Timezone-naive times (as in Excel exports) are localized to the BioPsyKit
    default timezone (see :obj:`biopsykit.utils.time.tz`), like :func:`~biopsykit.io.ecg.load_hr_phase_dict`. Other
    indices (e.g., numeric times in seconds) are **not** interpreted as time stamps: no ``r_peak_time`` is created and
    the index is kept unchanged. Such data cannot be split into subphases by time, because no time origin and unit
    are known; convert the times yourself if needed.

    **Sample positions.** ``R_Peak_Idx`` of the legacy outlier correction can contain fractional sample positions
    (imputed R-peaks). They are rounded to the nearest sample with ties to even (e.g., 1.5 and 2.5 become 2). A
    rounding that makes originally increasing positions collide (e.g., ``[1.5, 2.5, 3.5]`` becomes ``[2, 2, 4]``)
    raises a ``ValueError``. Missing sample positions are invalid and raise a ``ValueError`` (whereas missing
    ``RR_Interval`` values are allowed and stay missing in ``rr_interval_ms``).

    .. note::
        Rounding can change HRV parameters that are computed *without* R-peak correction slightly (observed on the
        example data: at most 0.005 ms for SDNN, 0.09 ms for RMSSD, 0.00015 for HF; MeanNN and MeanHR are
        unchanged). With the default Lipponen correction, which rebuilds the positions from ``rr_interval_ms``,
        the results are identical.

        The preserved time stamps and the (imputed) sample positions of the legacy data can disagree (up to about
        2 s in the example data); this is a property of the legacy data and is not corrected by the conversion.

    The input is not modified and no warning is emitted.

    .. versionadded:: 0.15.0

    Parameters
    ----------
    data : :class:`~pandas.DataFrame` or dict
        legacy R-peak dataframe or a (nested) dictionary with such dataframes at the innermost level
        (e.g., one dataframe per phase and subject, as accepted by
        :meth:`~biopsykit.protocols.BaseProtocol.add_hr_data`)

    Returns
    -------
    :obj:`~biopsykit.utils.dtypes.RPeakResultDataFrame` or dict
        converted R-peak data with the same structure as ``data``

    Raises
    ------
    ValueError
        if the column ``R_Peak_Idx`` is missing, ``RR_Interval`` (or ``rr_interval_ms``) is missing, ``R_Peak_Idx``
        contains missing or infinite values or collides after rounding, ``RR_Interval`` contains infinite values,
        or a legacy column and its migrated counterpart are both present (e.g., ``Heart_Rate`` and
        ``heart_rate_bpm``) or ``r_peak_time`` is already present for a datetime index

    """
    if isinstance(data, Mapping):
        return {key: legacy_convert_rpeak_data(value) for key, value in data.items()}
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"Expected a dataframe or a (nested) dict of dataframes, got {type(data).__name__}.")
    _assert_convertible_rpeak_columns(data)
    columns = {"r_peak_sample": _legacy_rpeak_samples(data), "rr_interval_ms": _legacy_rr_intervals_ms(data)}
    for col in data.columns:
        if col not in ("R_Peak_Idx", "RR_Interval", "rr_interval_ms"):
            columns[_LEGACY_RPEAK_COLUMNS.get(col, col)] = data[col].to_numpy()

    if isinstance(data.index, pd.DatetimeIndex):
        if "r_peak_time" in columns:
            raise ValueError("Ambiguous R-peak time: found a datetime index and the column 'r_peak_time'.")
        times = data.index if data.index.tz is not None else data.index.tz_localize(tz)
        return pd.DataFrame({"r_peak_time": times, **columns}, index=pd.RangeIndex(len(data), name="heartbeat_id"))
    return pd.DataFrame(columns, index=data.index.copy())


def _assert_convertible_rpeak_columns(data: pd.DataFrame) -> None:
    if "R_Peak_Idx" not in data.columns:
        raise ValueError("Not a legacy R-peak dataframe: missing the column 'R_Peak_Idx'.")
    if "RR_Interval" not in data.columns and "rr_interval_ms" not in data.columns:
        raise ValueError("Not a legacy R-peak dataframe: missing the column 'RR_Interval'.")
    for old, new in _LEGACY_RPEAK_COLUMNS.items():
        if old in data.columns and new in data.columns:
            raise ValueError(f"Ambiguous R-peak columns: found both the legacy column '{old}' and '{new}'.")


def _legacy_rpeak_samples(data: pd.DataFrame) -> np.ndarray:
    samples = pd.to_numeric(data["R_Peak_Idx"]).to_numpy(dtype=float)
    if not np.isfinite(samples).all():
        raise ValueError("'R_Peak_Idx' must not contain missing or infinite values.")
    rounded = np.rint(samples)
    if ((np.diff(samples) > 0) & (np.diff(rounded) <= 0)).any():
        raise ValueError("Rounding 'R_Peak_Idx' to integer samples makes R-peak positions collide.")
    return rounded.astype("int64")


def _legacy_rr_intervals_ms(data: pd.DataFrame) -> np.ndarray:
    if "RR_Interval" not in data.columns:
        return data["rr_interval_ms"].to_numpy()
    rr = pd.to_numeric(data["RR_Interval"]).to_numpy(dtype=float)
    if np.isinf(rr).any():
        raise ValueError("'RR_Interval' must not contain infinite values.")
    return rr * 1000
