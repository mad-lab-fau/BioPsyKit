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
    if HEART_RATE_DATAFRAME_COLUMNS[0] in data.columns:
        return data
    legacy = [col for col in _LEGACY_HR_COLUMNS if col in data.columns]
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

    ==================== ===================================================
    legacy               new
    ==================== ===================================================
    index ``time``       column ``r_peak_time`` (timezone-aware, see below)
    ``R_Peak_Idx``       ``r_peak_sample`` (``int64``, rounded)
    ``RR_Interval`` (s)  ``rr_interval_ms`` (milliseconds, multiplied by 1000)
    ``R_Peak_Quality``   ``r_peak_quality``
    ``R_Peak_Outlier``   ``r_peak_outlier``
    ``Heart_Rate``       ``heart_rate_bpm``
    ==================== ===================================================

    ``R_Peak_Idx`` of the legacy outlier correction can contain fractional sample positions (imputed R-peaks). They
    are rounded to the nearest sample (at most 0.5 samples), the other values are not changed.

    The result has the running index ``heartbeat_id``. Timezone-naive times (as in Excel exports) are localized to
    the BioPsyKit default timezone (see :obj:`biopsykit.utils.time.tz`), like
    :func:`~biopsykit.io.ecg.load_hr_phase_dict`. The input is not modified and no warning is emitted.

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
        if the legacy columns ``R_Peak_Idx`` or ``RR_Interval`` are missing or ``R_Peak_Idx`` contains missing or
        infinite values

    """
    if isinstance(data, Mapping):
        return {key: legacy_convert_rpeak_data(value) for key, value in data.items()}
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"Expected a dataframe or a (nested) dict of dataframes, got {type(data).__name__}.")
    missing = {"R_Peak_Idx", "RR_Interval"} - set(data.columns)
    if missing:
        raise ValueError(f"Not a legacy R-peak dataframe: missing the columns {sorted(missing)}.")

    samples = pd.to_numeric(data["R_Peak_Idx"]).to_numpy(dtype=float)
    if not np.isfinite(samples).all():
        raise ValueError("'R_Peak_Idx' must not contain missing or infinite values.")

    times = pd.DatetimeIndex(data.index)
    if times.tz is None:
        times = times.tz_localize(tz)
    result = pd.DataFrame(
        {"r_peak_time": times, "r_peak_sample": np.rint(samples).astype("int64")},
        index=pd.RangeIndex(len(data), name="heartbeat_id"),
    )
    result["rr_interval_ms"] = data["RR_Interval"].to_numpy(dtype=float) * 1000
    for old, new in _LEGACY_RPEAK_COLUMNS.items():
        if old in data.columns:
            result[new] = data[old].to_numpy()
    return result
