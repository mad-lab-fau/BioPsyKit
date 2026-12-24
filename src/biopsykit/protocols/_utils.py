"""Utility functions for the ``biopsykit.protocols`` module."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from pandas._libs.lib import is_timedelta_or_timedelta64_array

from biopsykit.utils._datatype_validation_helper import _assert_len_list
from biopsykit.utils.data_processing import get_subphase_durations
from biopsykit.utils.dtypes import SalivaMeanSeDataFrame
from biopsykit.utils.exceptions import ValidationError


def _get_sample_times(
    saliva_data: dict[str, SalivaMeanSeDataFrame] | SalivaMeanSeDataFrame,
    sample_times: Sequence[int] | dict[str, Sequence[int]],
    test_times: Sequence[int],
    sample_times_absolute: bool | None = False,
) -> Sequence[int] | dict[str, Sequence[int]]:
    if isinstance(sample_times, dict):
        for key in sample_times:
            sample_times[key] = _get_sample_times(
                saliva_data[key], sample_times[key], test_times, sample_times_absolute
            )
        return sample_times

    if isinstance(saliva_data, dict):
        sample_times = {}
        for key in saliva_data:
            sample_times[key] = _get_sample_times(saliva_data[key], sample_times, test_times, sample_times_absolute)
        return sample_times

    if sample_times is None:
        sample_times = _get_sample_times_extract(saliva_data)

    _assert_len_list(test_times, 2)
    # ensure numpy
    sample_times = np.array(sample_times)

    if not sample_times_absolute:
        sample_times = _get_sample_times_absolute(sample_times, test_times)
    return list(sample_times)


def _get_sample_times_absolute(sample_times: np.ndarray, test_times: Sequence[int]):
    if is_timedelta_or_timedelta64_array(sample_times.flatten()):
        # convert into minutes
        sample_times_idx = sample_times.astype(float) / (1e9 * 60)
    else:
        sample_times_idx = sample_times
    index_post = np.where(sample_times_idx >= test_times[0])[0]
    sample_times[index_post] = sample_times[index_post] + (test_times[1] - test_times[0])
    return sample_times


def _get_sample_times_extract(saliva_data: pd.DataFrame):
    if "time" in saliva_data.reset_index().columns:
        return saliva_data.reset_index()["time"].unique()
    raise ValueError(
        "No sample times specified! Sample times must either be specified by passing them to the "
        "'sample_times' parameter or to by including them in 'saliva_data' ('time' column)."
    )


def _check_sample_times_match(data: SalivaMeanSeDataFrame, sample_times: Sequence[int]) -> None:
    if not any(len(sample_times) == s for s in [len(data.index.get_level_values("sample").unique()), len(data)]):
        raise ValidationError(
            "Number of saliva samples in data does not match number of samples in 'sample_times'. "
            f"Expected {len(data)}, got {len(sample_times)}."
        )


def _split_rpeak_dict_into_subphases(data_dict: dict, subphases: dict[str, Any], sampling_rate_hz: float) -> dict:
    """Split R-peak dataframes in a nested dictionary into subphases based on their ``r_peak_time``.

    The R-peak schema (:obj:`~biopsykit.utils.dtypes.RPeakResultDataFrame`) stores the R-peak time in the column
    ``r_peak_time`` and has the running ``heartbeat_id`` as index. Subphases can only be derived from datetime
    R-peak times.

    Subphase times are relative to the time of the first R-peak and, like
    :func:`~biopsykit.utils.data_processing.split_dict_into_subphases`, inclusive at both ends. If the duration of the
    last subphase is 0, it lasts until (and includes) the last R-peak. Rules for invalid and missing data:

    * non-increasing (including duplicate) R-peak times raise a ``ValueError``
    * an R-peak with missing time (NaT) cannot be assigned to a subphase with certainty. It is attributed to the
      subphases of its neighboring valid R-peaks, which become empty (and thus NaN in the HRV results). All other
      subphases are unchanged
    * if the time of the *first* R-peak is missing, the origin of all subphase times is reconstructed from the
      ``r_peak_sample`` difference to the first valid R-peak and ``sampling_rate_hz``, so that the subphase
      boundaries do not move. If that is not possible (missing or inconsistent ``r_peak_sample``), all subphases of
      this recording are empty. Windows are never shifted
    * empty R-peak data result in empty subphases
    """
    result_dict = {}
    for key, value in data_dict.items():
        if isinstance(value, dict):
            result_dict[key] = _split_rpeak_dict_into_subphases(value, subphases, sampling_rate_hz)
            continue
        if not isinstance(value, pd.DataFrame):
            raise ValidationError(f"Expected dict or DataFrame, got {type(value)}.")
        result_dict[key] = _split_rpeak_dataframe(value, subphases, sampling_rate_hz)
    return result_dict


def _get_subphase_origin(rpeaks: pd.DataFrame, valid: np.ndarray, sampling_rate_hz: float) -> pd.Timestamp | None:
    """Return the time of the first R-peak, reconstructing it from ``r_peak_sample`` if its time is missing."""
    times = rpeaks["r_peak_time"]
    if valid[0]:
        return times.iloc[0]
    if "r_peak_sample" not in rpeaks.columns:
        return None
    first_valid = int(np.flatnonzero(valid)[0])
    sample_first = pd.to_numeric(rpeaks["r_peak_sample"].iloc[0], errors="coerce")
    sample_ref = pd.to_numeric(rpeaks["r_peak_sample"].iloc[first_valid], errors="coerce")
    if not (np.isfinite(sample_first) and np.isfinite(sample_ref)) or sample_first >= sample_ref:
        return None
    offset = pd.Timedelta(round((float(sample_ref) - float(sample_first)) * 1e9 / sampling_rate_hz), unit="ns")
    return times.iloc[first_valid] - offset


def _split_rpeak_dataframe(
    rpeaks: pd.DataFrame, subphases: dict[str, Any], sampling_rate_hz: float
) -> dict[str, pd.DataFrame]:
    names = list(subphases.keys())
    if len(rpeaks) == 0:
        return {name: _finalize_subphase(rpeaks) for name in names}
    if "r_peak_time" not in rpeaks.columns or not pd.api.types.is_datetime64_any_dtype(rpeaks["r_peak_time"]):
        raise ValueError("Splitting R-peaks into subphases requires the datetime column 'r_peak_time'.")
    times = rpeaks["r_peak_time"]
    valid = times.notna().to_numpy()
    if not valid.any():
        return {name: _finalize_subphase(rpeaks.iloc[0:0]) for name in names}
    if not (times[valid].diff().iloc[1:] > pd.Timedelta(0)).all():
        raise ValueError("'r_peak_time' must be strictly increasing.")

    origin = _get_subphase_origin(rpeaks, valid, sampling_rate_hz)
    if origin is None:
        # the subphase boundaries cannot be established safely: never shift them
        return {name: _finalize_subphase(rpeaks.iloc[0:0]) for name in names}

    windows = [tuple(w) for w in get_subphase_durations(rpeaks.iloc[0:0], subphases)]
    open_ended = np.ndim(list(subphases.values())) == 1 and list(subphases.values())[-1] == 0
    last_valid_time = times[valid].iloc[-1]

    valid_pos = np.flatnonzero(valid)
    result = {}
    for i, (name, (start, end)) in enumerate(zip(names, windows, strict=True)):
        in_window = times >= origin + pd.Timedelta(seconds=start)
        if open_ended and i == len(names) - 1:
            # a zero duration of the last subphase means "until the last R-peak" (inclusive, no float round-trip)
            in_window &= times <= last_valid_time
        else:
            in_window &= times <= origin + pd.Timedelta(seconds=end)
        affected = False
        for pos in np.flatnonzero(~valid):
            # nearest valid neighbors of the R-peak with missing time
            idx = np.searchsorted(valid_pos, pos)
            neighbors = [valid_pos[j] for j in (idx - 1, idx) if 0 <= j < len(valid_pos)]
            affected |= bool(in_window.iloc[neighbors].any())
        result[name] = _finalize_subphase(rpeaks.iloc[0:0] if affected else rpeaks[in_window])
    return result


def _finalize_subphase(rpeaks: pd.DataFrame) -> pd.DataFrame:
    return rpeaks.reset_index(drop=True).rename_axis("heartbeat_id")
