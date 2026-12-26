"""Utility functions for the ``biopsykit.protocols`` module."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from biopsykit.utils._datatype_validation_helper import _assert_len_list
from biopsykit.utils.data_processing import split_dataframe_into_subphases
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
    if np.issubdtype(sample_times.dtype, np.timedelta64):
        # convert into minutes; the unit of the array depends on the pandas version
        sample_times = sample_times.astype("timedelta64[ns]")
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


def _split_rpeak_dict_into_subphases(data_dict: dict, subphases: dict[str, Any]) -> dict:
    """Split R-peak dataframes in a nested dictionary into subphases based on their ``r_peak_time``.

    The R-peak schema (:obj:`~biopsykit.utils.dtypes.RPeakResultDataFrame`) stores the R-peak time in the column
    ``r_peak_time`` and has the running ``heartbeat_id`` as index. Subphases can only be derived from datetime
    R-peak times.

    Subphase times are relative to the time of the first R-peak and follow the same boundary rule as
    :func:`~biopsykit.utils.data_processing.split_dict_into_subphases`: half-open ``[start, end)``, a subphase
    starting at 0 includes the first R-peak. An R-peak exactly on a boundary belongs only to the later subphase.
    If the duration of the last subphase is 0, it lasts until (and includes) the last R-peak. Rules for invalid and
    missing data:

    * non-increasing (including duplicate) R-peak times raise a ``ValueError``
    * an R-peak with missing time (NaT) cannot be assigned to a subphase with certainty. It is attributed to the
      subphases of its neighboring valid R-peaks, which become empty (and thus NaN in the HRV results). All other
      subphases are unchanged
    * if the time of the *first* R-peak is missing, the origin of all subphase times is unknown and all subphases of
      this recording are empty (NaN in the HRV results). The origin is not reconstructed, and the boundaries are
      never shifted. Other recordings are unaffected
    * empty R-peak data result in empty subphases
    """
    result_dict = {}
    for key, value in data_dict.items():
        if isinstance(value, dict):
            result_dict[key] = _split_rpeak_dict_into_subphases(value, subphases)
            continue
        if not isinstance(value, pd.DataFrame):
            raise ValidationError(f"Expected dict or DataFrame, got {type(value)}.")
        result_dict[key] = _split_rpeak_dataframe(value, subphases)
    return result_dict


def _split_rpeak_dataframe(rpeaks: pd.DataFrame, subphases: dict[str, Any]) -> dict[str, pd.DataFrame]:
    if len(rpeaks) > 0 and (
        "r_peak_time" not in rpeaks.columns or not pd.api.types.is_datetime64_any_dtype(rpeaks["r_peak_time"])
    ):
        raise ValueError("Splitting R-peaks into subphases requires the datetime column 'r_peak_time'.")
    split = split_dataframe_into_subphases(rpeaks, subphases, time_column="r_peak_time")
    return {name: _finalize_subphase(df) for name, df in split.items()}


def _finalize_subphase(rpeaks: pd.DataFrame) -> pd.DataFrame:
    return rpeaks.reset_index(drop=True).rename_axis("heartbeat_id")
