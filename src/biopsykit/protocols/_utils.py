"""Utility functions for the ``biopsykit.protocols`` module."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from pandas._libs.lib import is_timedelta_or_timedelta64_array

from biopsykit.utils._datatype_validation_helper import _assert_len_list
from biopsykit.utils.data_processing import split_dict_into_subphases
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


def _split_rpeak_dict_into_subphases(data_dict: dict, subphases: dict[str, int]) -> dict:
    """Split R-peak dataframes in a nested dictionary into subphases based on their ``r_peak_time``.

    The R-peak schema (:obj:`~biopsykit.utils.dtypes.RPeakResultDataFrame`) stores the R-peak time in the column
    ``r_peak_time`` and has the running ``heartbeat_id`` as index. Subphases can only be derived from datetime
    R-peak times.
    """
    result_dict = {}
    for key, value in data_dict.items():
        if isinstance(value, dict):
            result_dict[key] = _split_rpeak_dict_into_subphases(value, subphases)
            continue
        if not isinstance(value, pd.DataFrame):
            raise ValidationError(f"Expected dict or DataFrame, got {type(value)}.")
        if "r_peak_time" not in value.columns or not pd.api.types.is_datetime64_any_dtype(value["r_peak_time"]):
            raise ValueError("Splitting R-peaks into subphases requires the datetime column 'r_peak_time'.")
        subphase_dict = split_dict_into_subphases({key: value.set_index("r_peak_time")}, subphases)[key]
        result_dict[key] = {name: df.reset_index().rename_axis("heartbeat_id") for name, df in subphase_dict.items()}
    return result_dict
