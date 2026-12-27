"""Module providing various functions for processing more complex structured data (e.g., collected during a study)."""

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import interpolate

from biopsykit.utils._datatype_validation_helper import (
    _assert_dataframes_same_length,
    _assert_has_index_levels,
    _assert_has_multiindex,
    _assert_is_dtype,
)
from biopsykit.utils._participant_level import DEFAULT_PARTICIPANT_LEVEL, _resolve_participant_level
from biopsykit.utils.array_handling import sanitize_input_1d
from biopsykit.utils.dtypes import (
    MeanSeDataFrame,
    MergedStudyDataDict,
    StudyDataDict,
    SubjectConditionDataFrame,
    SubjectConditionDict,
    SubjectDataDict,
    _MeanSeDataFrame,
    is_mean_se_dataframe,
    is_merged_study_data_dict,
    is_study_data_dict,
    is_subject_condition_dataframe,
    is_subject_condition_dict,
    is_subject_data_dict,
)
from biopsykit.utils.functions import se


def _split_data_series(time_intervals: pd.Series) -> dict[str, tuple]:
    if time_intervals.index.nlevels > 1:
        # multi-index series => second level contains start/end times of phases
        time_intervals = time_intervals.unstack().T
        time_intervals = {key: tuple(value.values()) for key, value in time_intervals.to_dict().items()}
    else:
        # time_intervals.sort_values(inplace=True)
        time_intervals = {
            name: (start, end)
            for name, start, end in zip(time_intervals.index, time_intervals[:-1], time_intervals[1:], strict=False)
        }
    return time_intervals


def split_data(
    data: pd.DataFrame,
    time_intervals: pd.DataFrame | pd.Series | dict[str, Sequence[str]],
    include_start: bool | None = False,
) -> dict[str, pd.DataFrame]:
    """Split data into different phases based on time intervals.

    The start and end times of the phases are prodivded via the ``time_intervals`` parameter and can either be a
    :class:`~pandas.Series`, 1 row of a :class:`~pandas.DataFrame`, or a dictionary with start and end times per phase.


    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        data to be split
    time_intervals : dict or :class:`~pandas.Series` or :class:`~pandas.DataFrame`
        time intervals indicating where the data should be split. This can be:

        * :class:`~pandas.Series` object or 1 row of a :class:`~pandas.DataFrame` with `start` times of each phase.
          The phase names are then derived from the `index` names in case of a :class:`~pandas.Series` or from the
          `columns` names in case of a :class:`~pandas.DataFrame`.
        * dictionary with phase names (keys) and tuples with start and end times of the phase (values)

    include_start: bool, optional
        ``True`` to include data from the beginning of the recording to the start of the earliest phase as the
        first phase (this phase will be named "Start"), ``False`` to discard this data. There is no phase "Start" if
        the recording starts within a phase or after all phases. Default: ``False``


    Returns
    -------
    dict
        dictionary with data split into different phases


    Examples
    --------
    >>> from biopsykit.utils.data_processing import split_data
    >>> # read pandas dataframe from csv file and split data based on time interval dictionary
    >>> data = pd.read_csv("path-to-file.csv")
    >>> # Example 1: define time intervals (start and end) of the different recording phases as dictionary
    >>> time_intervals = {"Part1": ("09:00", "09:30"), "Part2": ("09:30", "09:45"), "Part3": ("09:45", "10:00")}
    >>> data_dict = split_data(data=data, time_intervals=time_intervals)
    >>> # Example 2: define time intervals as pandas Series. Here, only start times of the are required, it is assumed
    >>> # that the phases are back to back
    >>> time_intervals = pd.Series(data=["09:00", "09:30", "09:45", "10:00"], index=["Part1", "Part2", "Part3", "End"])
    >>> data_dict = split_data(data=data, time_intervals=time_intervals)
    >>>
    >>> # Example: Get Part 2 of data_dict
    >>> print(data_dict['Part2'])

    """
    _assert_is_dtype(time_intervals, (pd.DataFrame, pd.Series, dict))

    if isinstance(time_intervals, pd.DataFrame):
        if len(time_intervals) > 1:
            raise ValueError("Only dataframes with 1 row allowed!")
        time_intervals = time_intervals.iloc[0]

    if isinstance(time_intervals, pd.Series):
        time_intervals = _split_data_series(time_intervals)

    data_dict = {name: data.between_time(*start_end) for name, start_end in time_intervals.items()}
    data_dict = {name: data for name, data in data_dict.items() if not data.empty}
    if include_start:
        start = _get_start_phase(data, data_dict, time_intervals)
        if not start.empty:
            data_dict = {"Start": start, **data_dict}
    return data_dict


def _get_start_phase(
    data: pd.DataFrame, data_dict: dict[str, pd.DataFrame], time_intervals: dict[str, Sequence[str]]
) -> pd.DataFrame:
    if not data_dict:
        # no phase contains data: the recording must end before the start times of all phases
        ends_before = [len(data.iloc[-1:].between_time("00:00", start)) for start, *_ in time_intervals.values()]
        return data if ends_before and all(ends_before) else data.iloc[:0]

    first_phase = min(data_dict, key=lambda name: data_dict[name].index[0])
    first_time = data_dict[first_phase].index[0]
    start = data[data.index < first_time]
    if start.empty or data_dict[first_phase].iloc[:1].at_time(time_intervals[first_phase][0]).empty:
        return start
    # a sample exactly at the boundary belongs to both phases, as for all other phases
    return data[data.index <= first_time]


def exclude_subjects(
    excluded_subjects: Sequence[str] | Sequence[int], index_name: str | None = None, **kwargs
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    """Exclude subjects from dataframes.

    This function can be used to exclude subject IDs for later analysis from different kinds of dataframes, such as:

    * dataframes with subject condition information
      (:obj:`~biopsykit.utils.dtypes.SubjectConditionDataFrame`)
    * dataframes with time log information
    * dataframes with (processed) data (e.g., :obj:`biopsykit.utils.dtypes.SalivaRawDataFrame` or
      :obj:`~biopsykit.utils.dtypes.MeanSeDataFrame`)

    All dataframes can be supplied at once via ``**kwargs``.

    Parameters
    ----------
    excluded_subjects : list of str or int
        list with subjects IDs to be excluded
    index_name : str, optional
        name of dataframe index level with participant IDs or ``None`` to use the default name ``participant`` (the
        former default name ``subject`` is still recognized, but deprecated). Default: ``None``
    **kwargs :
        data to be cleaned as key-value pairs

    Returns
    -------
    :class:`~pandas.DataFrame` or dict of such
        dictionary with cleaned versions of the dataframes passed to the function via ``**kwargs``
        or dataframe if function was only called with one single dataframe

    """
    cleaned_data: dict[str, pd.DataFrame] = {}

    for key, data in kwargs.items():
        _assert_is_dtype(data, pd.DataFrame)
        level_name = _resolve_participant_level(data.index.names, index_name)
        if level_name in data.index.names:
            level_values = data.index.get_level_values(level_name)
            if (level_values.dtype == object and all(isinstance(s, str) for s in excluded_subjects)) or (
                level_values.dtype == int and all(isinstance(s, int) for s in excluded_subjects)
            ):
                cleaned_data[key] = _exclude_single_subject(data, excluded_subjects, level_name, key)
            else:
                raise ValueError(f"{key}: dtypes of index and subject ids to be excluded do not match!")
        else:
            raise ValueError(f"No '{level_name}' level in index!")
    if len(cleaned_data) == 1:
        cleaned_data = next(iter(cleaned_data.values()))
    return cleaned_data


def _exclude_single_subject(
    data: pd.DataFrame, excluded_subjects: Sequence[str] | Sequence[int], index_name: str, dataset_name: str
) -> pd.DataFrame:
    # dataframe index and subjects are both strings or both integers
    try:
        if isinstance(data.index, pd.MultiIndex):
            # MultiIndex => specify index level
            return data.drop(index=excluded_subjects, level=index_name)
        # Regular Index
        return data.drop(index=excluded_subjects)
    except KeyError:
        warnings.warn(f"Not all subjects of {excluded_subjects} exist in '{dataset_name}'!")
        level = index_name if isinstance(data.index, pd.MultiIndex) else None
        return data.drop(index=excluded_subjects, level=level, errors="ignore")


def normalize_to_phase(subject_data_dict: SubjectDataDict, phase: str | pd.DataFrame) -> SubjectDataDict:
    """Normalize time series data per subject to the phase specified by ``normalize_to``.

    The result is the relative change (of, for example, heart rate) compared to the mean value in ``phase``.

    Parameters
    ----------
    subject_data_dict : :class:`~biopsykit.utils.dtypes.SubjectDataDict`
        ``SubjectDataDict``, i.e., a dictionary with a :class:`~biopsykit.utils.dtypes.PhaseDict`
        for each subject
    phase : str or :class:`~pandas.DataFrame`
        phase to normalize all other data to. If ``phase`` is a string then it is interpreted as the name of a phase
        present in ``subject_data_dict``. If ``phase`` is a DataFrame then the data will be normalized (per subject)
        to the mean value of the DataFrame.

    Returns
    -------
    dict
        dictionary with normalized data per subject

    """
    _assert_is_dtype(phase, (str, pd.DataFrame))
    dict_subjects_norm = {}
    for subject_id, data in subject_data_dict.items():
        bl_mean = data[phase].mean() if isinstance(phase, str) else phase.mean()
        dict_subjects_norm[subject_id] = {p: (df - bl_mean) / bl_mean * 100 for p, df in data.items()}

    return dict_subjects_norm


def resample_sec(data: pd.DataFrame | pd.Series) -> pd.DataFrame:
    """Resample input data to a frequency of 1 Hz.

    The result has one sample per second at the times ``0, 1, ..., N-1`` seconds after the first sample of ``data``
    (``N`` is the duration of ``data`` in seconds rounded up). The first sample is the first value of ``data``, and the
    sample at index ``k`` is the value ``k`` seconds after the start, so a phase of ``N`` seconds is the interval
    ``[0, N)`` with ``N`` samples. No value is extrapolated beyond the last sample of ``data``.

    .. note::
        For resampling the index of ``data`` either be has to be a :class:`~pandas.DatetimeIndex`
        or a :class:`~pandas.Index` with time information in seconds.


    Parameters
    ----------
    data : :class:`~pandas.DataFrame` or :class:`~pandas.Series`
        data to resample. Index of data needs to be a :class:`~pandas.DatetimeIndex`


    Returns
    -------
    :class:`~pandas.DataFrame`
        dataframe with data resampled to 1 Hz


    Raises
    ------
    ValueError
        If ``data`` is not a DataFrame or Series

    """
    _assert_is_dtype(data, (pd.DataFrame, pd.Series))

    column_name = data.columns if isinstance(data, pd.DataFrame) else [data.name]

    if isinstance(data.index, pd.DatetimeIndex):
        x_old = np.array((data.index - data.index[0]).total_seconds())
    else:
        x_old = np.array(data.index - data.index[0])
    x_new = np.arange(0, np.ceil(x_old[-1]))
    data = sanitize_input_1d(data)

    interpol_f = interpolate.interp1d(x=x_old, y=data, fill_value="extrapolate")
    return pd.DataFrame(interpol_f(x_new), index=pd.Index(x_new, name="time"), columns=column_name)


def resample_dict_sec(
    data_dict: dict[str, Any],
) -> dict[str, Any]:
    """Resample all data in the dictionary to 1 Hz data.

    This function recursively looks for all dataframes in the dictionary and resamples data to 1 Hz using
    :func:`~biopsykit.utils.data_processing.resample_sec`.


    Parameters
    ----------
    data_dict : dict
        nested dictionary with data to be resampled


    Returns
    -------
    dict
        nested dictionary with data resampled to 1 Hz


    See Also
    --------
    :func:`~biopsykit.utils.data_processing.resample_sec`
        resample dataframe to 1 Hz

    """
    result_dict = {}
    for key, value in data_dict.items():
        if isinstance(value, pd.DataFrame | pd.Series):
            result_dict[key] = resample_sec(value)
        elif isinstance(value, dict):
            result_dict[key] = resample_dict_sec(value)
        else:
            raise TypeError("Invalid input format!")
    return result_dict


def select_dict_phases(subject_data_dict: SubjectDataDict, phases: str | Sequence[str]) -> SubjectDataDict:
    """Select specific phases from :obj:`~biopsykit.utils.dtypes.SubjectDataDict`.

    Parameters
    ----------
    subject_data_dict : :obj:`~biopsykit.utils.dtypes.SubjectDataDict`
        ``SubjectDataDict``, i.e. a dictionary with :obj:`~biopsykit.utils.dtypes.PhaseDict` for each subject
    phases : list of str
        list of phases to select

    Returns
    -------
    :obj:`~biopsykit.utils.dtypes.SubjectDataDict`
        ``SubjectDataDict`` containing only the phases of interest

    """
    is_subject_data_dict(subject_data_dict)
    if isinstance(phases, str):
        phases = [phases]
    return {
        subject: {phase: dict_subject[phase] for phase in phases} for subject, dict_subject in subject_data_dict.items()
    }


def rearrange_subject_data_dict(
    subject_data_dict: SubjectDataDict,
) -> StudyDataDict:
    """Rearrange ``SubjectDataDict`` to ``StudyDataDict``.

    A :obj:`~biopsykit.utils.dtypes.StudyDataDict` is constructed from a
    :obj:`~biopsykit.utils.dtypes.SubjectDataDict` by swapping outer (subject IDs) and inner
    (phase names) dictionary keys.

    The **input** needs to be a :obj:`~biopsykit.utils.dtypes.SubjectDataDict`,
    a nested dictionary in the following format:

    | {
    |   "subject1" : { "phase_1" : dataframe, "phase_2" : dataframe, ... },
    |   "subject2" : { "phase_1" : dataframe, "phase_2" : dataframe, ... },
    |   ...
    | }

    The **output** format will be the following:

    | {
    |   "phase_1" : { "subject1" : dataframe, "subject2" : dataframe, ... },
    |   "phase_2" : { "subject1" : dataframe, "subject2" : dataframe, ... },
    |   ...
    | }


    Parameters
    ----------
    subject_data_dict : :obj:`~biopsykit.utils.dtypes.SubjectDataDict`
        ``SubjectDataDict``, i.e. a dictionary with data from multiple subjects, each containing data from
        multiple phases (in form of a :obj:`~biopsykit.utils.dtypes.PhaseDict`)


    Returns
    -------
    :obj:`~biopsykit.utils.dtypes.StudyDataDict`
        rearranged ``SubjectDataDict``

    """
    dict_flipped = {}
    phases = [np.array(dict_phase.keys()) for dict_phase in subject_data_dict.values()]
    if not all(phases[0] == p for p in phases):
        raise ValueError(
            "Error rearranging the dictionary! Not all 'PhaseDict's have the same phases. "
            "To rearrange the 'SubjectDataDict', "
            "the dictionaries of all subjects need to have the exact same phases!"
        )

    for subject, phase_dict in subject_data_dict.items():
        for phase, df in phase_dict.items():
            dict_flipped.setdefault(phase, dict.fromkeys(subject_data_dict.keys()))
            dict_flipped[phase][subject] = df

    return dict_flipped


def cut_phases_to_shortest(study_data_dict: StudyDataDict, phases: Sequence[str] | None = None) -> StudyDataDict:
    """Cut time-series data to shortest duration of a subject in each phase.

    To overlay time-series data from multiple subjects in an `ensemble plot` it is beneficial if all data have
    the same length. For that reason, data can be cut to the same length using this function.

    Parameters
    ----------
    study_data_dict : :obj:`~biopsykit.utils.dtypes.StudyDataDict`
        ``StudyDataDict``, i.e. a dictionary with data from multiple phases, each phase containing data from
        different subjects.
    phases : list of str, optional
        list of phases if only a subset of phases should be cut or ``None`` to cut all phases.
        Default: ``None``

    Returns
    -------
    :obj:`~biopsykit.utils.dtypes.StudyDataDict`
        ``StudyDataDict`` with data cut to the shortest duration in each phase

    """
    is_study_data_dict(study_data_dict)

    if phases is None:
        phases = study_data_dict.keys()

    dict_cut = {}
    for phase in phases:
        min_dur = min(len(df) for df in study_data_dict[phase].values())
        dict_cut[phase] = {subject: df.iloc[0:min_dur].copy() for subject, df in study_data_dict[phase].items()}

    is_study_data_dict(study_data_dict)
    return dict_cut


def merge_study_data_dict(
    study_data_dict: StudyDataDict, dict_levels: Sequence[str] | None = None
) -> MergedStudyDataDict:
    """Merge inner dictionary level of :obj:`~biopsykit.utils.dtypes.StudyDataDict` into one dataframe.

    This function removes the inner level of the nested ``StudyDataDict`` by merging data from all subjects
    into one dataframe for each phase.

    .. note::
        To merge data from different subjects into one dataframe the data are all expected to have the same length!
        If this is not the case, all data needs to be cut to equal length first, e.g. using
        :func:`~biopsykit.utils.data_processing.cut_phases_to_shortest`.


    Parameters
    ----------
    study_data_dict : :obj:`~biopsykit.utils.dtypes.StudyDataDict`
        ``StudyDataDict``, i.e. a dictionary with data from multiple phases, each phase containing data from
        different subjects.
    dict_levels : list of str
        list with names of dictionary levels or ``None`` to use the default names ``["phase", "participant"]``.


    Returns
    -------
    :obj:`~biopsykit.utils.dtypes.MergedStudyDataDict`
        ``MergedStudyDataDict`` with data of all subjects merged into one dataframe for each phase

    """
    is_study_data_dict(study_data_dict)

    if dict_levels is None:
        dict_levels = ["phase", DEFAULT_PARTICIPANT_LEVEL]

    dict_merged = {}
    for phase, dict_phase in study_data_dict.items():
        _assert_dataframes_same_length(list(dict_phase.values()))
        df_merged = pd.concat(dict_phase, names=dict_levels[1:], axis=1)
        df_merged.columns = df_merged.columns.droplevel(-1)
        dict_merged[phase] = df_merged

    is_merged_study_data_dict(dict_merged)
    return dict_merged


def split_dict_into_subphases(
    data_dict: dict[str, Any],
    subphases: dict[str, int | tuple[int, int]],
) -> dict[str, dict[str, Any]]:
    """Split dataframes in a nested dictionary into subphases.

    By further splitting a dataframe into subphases a new dictionary level is created. The new dictionary level
    then contains the subphases with their data.

    Subphase boundaries are always *times in seconds*, never row positions. Each dataframe needs time information,
    either as :class:`~pandas.DatetimeIndex` or as numeric index with time in seconds (e.g., the ``time`` index of
    data resampled to 1 Hz by :func:`~biopsykit.utils.data_processing.resample_sec`). Otherwise, a ``ValueError``
    is raised. Subphase boundaries are

    * relative to the first timestamp for a :class:`~pandas.DatetimeIndex`, and
    * relative to 0 for a numeric index, i.e., the index values are the seconds since the start of the phase.

    Boundary convention (the same for datetime and numeric times): subphases are half-open ``[start, end)``
    relative to the origin: they include the sample at ``start`` and exclude the sample at ``end``. A sample exactly on
    a boundary therefore belongs only to the *later* subphase, so every sample belongs to exactly one subphase (for
    consecutive subphases). The same rule applies to subphases given as durations and as ``(start, end)`` tuples: a
    sample exactly at the end of the last subphase is *not* part of it. To keep all samples until the end of the data,
    set the duration of the last subphase to 0 (see the note below). For 1 Hz data as returned by
    :func:`~biopsykit.utils.data_processing.resample_sec` (index ``0..N-1``, the sample at index ``k`` is the value
    ``k`` seconds after the start) a subphase of ``d`` seconds contains exactly ``d`` samples. Samples with missing
    values (NaN) stay in their subphase.
    For the handling of missing and invalid times see
    :func:`~biopsykit.utils.data_processing.split_dataframe_into_subphases`.

    .. note::
        If the duration of the last subphase is unknown (e.g., because it has variable length) this can be
        indicated by setting the duration of this subphase to 0.
        The last subphase then lasts until (and includes) the last valid timestamp of the data.

    Parameters
    ----------
    data_dict : dict
        dictionary with an arbitrary number of outer level (e.g., conditions, phases, etc.) as keys and
        dataframes with data to be split into subphases as values
    subphases : dict
        dictionary with subphase names (keys) and subphase durations or start and end times (values) in seconds

    Returns
    -------
    dict
        dictionary where each dataframe in the dictionary is split into the subphases specified by ``subphases``

    Raises
    ------
    ValueError
        if a dataframe has no time information, or its times are not strictly increasing

    """
    result_dict = {}
    for key, value in data_dict.items():
        _assert_is_dtype(value, (dict, pd.DataFrame))
        if isinstance(value, dict):
            # nested dictionary
            result_dict[key] = split_dict_into_subphases(value, subphases)
        else:
            result_dict[key] = split_dataframe_into_subphases(value, subphases)
    return result_dict


def _is_open_ended(subphases: dict[str, Any]) -> bool:
    """Check whether the last subphase has an unknown duration (duration 0)."""
    last = list(subphases.values())[-1] if len(subphases) > 0 else None
    return last is not None and np.ndim(last) == 0 and last == 0


def _subphase_windows(subphases: dict[str, Any]) -> list[tuple[float, float | None]]:
    """Compute (start, end) in seconds of each subphase. The end of an open-ended last subphase is ``None``."""
    values = list(subphases.values())
    if len(values) == 0:
        return []
    if np.ndim(values[0]) == 0:
        # consecutive subphases, values are durations
        ends = list(np.cumsum(values))
        starts = [0, *ends[:-1]]
        windows = list(zip(starts, ends, strict=True))
        if _is_open_ended(subphases):
            windows[-1] = (windows[-1][0], None)
        return windows
    return [(start, end) for start, end in values]


_TIME_INDEX_NAMES = frozenset({"time", "time_s", "time_sec", "seconds", "sec", "t"})


def _is_time_name(name: Any) -> bool:
    return isinstance(name, str) and name.lower() in _TIME_INDEX_NAMES


def _get_time_values(data: pd.DataFrame | pd.Series, time_column: str | None = None) -> pd.Series:
    """Get time of each sample (datetime or numeric seconds) as Series aligned positionally with ``data``."""
    if time_column is not None:
        if time_column not in data.columns:
            raise ValueError(f"Splitting into subphases requires the time column '{time_column}'.")
        times = data[time_column]
        valid_dtype = pd.api.types.is_datetime64_any_dtype(times) or pd.api.types.is_numeric_dtype(times)
        if not valid_dtype or pd.api.types.is_bool_dtype(times):
            raise ValueError(f"Time column '{time_column}' must be datetime or numeric (seconds).")
        return pd.Series(times.to_numpy(), index=range(len(times)))
    index = data.index
    if isinstance(index, pd.DatetimeIndex):
        return pd.Series(index.to_numpy(), index=range(len(index)))
    is_numeric = pd.api.types.is_numeric_dtype(index) and not pd.api.types.is_bool_dtype(index)
    if is_numeric and not isinstance(index, (pd.RangeIndex, pd.MultiIndex)) and _is_time_name(index.name):
        return pd.Series(index.to_numpy(), index=range(len(index)))
    raise ValueError(
        "Splitting into subphases requires time information: a DatetimeIndex, a numeric index named after time in "
        f"seconds ({sorted(_TIME_INDEX_NAMES)}) or a time column (use split_dataframe_into_subphases(..., "
        f"time_column=...)), got index of type {type(index).__name__} with name {index.name!r}. Subphase boundaries "
        "are times in seconds, not row positions."
    )


def _validate_times(times: pd.Series) -> np.ndarray:
    """Validate the times that determine subphase boundaries and return the mask of valid (non-missing) times.

    Times must be finite and strictly increasing (ignoring missing times). Adjacent times are compared directly
    (no subtraction), so unsigned integer times cannot wrap around.
    """
    valid = times.notna().to_numpy()
    values = times.to_numpy()[valid]
    if not pd.api.types.is_datetime64_any_dtype(times) and np.isinf(values.astype(float)).any():
        raise ValueError("Times must be finite to split data into subphases.")
    if (values[1:] <= values[:-1]).any():
        raise ValueError("Times must be strictly increasing to split data into subphases.")
    return valid


def split_dataframe_into_subphases(
    data: pd.DataFrame, subphases: dict[str, int | tuple[int, int]], time_column: str | None = None
) -> dict[str, pd.DataFrame]:
    """Split a dataframe into subphases based on its time information.

    Time information is taken from the ``time_column`` or, if ``None``, from the index, which must be a
    :class:`~pandas.DatetimeIndex` or a numeric (float or integer) index with time in seconds. To make sure row
    positions are never mistaken for seconds, a numeric index is only accepted if its *name* marks it as time
    (``time``, ``time_s``, ``time_sec``, ``seconds``, ``sec`` or ``t``, case-insensitive, as set by
    :func:`~biopsykit.utils.data_processing.resample_sec`) and it is not a :class:`~pandas.RangeIndex`. Otherwise (e.g.,
    unnamed integer indices resulting from ``reset_index()`` or filtering) pass the times via ``time_column``.
    The name is only a safeguard against row positions: the caller remains responsible for the values being seconds
    (e.g., an integer index named ``t`` holding sample numbers would be accepted).
    The subphase boundaries (in seconds, see
    :func:`~biopsykit.utils.data_processing.get_subphase_durations`) are relative to the first timestamp for
    datetime times and relative to 0 for numeric times.

    Boundary convention (the same for datetime and numeric times): each subphase is half-open ``[start, end)``,
    i.e., it includes the sample at ``start`` and excludes the sample at ``end``. A boundary sample therefore belongs
    only to the later subphase, and consecutive subphases neither duplicate nor lose samples. The rule is the same for
    subphases given as durations and as ``(start, end)`` tuples, including the last subphase: a sample exactly at its
    end is not part of it. For tuples, gaps between them belong to no subphase, and samples in the overlap of two tuples
    belong to both. If the duration of the last subphase is 0, it lasts until (and includes) the last valid timestamp.
    Samples are never dropped because of missing *values* (NaN). Rules for invalid and missing *times*:

    * infinite and non-increasing (including duplicate) times raise a ``ValueError`` (checked by direct comparison, also
      for unsigned integer times)
    * a sample with missing time (NaT/NaN) cannot be assigned to a subphase with certainty. It is attributed to the
      subphases of its neighboring valid samples, which become empty. All other subphases are unchanged
    * if the time of the *first* sample is missing (datetime times only), the origin of all subphase times is unknown
      and all subphases of this recording are empty. The origin is not reconstructed and the boundaries are never
      shifted
    * empty data result in empty subphases

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        data to split
    subphases : dict
        dictionary with subphase names as keys and subphase durations (int) or start and end times (tuples) in seconds
    time_column : str, optional
        name of the column with the time of each sample or ``None`` to use the index

    Returns
    -------
    dict
        dictionary with subphase names as keys and the data of each subphase (original index and columns) as values

    Raises
    ------
    ValueError
        if the data have no (valid) time information or the times are not strictly increasing

    """
    names = list(subphases.keys())
    if len(data) == 0:
        return {name: data.iloc[0:0].copy() for name in names}
    times = _get_time_values(data, time_column)
    is_datetime = pd.api.types.is_datetime64_any_dtype(times)
    valid = _validate_times(times)

    def empty():
        return {name: data.iloc[0:0].copy() for name in names}

    if not valid.any():
        return empty()

    if is_datetime:
        if not valid[0]:
            # the origin of all subphase times (first timestamp) is unknown: never shift the boundaries
            return empty()
        origin = times.iloc[0]
        to_time = lambda sec: origin + pd.Timedelta(seconds=sec)  # noqa: E731
    else:
        to_time = float  # numeric times are seconds since the start of the phase
    last_valid_time = times[valid].iloc[-1]

    valid_pos = np.flatnonzero(valid)
    invalid_neighbors = []
    for pos in np.flatnonzero(~valid):
        idx = np.searchsorted(valid_pos, pos)
        invalid_neighbors.append([valid_pos[j] for j in (idx - 1, idx) if 0 <= j < len(valid_pos)])

    result = {}
    windows = _subphase_windows(subphases)
    for name, (start, end) in zip(names, windows, strict=True):
        # one rule for all time types and notations: [start, end). Only an open-ended last subphase (duration 0) lasts
        # until the last valid time (inclusive, no float round-trip)
        in_window = times >= to_time(start)
        if end is None:
            in_window &= times <= last_valid_time
        else:
            in_window &= times < to_time(end)
        affected = any(in_window.iloc[neighbors].any() for neighbors in invalid_neighbors)
        result[name] = data.iloc[0:0].copy() if affected else data[in_window.to_numpy()].copy()
    return result


def get_subphase_durations(
    data: pd.DataFrame, subphases: dict[str, int | tuple[int, int]], time_column: str | None = None
) -> Sequence[tuple[float, float]]:
    """Compute subphase start and end times in seconds.

    The subphases can be specified in two different ways:

    * If the dictionary entries in ``subphases`` are integer, it's assumed that subphases are consecutive,
      i.e., each subphase begins right after the previous one, and the entries indicate the *durations* of each
      subphase. The start and end times of each subphase will then be computed from the subphase durations.
    * If the dictionary entries in ``subphases`` are tuples, it's assumed that the start and end times of each
      subphase are directly provided.

    .. note::
        If the duration of the last subphase is unknown (e.g., because it has variable length) this can be
        indicated by setting the duration of this subphase to 0.
        The end of this subphase is then the time (in seconds, see below) of the last valid sample of ``data``.
        For this, ``data`` needs time information (:class:`~pandas.DatetimeIndex` or numeric index named as time in
        seconds, or ``time_column``), otherwise a ``ValueError`` is raised. Row counts are never used.
        If the data end before the start of the last subphase, this subphase has zero width at its start (never
        negative). The returned boundaries are the same for datetime and numeric times, and so is the splitting
        convention at the boundaries (half-open ``[start, end)``, see
        :func:`~biopsykit.utils.data_processing.split_dataframe_into_subphases`).

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        dataframe with data from one phase. Only used to determine the end of the last subphase if this subphase
        is expected to have variable duration.
    subphases : dict
        dictionary with subphase names as keys and subphase durations (as integer) or start and end
        times (as tuples of integer) as values in seconds
    time_column : str, optional
        name of the column with the time of each sample or ``None`` to use the index

    Returns
    -------
    list
        list with start and end times of each subphase in seconds relative to beginning of the phase (first
        timestamp for datetime times, 0 for numeric times)

    Raises
    ------
    ValueError
        if the duration of the last subphase is 0 and ``data`` has no time information, no valid (all times
        missing, first datetime missing) or invalid (infinite, not strictly increasing) times

    Examples
    --------
    >>> from biopsykit.utils.data_processing import get_subphase_durations
    >>> # Option 1: Subphases consecutive, subphase durations provided
    >>> get_subphase_durations(data, {"Start": 60, "Middle": 120, "End": 60})
    >>> # Option 2: Subphase start and end times provided
    >>> get_subphase_durations(data, {"Start": (0, 50), "Middle": (60, 160), "End": (180, 240)})

    """
    windows = _subphase_windows(subphases)
    if len(windows) == 0 or windows[-1][1] is not None:
        return windows
    # open-ended last subphase: end is the last valid time of the data in seconds
    times = _get_time_values(data, time_column)
    valid = _validate_times(times)
    if not valid.any():
        raise ValueError("Cannot determine the end of the last subphase: all times of the data are missing.")
    last_valid_time = times[valid].iloc[-1]
    if pd.api.types.is_datetime64_any_dtype(times):
        if not valid[0]:
            raise ValueError(
                "Cannot determine the end of the last subphase: the time of the first sample (origin of the "
                "subphase times) is missing."
            )
        # resolution-aware (ns, us, ms, s) and exact, no truncation to microseconds
        end = (last_valid_time - times.iloc[0]) / pd.Timedelta(1, "s")
    else:
        end = float(last_valid_time)
    # if the data end before the start of the last subphase, it has no samples: zero width at its start
    return [*windows[:-1], (windows[-1][0], max(end, windows[-1][0]))]


def add_subject_conditions(
    data: pd.DataFrame,
    condition_list: SubjectConditionDict | SubjectConditionDataFrame,
    participant_level: str | None = None,
) -> pd.DataFrame:
    """Add subject conditions to dataframe.

    This function expects a dataframe with data from multiple subjects and information on which subject
    belongs to which condition.


    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        dataframe where new index level ``condition`` with subject conditions should be added to
    condition_list : ``SubjectConditionDict`` or ``SubjectConditionDataFrame``
        :obj:`~biopsykit.utils.dtypes.SubjectConditionDict` or
        :obj:`~biopsykit.utils.dtypes.SubjectConditionDataFrame` with information on which subject belongs to
        which condition
    participant_level : str, optional
        name of the index level containing participant IDs in ``condition_list`` or ``None`` to use
        the default name ``participant`` (the former default name ``subject`` is still recognized, but
        deprecated). Default: ``None``


    Returns
    -------
    :class:`~pandas.DataFrame`
        dataframe with new index level ``condition`` indicating which subject belongs to which condition

    """
    if is_subject_condition_dataframe(condition_list, raise_exception=False, participant_level=participant_level):
        condition_list = condition_list.groupby("condition").groups
    is_subject_condition_dict(condition_list)
    return pd.concat({cond: data.loc[subjects] for cond, subjects in condition_list.items()}, names=["condition"])


def split_subject_conditions(
    data_dict: dict[str, Any],
    condition_list: SubjectConditionDict | SubjectConditionDataFrame,
    participant_level: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Split dictionary with data based on conditions subjects were assigned to.

    This function adds a new outer dictionary level with the different conditions as keys and dictionaries
    belonging to the conditions as values. For that, it expects a dictionary with data from multiple subjects and
    information on which subject belongs to which condition.


    Parameters
    ----------
    data_dict : dict
        (nested) dictionary with data which should be split based on the conditions subjects belong to
    condition_list : ``SubjectConditionDict`` or ``SubjectConditionDataFrame``
        :obj:`~biopsykit.utils.dtypes.SubjectConditionDict` or
        :obj:`~biopsykit.utils.dtypes.SubjectConditionDataFrame` with information on which subject belongs to
        which condition
    participant_level : str, optional
        name of the index level containing participant IDs in ``condition_list`` or ``None`` to use
        the default name ``participant`` (the former default name ``subject`` is still recognized, but
        deprecated). Default: ``None``


    Returns
    -------
    dict
        dictionary with additional outer level indicating which subject belongs to which condition

    """
    if is_subject_condition_dataframe(condition_list, raise_exception=False, participant_level=participant_level):
        condition_list = condition_list.groupby("condition").groups
    is_subject_condition_dict(condition_list)
    return {cond: _splits_subject_conditions(data_dict, subjects) for cond, subjects in condition_list.items()}


def _splits_subject_conditions(data_dict: dict[str, Any], subject_list: Sequence[str]):
    _assert_is_dtype(data_dict, (dict, pd.DataFrame))
    if isinstance(data_dict, pd.DataFrame):
        return data_dict[subject_list]
    return {key: _splits_subject_conditions(value, subject_list) for key, value in data_dict.items()}


def mean_per_subject_dict(
    data: dict[str, Any],
    dict_levels: Sequence[str],
    param_name: str,
    participant_level: str = DEFAULT_PARTICIPANT_LEVEL,
) -> pd.DataFrame:
    """Compute mean values of time-series data from a nested dictionary.

    This function computes the mean value of time-series data in a nested dictionary per subject and combines it into
    a joint dataframe. The dictionary will be traversed recursively and can thus have arbitrary depth.
    The most inner level must contain dataframes with time-series data of which mean values will be computed.
    The names of the dictionary levels are specified by ``dict_levels``.


    Parameters
    ----------
    data: dict
        nested dictionary with data on which mean should be computed. The number of nested levels must match the
        number of levels specified in ``dict_levels``.
    dict_levels : list of str
        list with names of dictionary levels.
    param_name : str
        type of data of which mean values will be computed from.
        This will also be the column name in the resulting dataframe.
    participant_level : str, optional
        name of the index level with participant IDs if the dataframes in ``data`` have one column per participant
        (see :obj:`~biopsykit.utils.dtypes.MergedStudyDataDict`). Default: ``participant``


    Returns
    -------
    :class:`~pandas.DataFrame`
        dataframe with ``dict_levels`` as index levels and mean values of time-series data as column values

    """
    result_data = {}

    one_col_df = False
    for key, value in data.items():
        _assert_is_dtype(value, (dict, pd.DataFrame))
        if isinstance(value, dict):
            if len(dict_levels) <= 1:
                raise ValueError("Invalid number of 'dict_levels' specified!")
            # nested dictionary
            key_len = 1 if isinstance(key, str | int) else len(key)
            result_data[key] = mean_per_subject_dict(value, dict_levels[key_len:], param_name, participant_level)
        else:
            # do not modify the input (its column index may be shared with previously returned frames)
            value_subject = value.rename_axis(columns=participant_level)
            if len(value.columns) == 1:
                one_col_df = True
            df = pd.DataFrame(value_subject.mean(axis=0), columns=[param_name])
            result_data[key] = df

    key_lengths = list({1 if isinstance(k, str | int) else len(k) for k in result_data})
    if len(key_lengths) != 1:
        raise ValueError("Inconsistent dictionary key lengths!")
    key_lengths = key_lengths[0]
    names = dict_levels[0:key_lengths]
    if isinstance(names, str):
        names = [names]
    ret = pd.concat(result_data, names=names)
    if one_col_df:
        ret.index = ret.index.droplevel(-1)
    return ret


def mean_se_per_phase(data: pd.DataFrame, participant_level: str | None = None) -> MeanSeDataFrame:
    """Compute mean and standard error over all subjects in a dataframe.

    .. note::
        The dataframe in ``data`` is expected to have a :class:`~pandas.MultiIndex` with at least two levels,
        one of the levels being the level with participant IDs!

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        dataframe with :class:`~pandas.MultiIndex` from which to compute mean and standard error
    participant_level : str, optional
        name of the index level containing participant IDs or ``None`` to use the default name ``participant`` (the
        former default name ``subject`` is still recognized, but deprecated). Default: ``None``

    Returns
    -------
    :class:`~pandas.DataFrame`
        dataframe with mean and standard error over all subjects

    """
    # expect dataframe to have at least 2 levels, one of it being the participant level
    _assert_has_multiindex(data, expected=True, nlevels=2, nlevels_atleast=True)
    participant_level = _resolve_participant_level(data.index.names, participant_level)
    _assert_has_index_levels(data, [participant_level], match_atleast=True)

    # group by all columns except the participant column
    group_cols = list(data.index.names)
    group_cols.remove(participant_level)

    data = data.groupby(group_cols, sort=False).agg(["mean", se])
    is_mean_se_dataframe(data)

    return _MeanSeDataFrame(data)
