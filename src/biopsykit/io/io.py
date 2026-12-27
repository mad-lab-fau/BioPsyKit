"""Module containing different I/O functions to load time log data, subject condition lists, questionnaire data, etc."""

import datetime
import os
import stat
import tempfile
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytz
from nilspodlib import Dataset

from biopsykit.utils._datatype_validation_helper import _assert_file_extension, _assert_has_columns, _assert_is_dtype
from biopsykit.utils._participant_level import (
    DEFAULT_PARTICIPANT_LEVEL,
    LEGACY_PARTICIPANT_LEVEL,
    _resolve_participant_level,
)
from biopsykit.utils._types_internal import path_t
from biopsykit.utils.dataframe_handling import convert_nan
from biopsykit.utils.dtypes import (
    CodebookDataFrame,
    SubjectConditionDataFrame,
    SubjectConditionDict,
    _CodebookDataFrame,
    _SubjectConditionDataFrame,
    is_codebook_dataframe,
    is_subject_condition_dataframe,
    is_subject_condition_dict,
)
from biopsykit.utils.exceptions import ValidationError
from biopsykit.utils.file_handling import is_excel_file
from biopsykit.utils.time import tz

__all__ = [
    "convert_time_log_datetime",
    "load_codebook",
    "load_long_format_csv",
    "load_pandas_dict_excel",
    "load_questionnaire_data",
    "load_subject_condition_list",
    "load_time_log",
    "write_pandas_dict_excel",
    "write_result_dict",
]


def load_long_format_csv(file_path: path_t, index_cols: str | Sequence[str] | None = None) -> pd.DataFrame:
    """Load dataframe stored as long-format from file.

    Parameters
    ----------
    file_path : :class:`~pathlib.Path` or str
        path to file. Must be a csv file
    index_cols : str or list of str, optional
        column name (or list of such) of index columns to be used as MultiIndex in the resulting long-format
        dataframe or ``None`` to use all columns except the last one as index columns.
        Default: ``None``

    Returns
    -------
    :class:`~pandas.DataFrame`
        dataframe in long-format

    """
    # ensure pathlib
    file_path = Path(file_path)
    _assert_file_extension(file_path, expected_extension=[".csv"])

    data = pd.read_csv(file_path)

    if index_cols is None:
        index_cols = list(data.columns)[:-1]
    _assert_has_columns(data, [index_cols])

    return data.set_index(index_cols)


def load_time_log(
    file_path: path_t,
    subject_col: str | None = None,
    condition_col: str | None = None,
    additional_index_cols: str | Sequence[str] | None = None,
    phase_cols: Sequence[str] | dict[str, str] | None = None,
    continuous_time: bool | None = True,
    participant_level: str | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Load time log information from file.

    This function can be used to load a file containing "time logs", i.e.,
    information about start and stop times of recordings or recording phases per subject.

    Parameters
    ----------
    file_path : :class:`~pathlib.Path` or str
        path to time log file. Must either be an Excel or csv file
    subject_col : str, optional
        name of the column containing participant IDs or ``None`` to use the default column name ``participant`` (the
        former default name ``subject`` is still recognized, but deprecated). Default: ``None``
    condition_col : str, optional
        name of column containing condition assignments or ``None`` to use default column name ``condition``.
        According to BioPsyKit's convention, the condition column is expected to have the name ``condition``.
        If the condition column in the file has another name, the column will be renamed in the dataframe
        returned by this function.
    additional_index_cols : str, list of str, optional
        additional index levels to be added to the dataframe.
        Can either be a string or a list strings to indicate column name(s) that should be used as index level(s),
        or ``None`` for no additional index levels. Default: ``None``
    phase_cols : list of str or dict, optional
        list of column names that contain time log information or ``None`` to use all columns.
        If the column names of the time log dataframe should have different names than the columns in the file,
        a dict specifying the mapping (column_name : new_column_name) can be passed. Default: ``None``
    continuous_time: bool, optional
        flag indicating whether phases are continuous, i.e., whether the end of the previous phase is also the
        beginning of the next phase or not. Default: ``True``.
        If ``continuous_time`` is set to ``False``, the start and end columns of all phases must have the
        suffixes "_start" and "_end", respectively
    participant_level : str, optional
        name of the index level with participant IDs in the returned dataframe or ``None`` to use the default name
        ``participant``. If the column in the file is named ``subject``, ``None`` keeps this name (deprecated).
        Default: ``None``
    **kwargs
        Additional parameters that are passed to :func:`pandas.read_csv` or :func:`pandas.read_excel`

    Returns
    -------
    :class:`~pandas.DataFrame`
        dataframe with time log information

    Raises
    ------
    :exc:`~biopsykit.utils.exceptions.FileExtensionError`
        if file format is none of [".xls", ".xlsx", ".csv"]
    :exc:`~biopsykit.utils.exceptions.ValidationError`
        if ``continuous_time`` is ``False``, but "start" and "end" time columns of each phase do not match or
        none of these columns were found in the dataframe

    Examples
    --------
    >>> import biopsykit as bp
    >>> file_path = "./timelog.csv"
    >>> # Example 1:
    >>> # load time log file into a pandas dataframe
    >>> data = bp.io.load_time_log(file_path)
    >>> # Example 2:
    >>> # load time log file into a pandas dataframe and specify the "ID" column
    >>> # (instead of the default "participant" column) in the time log file to be the index of the dataframe
    >>> data = bp.io.load_time_log(file_path, subject_col="ID")
    >>> # Example 3:
    >>> # load time log file into a pandas dataframe and specify the columns "Phase1", "Phase2", and "Phase3"
    >>> # to be used for extracting time information
    >>> data = bp.io.load_time_log(
    >>>     file_path, phase_cols=["Phase1", "Phase2", "Phase3"]
    >>> )
    >>> # Example 4:
    >>> # load time log file into a pandas dataframe and specify the column "ID" as subject column, the column "Group"
    >>> # as condition column, as well as the column "Time" as additional index column.
    >>> data = bp.io.load_time_log(file_path,
    >>>     subject_col="ID",
    >>>     condition_col="Group",
    >>>     additional_index_cols=["Time"],
    >>>     phase_cols=["Phase1", "Phase2", "Phase3"]
    >>> )

    """
    # ensure pathlib
    file_path = Path(file_path)

    _assert_file_extension(file_path, expected_extension=[".xls", ".xlsx", ".csv"])
    # assert times in the excel sheet are imported as strings,
    # not to be automatically converted into datetime objects
    kwargs["dtype"] = str
    data = _load_dataframe(file_path, **kwargs)

    data, index_cols = _sanitize_index_cols(data, subject_col, condition_col, additional_index_cols, participant_level)
    data = _apply_index_cols(data, index_cols=index_cols)
    data = _apply_phase_cols(data, phase_cols=phase_cols)
    data.columns.name = "phase"

    if not continuous_time:
        data = _parse_time_log_not_continuous(data, index_cols)

    for val in data.to_numpy().flatten():
        if pd.isna(val):
            continue
        _assert_is_dtype(val, str)

    return data


def convert_time_log_datetime(
    time_log: pd.DataFrame,
    dataset: Dataset | None = None,
    df: pd.DataFrame | None = None,
    date: str | datetime.datetime | None = None,
    timezone: str | datetime.tzinfo | None = None,
) -> pd.DataFrame:
    """Convert the time log information into datetime objects.

    This function converts time log information (containing only time, but no date) into datetime objects, thus, adds
    the `start date` of the recording. To specify the recording date, either a NilsPod
    :class:`~nilspodlib.dataset.Dataset` or a pandas dataframe with a :class:`~pandas.DatetimeIndex` must be supplied
    from which the recording date can be extracted. As an alternative, the date can be specified explicitly via
    ``date`` parameter.

    Parameters
    ----------
    time_log : :class:`~pandas.DataFrame`
        pandas dataframe with time log information
    dataset : :class:`~nilspodlib.dataset.Dataset`, optional
        NilsPod Dataset object extract time and date information. Default: ``None``
    df : :class:`~pandas.DataFrame`, optional
        dataframe with :class:`~pandas.DatetimeIndex` to extract time and date information. Default: ``None``
    date : str or datetime, optional
        datetime object or date string used to convert time log information into datetime. If ``date`` is a string,
        it must be supplied in a common date format, e.g. "dd.mm.yyyy" or "dd/mm/yyyy".
        Default: ``None``
    timezone : str or :class:`datetime.tzinfo`, optional
        timezone of the acquired data to convert, either as string of as tzinfo object. Default: "Europe/Berlin"

    Returns
    -------
    :class:`~pandas.DataFrame`
        time log dataframe with datetime objects

    Raises
    ------
    ValueError
        if none of ``dataset``, ``df`` and ``date`` are supplied as argument,
        or if index of ``df`` is not a :class:`~pandas.DatetimeIndex`

    """
    if dataset is None and date is None and df is None:
        raise ValueError("Either `dataset`, `df` or `date` must be supplied as argument to retrieve date information!")

    date = _extract_date(dataset, df, date)

    if timezone is None:
        timezone = tz
    if isinstance(timezone, str):
        timezone = pytz.timezone(timezone)

    if isinstance(time_log.to_numpy().flatten()[0], str):
        # convert time strings into datetime.time object
        time_log = time_log.map(pd.to_datetime)
        time_log = time_log.map(lambda val: val.time())

    time_log = time_log.map(lambda x: timezone.localize(datetime.datetime.combine(date, x)))
    return time_log


def load_atimelogger_file(
    file_path: path_t, timezone: datetime.tzinfo | str | None = None, handle_multiple: str = "raise"
) -> pd.DataFrame:
    """Load time log file exported from the aTimeLogger app.

    The resulting dataframe will have one row and start and end times of the single phases as columns.

    Parameters
    ----------
    file_path : :class:`~pathlib.Path` or str
        path to time log file. Must a csv file
    timezone : str or :class:`datetime.tzinfo`, optional
        timezone of the time logs, either as string or as `tzinfo` object.
        Default: 'Europe/Berlin'

    Returns
    -------
    :class:`~pandas.DataFrame`
        time log dataframe

    See Also
    --------
    :func:`~biopsykit.utils.io.convert_time_log_datetime`
        convert timelog dataframe into dictionary
    `aTimeLogger app <https://play.google.com/store/apps/details?id=com.aloggers.atimeloggerapp>`_

    """
    # ensure pathlib
    file_path = Path(file_path)
    _assert_file_extension(file_path, expected_extension=[".csv"])

    if timezone is None:
        timezone = tz

    timelog = pd.read_csv(file_path)
    # find out if file is german or english and get the right column names
    if "Aktivitätstyp" in timelog.columns:
        phase_col = "Aktivitätstyp"
        time_cols = ["Von", "Bis"]
    elif "Activity type" in timelog.columns:
        phase_col = "Activity type"
        time_cols = ["From", "To"]
    else:
        phase_col = "phase"
        time_cols = ["start", "end"]

    timelog = timelog.set_index(phase_col)
    timelog = timelog[time_cols]

    timelog = timelog.rename(columns={time_cols[0]: "start", time_cols[1]: "end"})
    timelog.index.name = "phase"
    timelog.columns.name = "start_end"

    if timelog.index.duplicated().any():
        if handle_multiple == "raise":
            raise ValueError("Duplicate indices found in the time log file.")
        if handle_multiple == "fix":
            duplicate_counter = timelog.groupby(timelog.index).cumcount()
            timelog.index = pd.MultiIndex.from_arrays([timelog.index, duplicate_counter], names=["phase", "trial"])

    probe_timelog = timelog.iloc[0, 0]
    dayfirst = "/" in probe_timelog
    timelog = timelog.apply(lambda ts, d=dayfirst: pd.to_datetime(ts, dayfirst=d), axis=1).map(
        lambda val: val.tz_localize(timezone)
    )

    timelog = pd.DataFrame(timelog.T.unstack(), columns=["time"])
    timelog = timelog.reindex(["start", "end"], level="start_end")
    timelog = timelog.T
    return timelog


def convert_time_log_dict(
    timelog: pd.DataFrame | pd.Series, time_format: Literal["str", "time"] | None = "time"
) -> dict[str, tuple[str | datetime.time]]:
    """Convert time log into dictionary.

    The resulting dictionary will have the phase names as keys and a tuple with start and end times as values.

    Parameters
    ----------
    timelog : :class:`~pandas.DataFrame` or :class:`~pandas.Series`
        dataframe or series containing timelog information
    time_format : "str" or "time", optional
        "str" to convert entries in dictionary to string, "time" to keep them as :class:`~datetime.time` objects.
        Default: "time"

    Returns
    -------
    dict
        dictionary with start and end times of each phase

    See Also
    --------
    :func:`biopsykit.utils.data_processing.split_data`
        split data based on time intervals

    """
    timelog = timelog.T.unstack()["time"]
    # assert correct order
    timelog = timelog[["start", "end"]]
    timelog_dict = timelog.to_dict(orient="index")
    timelog_dict = {key: tuple(v.time() for v in val.values()) for key, val in timelog_dict.items()}
    if time_format == "str":
        timelog_dict = {key: tuple(map(str, val)) for key, val in timelog_dict.items()}
    return timelog_dict


def load_subject_condition_list(
    file_path: path_t,
    subject_col: str | None = None,
    condition_col: str | None = None,
    return_dict: bool | None = False,
    participant_level: str | None = None,
    **kwargs,
) -> SubjectConditionDataFrame | SubjectConditionDict:
    """Load subject condition assignment from file.

    This function can be used to load a file that contains the assignment of subject IDs to study conditions.
    It will return a dataframe or a dictionary that complies with BioPsyKit's naming convention, i.e.,
    the participant ID index will be named ``participant`` (configurable via ``participant_level``) and the condition
    column will be named ``condition``.

    Parameters
    ----------
    file_path : :class:`~pathlib.Path` or str
        path to time log file. Must either be an Excel or csv file
    subject_col : str, optional
        name of the column containing participant IDs or ``None`` to use the default column name ``participant`` (the
        former default name ``subject`` is still recognized, but deprecated). Default: ``None``
    condition_col : str, optional
        name of column containing condition assignments or ``None`` to use default column name ``condition``.
        According to BioPsyKit's convention, the condition column is expected to have the name ``condition``.
        If the condition column in the file has another name, the column will be renamed in the dataframe
        returned by this function.
    return_dict : bool, optional
        whether to return a dict with subject IDs per condition (``True``) or a dataframe (``False``).
        Default: ``False``
    participant_level : str, optional
        name of the index level with participant IDs in the returned dataframe or ``None`` to use the default name
        ``participant``. If the column in the file is named ``subject``, ``None`` keeps this name (deprecated).
        Default: ``None``
    **kwargs
        Additional parameters that are passed tos :func:`pandas.read_csv` or :func:`pandas.read_excel`

    Returns
    -------
    :class:`~biopsykit.utils.dtypes.SubjectConditionDataFrame` or
    :class:`~biopsykit.utils.dtypes.SubjectConditionDict`
        a standardized pandas dataframe with subject IDs and condition assignments (if ``return_dict`` is ``False``) or
        a standardized dict with subject IDs per group (if ``return_dict`` is ``True``)

    Raises
    ------
    :exc:`~biopsykit.utils.exceptions.FileExtensionError`
        if file is not a csv or Excel file
    :exc:`~biopsykit.utils.exceptions.ValidationError`
        if result is not a :class:`~biopsykit.utils.dtypes.SubjectConditionDataFrame` or a
        :class:`~biopsykit.utils.dtypes.SubjectConditionDict`

    """
    # ensure pathlib
    file_path = Path(file_path)
    _assert_file_extension(file_path, expected_extension=[".xls", ".xlsx", ".csv"])

    data = _load_dataframe(file_path, **kwargs)

    subject_col, participant_level = _resolve_participant_col(data, subject_col, participant_level)

    if condition_col is None:
        condition_col = "condition"

    _assert_has_columns(data, [[subject_col, condition_col]])

    data = data.rename(columns={subject_col: participant_level})

    if condition_col != "condition":
        # rename column
        condition_col = {condition_col: "condition"}
        data = data.rename(columns=condition_col)
        condition_col = "condition"
    data = data.set_index(participant_level)

    if return_dict:
        data = data.groupby(condition_col).groups
        is_subject_condition_dict(data)
        return data
    is_subject_condition_dataframe(data, participant_level=participant_level)
    return _SubjectConditionDataFrame(data)


def load_questionnaire_data(
    file_path: path_t,
    subject_col: str | None = None,
    condition_col: str | None = None,
    additional_index_cols: str | Sequence[str] | None = None,
    replace_missing_vals: bool | None = True,
    remove_nan_rows: bool | None = True,
    sheet_name: str | int | None = 0,
    participant_level: str | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Load questionnaire data from file.

    The resulting dataframe will comply with BioPsyKit's naming conventions, i.e., the participant ID index
    will be named ``participant`` (configurable via ``participant_level``) and a potential condition index will be named
    ``condition``.

    Parameters
    ----------
    file_path : :class:`~pathlib.Path` or str
        path to time log file. Must either be an Excel or csv file
    subject_col : str, optional
        name of the column containing participant IDs or ``None`` to use the default column name ``participant`` (the
        former default name ``subject`` is still recognized, but deprecated). Default: ``None``
    condition_col : str, optional
        name of column containing condition assignments or ``None`` to use default column name ``condition``.
        According to BioPsyKit's convention, the condition column is expected to have the name ``condition``.
        If the condition column in the file has another name, the column will be renamed in the dataframe
        returned by this function.
    additional_index_cols : str, list of str, optional
        additional index levels to be added to the dataframe.
        Can either be a string or a list strings to indicate column name(s) that should be used as index level(s),
        or ``None`` for no additional index levels. Default: ``None``
    replace_missing_vals : bool, optional
        ``True`` to replace encoded "missing values" from software like SPSS (e.g. -77, -99, or -66)
        to "actual" missing values (NaN).
        Default: ``True``
    remove_nan_rows : bool, optional
        ``True`` to remove rows that only contain NaN values (except the index cols), ``False`` to keep NaN rows.
        Default: ``True``
    sheet_name : str or int, optional
        sheet_name identifier (str) or sheet_name index (int) if file is an Excel file.
        Default: 0 (i.e. first sheet in Excel file)
    participant_level : str, optional
        name of the index level with participant IDs in the returned dataframe or ``None`` to use the default name
        ``participant``. If the column in the file is named ``subject``, ``None`` keeps this name (deprecated).
        Default: ``None``

    Returns
    -------
    :class:`~pandas.DataFrame`
        dataframe with imported questionnaire data

    Raises
    ------
    :class:`~biopsykit.utils.exceptions.FileExtensionError`
        if file format is none of [".xls", ".xlsx", ".csv"]

    """
    # ensure pathlib
    file_path = Path(file_path)

    _assert_file_extension(file_path, expected_extension=[".xls", ".xlsx", ".csv"])
    if file_path.suffix != ".csv":
        kwargs["sheet_name"] = sheet_name
    data = _load_dataframe(file_path, **kwargs)
    data, index_cols = _sanitize_index_cols(data, subject_col, condition_col, additional_index_cols, participant_level)
    data = _apply_index_cols(data, index_cols=index_cols)

    if replace_missing_vals:
        data = convert_nan(data)
    if remove_nan_rows:
        data = data.dropna(how="all")
    return data


def load_codebook(file_path: path_t, **kwargs) -> CodebookDataFrame:
    """Load codebook from file.

    A codebook is used to convert numerical values from a dataframe (e.g., from questionnaire data)
    to categorical values.


    Parameters
    ----------
    file_path : :class:`~pathlib.Path` or str
        file path to codebook
    **kwargs
        additional arguments to pass to :func:`pandas.read_csv` or :func:`pandas.read_excel`


    Returns
    -------
    :class:`~pandas.DataFrame`
        :obj:`~biopsykit.utils.dtypes.CodebookDataFrame`, a dataframe in a standardized format


    See Also
    --------
    :func:`~biopsykit.utils.dataframe_handling.apply_codebook`
        apply codebook to data

    """
    # ensure pathlib
    file_path = Path(file_path)

    _assert_file_extension(file_path, expected_extension=[".xls", ".xlsx", ".csv"])
    if file_path.suffix in [".xls", ".xlsx"]:
        data = pd.read_excel(file_path, **kwargs)
    else:
        data = pd.read_csv(file_path, **kwargs)

    _assert_has_columns(data, [["variable"]])
    data = data.set_index("variable")
    data.columns = data.columns.astype(int)
    is_codebook_dataframe(data)

    return _CodebookDataFrame(data)


# def load_stroop_inquisit_data(folder_path: path_t, cols: Optional[Sequence[str]] = None) -> Dict[str, pd.DataFrame]:
#     """Load Inquisit data collected during "Stroop Test".
#
#     Stroop Test reusults (mean response time, number of correct answers, etc.)
#     are exported per Stroop phase and are stored in a common folder. This function loads all exported `.iqdat` files,
#     transforms them into dataframes and combines them into a dictionary.
#
#     Parameters
#     ----------
#     folder_path : :any:`pathlib.Path` or str
#         path to the folder in which the Stroop test export files are stored
#     cols : list of str, optional
#         names of columns which should be imported and added to the dictionary
#
#     Returns
#     -------
#     dict
#         dictionary with Stroop Test parameters per Stroop Phase
#
#     """
#     dict_stroop = {}
#     # ensure pathlib
#     folder_path = Path(folder_path)
#     # look for all Inquisit files in the folder
#     dataset_list = list(sorted(folder_path.glob("*.iqdat")))
#     subject = ""
#     # iterate through data
#     for data_path in dataset_list:
#         df_stroop = pd.read_csv(data_path, sep="\t")
#         if subject != df_stroop["subject"][0]:
#             dict_stroop = {}
#         # set subject, stroop phase
#         subject = df_stroop["subject"][0]
#         subphase = "Stroop{}".format(str(df_stroop["sessionid"][0])[-1])
#         df_mean = df_stroop.mean(axis=0).to_frame().T
#
#         if cols:
#             dict_stroop[subphase] = df_mean[cols]
#         else:
#             dict_stroop[subphase] = df_mean
#
#     return dict_stroop


def load_pandas_dict_excel(
    file_path: path_t, index_col: str | None = "time", timezone: str | datetime.tzinfo | None = None
) -> dict[str, pd.DataFrame]:
    """Load Excel file containing pandas dataframes with time series data of one subject.

    Parameters
    ----------
    file_path : :class:`~pathlib.Path` or str
        path to file
    index_col : str, optional
        name of index columns of dataframe or ``None`` if no index column is present. Default: "time"
    timezone : str or :class:`datetime.tzinfo`, optional
        timezone of the acquired data for localization (since Excel does not support localized timestamps),
        either as string of as tzinfo object.
        Default: "Europe/Berlin"

    Returns
    -------
    dict
        dictionary with multiple pandas dataframes

    Raises
    ------
    :class:`~biopsykit.utils.exceptions.FileExtensionError`
        if file is no Excel file (".xls" or ".xlsx")

    See Also
    --------
    write_pandas_dict_excel : Write dictionary with dataframes to file

    """
    # ensure pathlib
    file_path = Path(file_path)
    _assert_file_extension(file_path, (".xls", ".xlsx"))

    # assure that the file is an Excel file
    is_excel_file(file_path)

    dict_df: dict[str, pd.DataFrame] = pd.read_excel(file_path, index_col=index_col, sheet_name=None)

    # (re-)localize each sheet since Excel does not support timezone-aware dates (if index is DatetimeIndex)
    for key, val in dict_df.items():
        if isinstance(val.index, pd.DatetimeIndex):
            dict_df[key] = val.tz_localize(timezone)
    return dict_df


def _target_file_mode(file_path: Path) -> int:
    """Return the permission bits to apply to a replaced or newly created output file on POSIX."""
    if file_path.exists():
        return stat.S_IMODE(file_path.stat().st_mode)
    proc_status = Path("/proc/self/status")
    if proc_status.is_file():
        for line in proc_status.read_text(encoding="utf-8").splitlines():
            if line.startswith("Umask:"):
                return 0o666 & ~int(line.split(":", 1)[1].strip(), 8)
    current_umask = os.umask(0o077)
    os.umask(current_umask)
    return 0o666 & ~current_umask


@contextmanager
def _safe_excel_writer(file_path: path_t):
    """Open an ``xlsxwriter`` workbook via a temporary file and clean up on failure."""
    file_path = Path(file_path)
    fd, tmp_name = tempfile.mkstemp(dir=file_path.parent, prefix=".biopsykit_", suffix=".xlsx")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with pd.ExcelWriter(tmp_path, engine="xlsxwriter") as writer:  # pylint:disable=abstract-class-instantiated
            yield writer
        if os.name == "posix":
            tmp_path.chmod(_target_file_mode(file_path))
        tmp_path.replace(file_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def write_pandas_dict_excel(
    data_dict: dict[str, pd.DataFrame],
    file_path: path_t,
    index_col: bool | None = True,
):
    """Write a dictionary with pandas dataframes to an Excel file.

    Parameters
    ----------
    data_dict : dict
        dictionary with pandas dataframes
    file_path : :class:`~pathlib.Path` or str
        path to exported Excel file. Must end with ``.xlsx``
    index_col : bool, optional
        ``True`` to include dataframe index in Excel export, ``False`` otherwise. Default: ``True``

    Raises
    ------
    :exc:`~biopsykit.utils.exceptions.FileExtensionError`
        if ``file_path`` does not have the ``.xlsx`` extension

    """
    # ensure pathlib
    file_path = Path(file_path)
    _assert_file_extension(file_path, ".xlsx")

    prepared_sheets = {
        # un-localize DateTimeIndex because Excel doesn't support timezone-aware dates
        key: val.tz_localize(None) if isinstance(val.index, pd.DatetimeIndex) else val
        for key, val in data_dict.items()
    }

    with _safe_excel_writer(file_path) as writer:
        for key, val in prepared_sheets.items():
            val.to_excel(writer, sheet_name=key, index=index_col)


def write_result_dict(
    result_dict: dict[str, pd.DataFrame],
    file_path: path_t,
    index_name: str | None = DEFAULT_PARTICIPANT_LEVEL,
):
    """Write dictionary with processing results (e.g. HR, HRV, RSA) to csv or Excel file.

    The keys in the dictionary should be the subject IDs (or any other identifier),
    the values should be :class:`~pandas.DataFrame`. The index level(s) of the exported dataframe can be specified
    by the ``index_col`` parameter.

    The dictionary will be concatenated to one large dataframe which will then be saved as csv or ``.xlsx`` file.

    Parameters
    ----------
    result_dict : dict
        Dictionary containing processing results for all subjects. The keys in the dictionary should be the Subject IDs
        (or any other identifier), the values should be pandas dataframes
    file_path : :class:`~pathlib.Path`, str
        path to file. Must end with ``.csv`` or ``.xlsx``
    index_name : str, optional
        name of the index resulting from concatenting dataframes. Default: ``participant``

    Raises
    ------
    :exc:`~biopsykit.utils.exceptions.FileExtensionError`
        if ``file_path`` is not a ``.csv`` or ``.xlsx`` file

    Examples
    --------
    >>>
    >>> from biopsykit.io import write_result_dict
    >>>
    >>> file_path = "./param_results.csv"
    >>>
    >>> dict_param_output = {
    >>> 'S01' : pd.DataFrame(), # e.g., dataframe from mist_param_subphases,
    >>> 'S02' : pd.DataFrame(),
    >>> # ...
    >>> }
    >>>
    >>> write_result_dict(dict_param_output, file_path=file_path, index_name="participant")

    """
    # ensure pathlib
    file_path = Path(file_path)
    _assert_file_extension(file_path, [".csv", ".xlsx"])
    df_result_concat = pd.concat(result_dict, names=[index_name])
    if file_path.suffix == ".csv":
        df_result_concat.to_csv(file_path)
    else:
        with _safe_excel_writer(file_path) as writer:
            df_result_concat.to_excel(writer)


def _extract_date(dataset: Dataset, df: pd.DataFrame, date: str | datetime.datetime) -> datetime.datetime:
    if dataset is not None:
        date = dataset.info.utc_datetime_start.date()
    if df is not None:
        if isinstance(df.index, pd.DatetimeIndex):
            date = df.index.normalize().unique()[0]
            date = date.to_pydatetime()
        else:
            raise ValueError("'df' must have a DatetimeIndex!")
    if isinstance(date, str):
        # ensure datetime
        date = pd.to_datetime(date)
        date = date.date()

    return date


def _resolve_participant_col(
    data: pd.DataFrame, subject_col: str | None, participant_level: str | None
) -> tuple[str, str]:
    """Return the column with participant IDs and the name of the resulting index level.

    The index level is named ``participant`` unless specified otherwise. Only the former default name ``subject`` is
    kept (deprecated), so that existing code continues to work with files that have a ``subject`` column.
    """
    if participant_level is not None:
        if subject_col is None:
            # a file column that already has the requested name takes precedence over the default names
            subject_col = next(
                (
                    col
                    for col in [participant_level, DEFAULT_PARTICIPANT_LEVEL, LEGACY_PARTICIPANT_LEVEL]
                    if col in data.columns
                ),
                DEFAULT_PARTICIPANT_LEVEL,
            )
    elif subject_col in [None, LEGACY_PARTICIPANT_LEVEL]:
        names = data.columns if subject_col is None else [subject_col]
        subject_col = participant_level = _resolve_participant_level(names)
    else:
        participant_level = DEFAULT_PARTICIPANT_LEVEL
    _assert_is_dtype(subject_col, str)
    _assert_has_columns(data, [[subject_col]])
    return subject_col, participant_level


def _sanitize_index_cols(
    data: pd.DataFrame,
    subject_col: str,
    condition_col: str | None,
    additional_index_cols: str | Sequence[str] | None,
    participant_level: str | None = None,
) -> tuple[pd.DataFrame, Sequence[str]]:
    subject_col, participant_level = _resolve_participant_col(data, subject_col, participant_level)
    data = data.rename(columns={subject_col: participant_level})
    index_cols = [participant_level]

    if condition_col is not None:
        _assert_is_dtype(condition_col, str)
        _assert_has_columns(data, [[condition_col]])
        data = data.rename(columns={condition_col: "condition"})
        condition_col = "condition"
        index_cols.append(condition_col)
    elif "condition" in data.columns:
        index_cols.append("condition")

    if additional_index_cols is None:
        additional_index_cols = []
    if isinstance(additional_index_cols, str):
        additional_index_cols = [additional_index_cols]

    index_cols = index_cols + additional_index_cols
    return data, index_cols


def _load_dataframe(file_path, **kwargs):
    if file_path.suffix in [".csv"]:
        return pd.read_csv(file_path, **kwargs)
    return pd.read_excel(file_path, **kwargs)


def _apply_index_cols(
    data: pd.DataFrame, index_cols: str | Sequence[str] | dict[str, str] | None = None
) -> pd.DataFrame:
    new_index_cols = None
    if isinstance(index_cols, str):
        index_cols = [index_cols]
    elif isinstance(index_cols, dict):
        new_index_cols = list(index_cols.values())
        index_cols = list(index_cols.keys())

    if index_cols is not None:
        _assert_has_columns(data, [index_cols])
        data = data.set_index(index_cols)

    if new_index_cols is not None:
        data.index = data.index.set_names(new_index_cols)

    return data


def _apply_phase_cols(data: pd.DataFrame, phase_cols: dict[str, Sequence[str]] | Sequence[str]) -> pd.DataFrame:
    new_phase_cols = None
    if isinstance(phase_cols, dict):
        new_phase_cols = phase_cols
        phase_cols = list(phase_cols.keys())

    if phase_cols:
        _assert_has_columns(data, [phase_cols])
        data = data.loc[:, phase_cols]
    if new_phase_cols:
        data = data.rename(columns=new_phase_cols)

    return data


def _parse_time_log_not_continuous(
    data: pd.DataFrame, index_cols: str | Sequence[str] | dict[str, str]
) -> pd.DataFrame:
    start_cols = np.squeeze(data.columns.str.extract(r"(\w+)_start").dropna().values)
    end_cols = np.squeeze(data.columns.str.extract(r"(\w+)_end").dropna().values)
    if start_cols.size == 0:
        raise ValidationError(
            "No 'start' and 'end' columns were found. "
            "Make sure that each phase has columns with 'start' and 'end' suffixes!"
        )
    if not np.array_equal(start_cols, end_cols):
        raise ValidationError("Not all phases have 'start' and 'end' columns!")

    if index_cols is None:
        index_cols = [s for s in ["participant", "subject", "condition"] if s in data.columns]
        data = data.set_index(index_cols)
    if isinstance(index_cols, dict):
        index_cols = data.index.names

    data = pd.wide_to_long(
        data.reset_index(),
        stubnames=start_cols,
        i=index_cols,
        j="time",
        sep="_",
        suffix="(start|end)",
    )

    # ensure that "start" is always before "end"
    data = data.reindex(["start", "end"], level=-1)
    # unstack start|end level
    data = data.unstack()
    # set name of outer index level
    data.columns = data.columns.set_names("phase", level=0)

    return data
