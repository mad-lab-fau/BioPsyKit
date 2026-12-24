"""I/O functions for files related to ECG processing."""

import contextlib
import re
import warnings
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from biopsykit.utils._datatype_validation_helper import _assert_file_extension, _assert_is_dir
from biopsykit.utils._types_internal import path_t
from biopsykit.utils.dtypes import (
    HEART_RATE_DATAFRAME_COLUMNS,
    LEGACY_HEART_RATE_COLUMN,
    HeartRatePhaseDict,
    HeartRateSubjectDataDict,
    is_hr_phase_dict,
    is_r_peak_result_dataframe,
)
from biopsykit.utils.file_handling import _glob_files, get_subject_dirs, is_excel_file
from biopsykit.utils.time import tz

__all__ = [
    "load_hr_phase_dict",
    "load_hr_phase_dict_csv",
    "load_hr_phase_dict_folder",
    "load_rpeak_phase_dict",
    "write_hr_phase_dict",
    "write_hr_phase_dict_csv",
    "write_rpeak_phase_dict",
]

_LEGACY_HR_WARNING = (
    f"The heart rate file(s) use the legacy column '{LEGACY_HEART_RATE_COLUMN}'. It was renamed to "
    f"'{HEART_RATE_DATAFRAME_COLUMNS[0]}' (beats per minute) when loading; the values are unchanged. Legacy support "
    "will be removed in a future version. Re-export the data with `write_hr_phase_dict()` or convert the files with "
    "`biopsykit.utils.legacy_helper.legacy_convert_hr_phase_dict()`."
)


def _rename_legacy_hr_columns(dict_hr: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], bool]:
    """Rename the legacy column ``Heart_Rate`` to ``heart_rate_bpm`` in all dataframes of a dict (no warning).

    Returns the renamed dict (the input dataframes are not modified) and whether any dataframe was converted.
    """
    renamed = {}
    converted = False
    for key, df in dict_hr.items():
        if LEGACY_HEART_RATE_COLUMN in df.columns and HEART_RATE_DATAFRAME_COLUMNS[0] in df.columns:
            raise ValueError(
                f"Ambiguous heart rate columns in '{key}': found both the legacy column '{LEGACY_HEART_RATE_COLUMN}' "
                f"and '{HEART_RATE_DATAFRAME_COLUMNS[0]}'. Remove one of them."
            )
        if LEGACY_HEART_RATE_COLUMN in df.columns:
            df = df.rename(columns={LEGACY_HEART_RATE_COLUMN: HEART_RATE_DATAFRAME_COLUMNS[0]})  # noqa: PLW2901
            converted = True
        renamed[key] = df
    return renamed, converted


def _read_hr_phase_dict(file_path: path_t, assert_format: bool) -> tuple[HeartRatePhaseDict, bool]:
    """Read an Excel file into a ``HeartRatePhaseDict`` and report whether legacy columns were converted."""
    # ensure pathlib
    file_path = Path(file_path)
    _assert_file_extension(file_path, (".xls", ".xlsx"))

    # assure that the file is an Excel file
    is_excel_file(file_path)

    dict_hr: HeartRatePhaseDict = pd.read_excel(file_path, index_col="time", sheet_name=None)
    dict_hr, legacy = _rename_legacy_hr_columns(dict_hr)
    if assert_format:
        # assert that the dictionary is in the correct format
        is_hr_phase_dict(dict_hr)

    # (re-)localize each sheet since Excel does not support timezone-aware dates
    dict_hr = {k: v.tz_localize(tz) for k, v in dict_hr.items()}
    return dict_hr, legacy


def load_hr_phase_dict(file_path: path_t, assert_format: bool | None = True) -> HeartRatePhaseDict:
    """Load Excel file containing time series heart rate data of one subject.

    The returned dictionary will be a :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict`,
    i.e., a dict with heart rate data from one subject split into phases (as exported by :func:`write_hr_phase_dict`
    or :func:`write_hr_phase_dict_csv`).

    Parameters
    ----------
    file_path : :class:`~pathlib.Path` or str
        path to file
    assert_format : bool, optional
        whether to check if the imported dict is in the right format or not

    Returns
    -------
    :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict`
        Dict with heart rate data split into phases

    Raises
    ------
    :exc:`~biopsykit.utils.exceptions.ValidationError`
        if file in ``file_path`` is not a :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict`
        (if ``assert_format`` is ``True``)
    :exc:`~biopsykit.utils.exceptions.FileExtensionError`
        if file is no Excel file (`.xls` or `.xlsx`)

    Warns
    -----
    FutureWarning
        if the file uses the legacy column ``Heart_Rate``. The column is renamed to ``heart_rate_bpm`` while
        loading (values unchanged)

    See Also
    --------
    ~biopsykit.utils.dtypes.HeartRatePhaseDict : Dictionary format
    write_hr_phase_dict : Write :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict` to file
    ~biopsykit.utils.legacy_helper.legacy_convert_hr_phase_dict : Convert legacy files permanently

    """
    dict_hr, legacy = _read_hr_phase_dict(file_path, assert_format)
    if legacy:
        warnings.warn(_LEGACY_HR_WARNING, FutureWarning, stacklevel=2)
    return dict_hr


def load_hr_phase_dict_folder(
    base_path: path_t, filename_pattern: str, subfolder_pattern: str | None = None
) -> HeartRateSubjectDataDict:
    r"""Load a folder with multiple ``HeartRatePhaseDict`` and concatenate them  into a ``HeartRateSubjectDataDict``.

    This functions looks for all files that match the ``file_pattern`` in the folder specified by ``base_path``
    and loads the files that are all expected to be :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict`.

    Subject IDs are extracted from the file name. Hence, ``file_pattern`` needs to be a regex
    including a capture group, e.g. "ecg_results_(\\w+).xlsx".

    Alternatively, if the files are stored in subfolders, the name pattern of these subfolders can be specified by
    ``subject_folder_pattern``. Then, it is expected that the subfolder names correspond to the subject IDs.

    The returned dictionary will be a :obj:`~biopsykit.utils.dtypes.HeartRateSubjectDataDict`
    with the following format:

    { ``subject_id`` : :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict` }


    Parameters
    ----------
    base_path : :class: `~pathlib.Path` or str
        path to top-level folder containing all subject folders
    filename_pattern : str
        filename pattern of exported :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict`.
        Must be a regex string with capture group to extract subject IDs, or a regular regex string
        (without capture group) if ``subfolder_pattern`` is specified
    subfolder_pattern : str, optional
        subfolder name pattern if files are stored in subfolders.
        Then, ``filename_pattern`` does **not** need to be a regex with a capture group because it is assumed that
        the names of the subfolders correspond to the subject IDs.

    Returns
    -------
    :obj:`~biopsykit.utils.dtypes.HeartRateSubjectDataDict`
        :obj:`~biopsykit.utils.dtypes.HeartRateSubjectDataDict`, i.e., a dictionary with
        :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict` of multiple subjects

    Raises
    ------
    :exc:`~biopsykit.utils.exceptions.ValidationError`
        if any file that matches ``filename_pattern`` is not a
        :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict`
    :exc:`FileNotFoundError`
        if no files match ``filename_pattern`` or no subfolders match ``subfolder_pattern``

    Warns
    -----
    FutureWarning
        if any file uses the legacy column ``Heart_Rate`` (one warning per call). The column is renamed to
        ``heart_rate_bpm`` while loading (values unchanged)

    See Also
    --------
    ~biopsykit.utils.file_handling.get_subject_dirs : Filter for subject subfolders in a given folder
    load_hr_phase_dict : Load :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict` for one subject

    Examples
    --------
    >>> from biopsykit.io.ecg import load_hr_phase_dict_folder
    >>> base_path = "./ecg_results/"
    >>> # Option 1: all files are stored in `base_path`, subject IDs are extracted from the file names
    >>> dict_hr_subjects = load_hr_phase_dict_folder(
    >>>                         base_path,
    >>>                         filename_pattern=r"ecg_result_(\\w+).xlsx")
    >>> print(dict_hr_subjects)
    {
         'Vp01': {}, # one single HeartRatePhaseDict
         'Vp02': {},
         # ...
    }
    >>> # Option 2: files are stored in subfolders, the name of the subfolders is the corresponding subject ID
    >>> dict_hr_subjects = load_hr_phase_dict_folder(
    >>>                         base_path,
    >>>                         filename_pattern=r"ecg_result*.xlsx",
    >>>                         subfolder_pattern="Vp*")
    >>> print(dict_hr_subjects)
    {
         'Vp01': {}, # one single HeartRatePhaseDict
         'Vp02': {},
         # ...
    }

    """
    # ensure pathlib
    base_path = Path(base_path)

    dict_hr_subjects = {}
    legacy = False
    if subfolder_pattern is None:
        file_list = _glob_files(base_path, "*")
        file_list = [f for f in file_list if re.search(filename_pattern, f.name)]
        if len(file_list) == 0:
            raise FileNotFoundError(f"No files matching the pattern '{filename_pattern}' found in {base_path}.")
        for file in file_list:
            subject_id = re.findall(filename_pattern, file.name)[0]
            dict_hr_subjects[subject_id], file_legacy = _read_hr_phase_dict(file, assert_format=True)
            legacy = legacy or file_legacy
    else:
        subject_dirs = get_subject_dirs(base_path, subfolder_pattern)

        for subject_dir in subject_dirs:
            subject_id = subject_dir.name
            hr_phase_dict, subject_legacy = _load_hr_phase_dict_single_subject(subject_dir, filename_pattern)
            legacy = legacy or subject_legacy
            if hr_phase_dict is None:
                continue
            dict_hr_subjects[subject_id] = hr_phase_dict
    if legacy:
        warnings.warn(_LEGACY_HR_WARNING, FutureWarning, stacklevel=2)
    return dict_hr_subjects


def _load_hr_phase_dict_single_subject(
    subject_dir: Path, filename_pattern: str
) -> tuple[HeartRatePhaseDict | None, bool]:
    subject_id = subject_dir.name
    # first try to search for files with glob (assuming that a regex string without capture group was passed),
    # then try to search via regex search (assuming that a regex string with capture group was passed,
    # which should actually not be done if subfolder_pattern is passed)
    file_list = _glob_files(subject_dir, filename_pattern)
    if len(file_list) == 0:
        file_list = _glob_files(subject_dir, "*")
        # then extract the ones that match
        file_list = [f for f in file_list if re.search(filename_pattern, f.name)]

    if len(file_list) == 1:
        return _read_hr_phase_dict(file_list[0], assert_format=True)
    if len(file_list) > 1:
        warnings.warn(
            f'More than one file matching file pattern "{filename_pattern}" found in folder {subject_dir}. '
            "Trying to merge these files into one HeartRatePhaseDict"
        )
        dict_hr = {}
        legacy = False
        for file in file_list:
            file_dict, file_legacy = _read_hr_phase_dict(file, assert_format=True)
            dict_hr.update(file_dict)
            legacy = legacy or file_legacy
        return dict_hr, legacy

    print(f"No Heart Rate data for subject {subject_id}")
    return None, False


def write_hr_phase_dict(hr_phase_dict: HeartRatePhaseDict, file_path: path_t):
    """Write :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict` to an Excel file.

    The :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict` is a dictionary with heart rate time
    series data split into phases.

    Each of the phases in the dictionary will be a separate sheet in the Excel file.

    Parameters
    ----------
    hr_phase_dict : :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict`
        a :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict` containing pandas dataframes
        with heart rate data
    file_path : :class:`~pathlib.Path` or str
        path to export file

    See Also
    --------
    ~biopsykit.utils.dtypes.HeartRatePhaseDict : Dictionary format
    load_hr_phase_dict : Load :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict` written to file
    ~biopsykit.io.write_pandas_dict_excel : Write dictionary with pandas dataframes to Excel file

    """
    from biopsykit.io import write_pandas_dict_excel  # noqa: PLC0415

    # assert that file path is an Excel file
    is_excel_file(file_path)

    # assert that dict is in the right format
    is_hr_phase_dict(hr_phase_dict)
    write_pandas_dict_excel(hr_phase_dict, file_path)


def write_hr_phase_dict_csv(hr_phase_dict: HeartRatePhaseDict, folder_path: path_t, file_pattern: path_t):
    """Write :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict` to a series of csv files.

    The :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict` is a dictionary with heart rate time
    series data split into phases.

    Each of the phases in the dictionary will be a separate csv file.

    Parameters
    ----------
    hr_phase_dict : :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict`
        a :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict` containing pandas dataframes
        with heart rate data
    folder_path : :class:`~pathlib.Path` or str
        folder path to export csv files
    file_pattern : :class:`~pathlib.Path` or str
        file pattern to save. The file pattern must include a placeholder "{}" which will be filled with the
        name of the phase.

    Raises
    ------
    ValueError
        if ``file_pattern`` does not include a placeholder "{}" that can be filled with the phase name
    :exc:`~biopsykit.utils.exceptions.ValidationError`
        if ``hr_phase_dict`` is not a :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict`
    :exc:`~biopsykit.utils.exceptions.FileExtensionError`
        if ``file_pattern`` is no csv file

    See Also
    --------
    ~biopsykit.utils.dtypes.HeartRatePhaseDict : Dictionary format
    load_hr_phase_dict_csv : Load :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict` written to csv files

    """
    # ensure pathlib
    folder_path = Path(folder_path)
    _assert_is_dir(folder_path)

    # check file pattern for sanity
    file_pattern = str(file_pattern)
    if "{}" not in file_pattern:
        raise ValueError(
            f"'file_pattern' must include a placeholder to be filled with the phase name!. Got {file_pattern}."
        )
    is_hr_phase_dict(hr_phase_dict)

    for phase, data in hr_phase_dict.items():
        file_name = Path(file_pattern.format(phase))
        file_path = folder_path.joinpath(file_name)
        _assert_file_extension(file_path, ".csv")
        data.to_csv(file_path)


def load_hr_phase_dict_csv(
    folder_path: path_t,
    file_pattern: path_t,
    phase_order: Sequence[str] | None = None,
    assert_format: bool | None = True,
) -> HeartRatePhaseDict:
    """Load csv file with time series HR data of one subject from folder and combine it into a ``HeartRatePhaseDict``.

    The returned dictionary will be a :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict`,
    i.e., a dict with heart rate data from one subject split into phases (as exported by :func:`write_hr_phase_dict`).

    Parameters
    ----------
    folder_path : :class:`~pathlib.Path` or str
        folder path to export csv files
    file_pattern : :class:`~pathlib.Path` or str
        file pattern of the csv files. `file_pattern` must include a regex capture group (see Examples) which is used
        to extract the phase name from the file name.
    phase_order : list of str, optional
        list of phase names to order resulting :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict` or ``None``
        to order phases according to the file name ordering in ``folder_path``.
        Default: ``None``
    assert_format : bool, optional
        whether to check if the imported dict is in the right format or not

    Returns
    -------
    :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict`
        Dict with heart rate data split into phases

    Raises
    ------
    :exc:`~biopsykit.utils.exceptions.ValidationError`
        if file in ``file_path`` is not a :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict`
        (if ``assert_format`` is ``True``)
    :exc:`~biopsykit.utils.exceptions.FileExtensionError`
        if file is no Excel file (`.xls` or `.xlsx`)

    Warns
    -----
    FutureWarning
        if any file uses the legacy column ``Heart_Rate`` (one warning per call). The column is renamed to
        ``heart_rate_bpm`` while loading (values unchanged)

    See Also
    --------
    ~biopsykit.utils.dtypes.HeartRatePhaseDict : Dictionary format
    write_hr_phase_dict_csv : Write :obj:`~biopsykit.utils.dtypes.HeartRatePhaseDict` to a series of csv files

    """
    # ensure pathlib
    folder_path = Path(folder_path)
    _assert_is_dir(folder_path)

    file_list = _glob_files(folder_path, "*.csv")
    if len(file_list) == 0:
        raise ValueError(f"No csv files found in {folder_path}!")

    dict_hr = {}
    for file in file_list:
        phase_name = re.findall(file_pattern, file.name)
        if len(phase_name) == 0:
            raise ValueError(f"No string matching the pattern {file_pattern} found in {file}!")
        if len(phase_name) > 1:
            raise ValueError(f"Too many strings matching the pattern {file_pattern} found in {file}!")
        phase_name = phase_name[0]
        df = pd.read_csv(file, index_col="time")
        # if the index cannot be interpreted as time stamps (e.g., arbitrary strings) keep it as it is
        with contextlib.suppress(ValueError, TypeError):
            df.index = pd.to_datetime(df.index)
        dict_hr[phase_name] = df

    dict_hr, legacy = _rename_legacy_hr_columns(dict_hr)
    if legacy:
        warnings.warn(_LEGACY_HR_WARNING, FutureWarning, stacklevel=2)

    if assert_format:
        # assert that the dictionary is in the correct format
        is_hr_phase_dict(dict_hr)

    if phase_order is not None:
        _assert_phase_names(folder_path, phase_order, dict_hr.keys())
        dict_hr = {phase: dict_hr[phase] for phase in phase_order}

    return dict_hr


def _assert_phase_names(folder_path, phase_order, dict_keys):
    if len(phase_order) != len(dict_keys):
        raise ValueError(
            f"Number of phases provided by 'phase_order' do not match. "
            f"Expected {len(dict_keys)}, got {len(phase_order)}."
        )
    if set(phase_order) != set(dict_keys):
        raise ValueError(
            f"Phases provided by 'phase_order' do not match the phases of the files in {folder_path}. "
            f"Expected {phase_order}, got {list(dict_keys)}."
        )


def write_rpeak_phase_dict(rpeak_phase_dict: dict[str, pd.DataFrame], file_path: path_t):
    """Write R-peaks of one subject, split into phases, to an Excel file.

    Each phase (a :obj:`~biopsykit.utils.dtypes.RPeakResultDataFrame`, e.g., ``rpeaks_`` of
    :class:`~biopsykit.signals.ecg.EcgProcessingPipeline`) is written to a separate sheet. The index
    (``heartbeat_id``) is written as column. Since Excel does not support timezone-aware dates, time columns
    (``r_peak_time``) are written as local times without timezone (with the millisecond resolution of Excel) and
    are localized again by :func:`load_rpeak_phase_dict`.

    .. versionadded:: 0.15.0

    Parameters
    ----------
    rpeak_phase_dict : dict
        dictionary with phase names as keys and R-peak dataframes as values
    file_path : :class:`~pathlib.Path` or str
        path to export file

    Raises
    ------
    :exc:`~biopsykit.utils.exceptions.ValidationError`
        if a dataframe is not a :obj:`~biopsykit.utils.dtypes.RPeakResultDataFrame`
    :exc:`~biopsykit.utils.exceptions.FileExtensionError`
        if ``file_path`` is not an Excel file

    See Also
    --------
    load_rpeak_phase_dict : Load R-peaks written to file

    """
    from biopsykit.io import write_pandas_dict_excel  # noqa: PLC0415

    is_excel_file(file_path)
    export = {}
    for phase, df in rpeak_phase_dict.items():
        is_r_peak_result_dataframe(df)
        export[phase] = df.apply(
            lambda col: col.dt.tz_localize(None) if isinstance(col.dtype, pd.DatetimeTZDtype) else col
        )
    write_pandas_dict_excel(export, file_path)


def load_rpeak_phase_dict(file_path: path_t) -> dict[str, pd.DataFrame]:
    """Load an Excel file with R-peaks of one subject, split into phases (see :func:`write_rpeak_phase_dict`).

    Time columns (``r_peak_time``) are localized to the BioPsyKit default timezone, like
    :func:`load_hr_phase_dict`. Files with the legacy R-peak columns (``R_Peak_Idx``, ...) are not supported, convert
    them with :func:`~biopsykit.utils.legacy_helper.legacy_convert_rpeak_data`.

    .. versionadded:: 0.15.0

    Parameters
    ----------
    file_path : :class:`~pathlib.Path` or str
        path to file

    Returns
    -------
    dict
        dictionary with phase names as keys and :obj:`~biopsykit.utils.dtypes.RPeakResultDataFrame` as values

    Raises
    ------
    :exc:`~biopsykit.utils.exceptions.ValidationError`
        if a sheet is not a :obj:`~biopsykit.utils.dtypes.RPeakResultDataFrame`
    :exc:`~biopsykit.utils.exceptions.FileExtensionError`
        if file is no Excel file (`.xls` or `.xlsx`)

    See Also
    --------
    write_rpeak_phase_dict : Write R-peaks to file

    """
    file_path = Path(file_path)
    _assert_file_extension(file_path, (".xls", ".xlsx"))
    is_excel_file(file_path)

    dict_rpeaks = pd.read_excel(file_path, index_col="heartbeat_id", sheet_name=None)
    for phase, df in dict_rpeaks.items():
        is_r_peak_result_dataframe(df)
        if "r_peak_time" in df.columns:
            df["r_peak_time"] = pd.to_datetime(df["r_peak_time"]).dt.tz_localize(tz)
        dict_rpeaks[phase] = df
    return dict_rpeaks
