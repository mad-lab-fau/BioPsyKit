"""Module for importing data recorded by a PSG system (expects .edf files)."""

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from biopsykit.utils._datatype_validation_helper import _assert_file_extension, _assert_is_dir
from biopsykit.utils._deprecation import _renamed_attribute_getter
from biopsykit.utils._types_internal import path_t
from biopsykit.utils.file_handling import _glob_files

__all__ = ["PSGRecording"]

__getattr__ = _renamed_attribute_getter(__name__, {"PSGDataset": "PSGRecording"})

# "raise": pandas returns NaT for unresolvable clocks, which is then reported as a ValueError. The exceptions that
# pandas raises itself depend on its version.
_AMBIGUOUS_OPTIONS = {"raise": "NaT", "dst": True, "standard": False}
_ORIGIN_ERROR = "Cannot determine elapsed-time origin without a valid first timestamp or recording start."
_NONEXISTENT_OPTIONS = {"raise": "NaT", "shift_forward": "shift_forward", "shift_backward": "shift_backward"}


class PSGRecording:
    """Load PSG recordings and expose consistent elapsed/absolute time coordinates.

    Aware timestamps retain their instant; naive timestamps are interpreted in ``tz`` (UTC if None).
    Numeric input indices denote sample counters; TimedeltaIndex values denote elapsed time. DatetimeIndex
    values carry absolute times. Channels can be combined only at a common sampling rate. A missing start
    time permits relative time output; absolute output requires an absolute index or a recording start.
    For a datetime index, elapsed time uses the recording start or the first timestamp. If neither provides
    a valid origin, the elapsed-time origin is undefined, which is invalid input, and requesting elapsed time
    raises ValueError. Missing (NaT/NaN) time points elsewhere in the index propagate as NaN to the affected
    samples only; all other samples keep their values and coordinates.
    Epoch IDs are zero-based half-open 30-second intervals relative to the first recording sample.
    EDF header clocks are interpreted as local times in ``tz`` and converted to UTC. Ambiguous or nonexistent
    local header clocks during daylight saving transitions raise ValueError unless resolved via
    ``edf_clock_*``. The MNE EDF reader
    discards start-time subseconds and resamples mixed-rate channels to a common sampling rate. Mixed-rate
    rejection applies to explicitly supplied differing channel rates. MNE is imported only when reading EDF files.
    """

    def __init__(
        self,
        data_dict: dict[str, pd.DataFrame],
        sampling_rate_dict: dict[str, int],
        start_time: pd.Timestamp | None = None,
        tz: str | None = "Europe/Berlin",
    ):
        self._data = data_dict
        for name, data in data_dict.items():
            setattr(self, name, data)
        for name, sampling_rate in sampling_rate_dict.items():
            setattr(self, f"sampling_rate_hz_{name}", sampling_rate)
        self.channels = list(self._data)
        self._sampling_rate = sampling_rate_dict
        self._tz = tz
        rates = set(sampling_rate_dict.values())
        self.sampling_rate = next(iter(rates)) if len(rates) == 1 else None
        start = None if start_time is None else pd.Timestamp(start_time)
        if start is not None:
            start = start.tz_localize(tz or "UTC") if start.tzinfo is None else start
            start = start.tz_convert("UTC")
        self._start_time_datetime = start
        self._start_time_unix = None if start is None else start.timestamp()

    @classmethod
    def from_edf_file(
        cls,
        path: path_t,
        datastreams: Sequence | None = None,
        tz: str | None = "Europe/Berlin",
        *,
        edf_clock_ambiguous: Literal["raise", "dst", "standard"] = "raise",
        edf_clock_nonexistent: Literal["raise", "shift_forward", "shift_backward"] = "raise",
    ):
        """Create a new recording from a valid .edf file.

        Parameters
        ----------
        path : :class:`pathlib.Path` or str
            Path to the .edf file
        datastreams : str or Sequence of str, optional
            Datastreams to load, by default None. Each entry selects all EDF channels whose name contains it
            (case-sensitive, like :meth:`pandas.DataFrame.filter` with ``like``), e.g. ``"EEG"`` selects ``"EEG Fpz"``
            and ``"EEG Cz"``. If None, all datastreams are loaded.
        tz : Optional[str], optional
            Timezone of the recording, by default "Europe/Berlin".
        edf_clock_ambiguous : {"raise", "dst", "standard"}, optional
            Resolution of an EDF header clock that occurs twice in ``tz`` when daylight saving time ends, by default
            "raise". "dst" selects the first occurrence (daylight saving time) and "standard" the second one
            (standard time). For example, 2026-10-25 02:30 in Europe/Berlin is either 00:30 UTC ("dst") or 01:30 UTC
            ("standard").
        edf_clock_nonexistent : {"raise", "shift_forward", "shift_backward"}, optional
            Resolution of an EDF header clock that is skipped when daylight saving time starts, by default "raise".
            "shift_forward" moves it to the first valid time after the gap and "shift_backward" to the last
            nanosecond before the gap. For example, 2026-03-29 02:30 in Europe/Berlin becomes 03:00 local time
            (01:00 UTC) or 01:59:59.999999 local time (00:59:59.999999 UTC), the last
            microsecond before the gap.

        Returns
        -------
        PSGRecording : New recording instance

        Raises
        ------
        ValueError
            If the EDF header clock is ambiguous or nonexistent in the recording timezone and the
            matching ``edf_clock_*`` option is "raise", if an option has an unsupported value, if ``datastreams`` is
            empty, or if a requested datastream matches no channel of the .edf file.

        """
        cls._validate_edf_clock_options(edf_clock_ambiguous, edf_clock_nonexistent)
        path = Path(path)
        if path.is_dir():
            data_dict, fs, start_time = cls.load_data_folder(
                path,
                datastreams,
                tz=tz,
                edf_clock_ambiguous=edf_clock_ambiguous,
                edf_clock_nonexistent=edf_clock_nonexistent,
            )
        else:
            data_dict, fs, start_time = cls.load_data(
                path,
                datastreams,
                tz=tz,
                edf_clock_ambiguous=edf_clock_ambiguous,
                edf_clock_nonexistent=edf_clock_nonexistent,
            )

        return cls(data_dict=data_dict, sampling_rate_dict={"sampling_rate": fs}, start_time=start_time, tz=tz)

    @property
    def start_time_unix(self) -> float | None:
        """Start time of the recording in UTC time."""
        return self._start_time_unix

    @property
    def start_time_datetime(self) -> pd.Timestamp | None:
        """Start time of the recording in UTC time."""
        return self._start_time_datetime

    @property
    def timezone(self) -> str:
        """Timezone of the recording."""
        return self._tz

    def data_as_df(self, index: str | None = None) -> pd.DataFrame:
        """Return data as one combined pandas.DataFrame.

        Parameters
        ----------
        index : str, optional
            Specify which index should be used for the recording. The options are:
            * "time": For the time in seconds since the first sample
            * "utc": For the utc time stamp of each sample
            * "utc_datetime": for a pandas DateTime index in UTC time
            * "local_datetime": for a pandas DateTime index in the timezone set for the session
            * None: For a simple index (0...N)

        Returns
        -------
        pd.DataFrame: Combined data as pandas DataFrame with respective index

        Raises
        ------
        ValueError
            If elapsed time is requested for a datetime index with a missing first timestamp and no recording start.

        """
        if self.sampling_rate is None:
            raise ValueError("All channels must have the same sampling rate before combining them.")
        # get datastreams from dict
        datastreams = self._data.keys()
        data = [self._data[datastream] for datastream in datastreams]
        data = pd.concat(data, axis=1)

        data = self._add_index(data, index)

        return data

    def load_ground_truth(self, path: path_t) -> pd.DataFrame:
        """Load ground truth data from an explicit .xlsx file exported from the Somnomedics software.

        The workbook must contain the sheet ``Schlafprofil`` with the column headers in row 8 (``header=7``) and the
        epoch numbers in the first column, which is used as index.

        .. note::
            Other formats are not supported yet. To locate the workbook of a recording in the legacy project layout
            (``<subject>/edf/<recording>.edf`` and ``<subject>/labels/PSG_analyse.xlsx``), use
            :meth:`~biopsykit.io.psg.PSGRecording.legacy_ground_truth_path` or
            :meth:`~biopsykit.io.psg.PSGRecording.load_ground_truth_legacy`.

        Parameters
        ----------
        path : :class:`pathlib.Path` or str
            path to the .xlsx file

        Returns
        -------
        :class:`~pandas.DataFrame`
            ground truth data as pandas DataFrame

        Raises
        ------
        FileNotFoundError
            If ``path`` does not exist. No other file is loaded in its place.
        IsADirectoryError
            If ``path`` is an existing directory.
        ValueError
            If ``path`` is an existing ``.edf`` file, which is a recording and not a ground truth workbook. Use
            :meth:`~biopsykit.io.psg.PSGRecording.load_ground_truth_legacy` to load the workbook of that recording from
            the legacy project layout.

        """
        file_path = Path(path)
        if file_path.is_dir():
            raise IsADirectoryError(f"Ground truth path is a directory, not a .xlsx file: {file_path}")
        if not file_path.exists():
            raise FileNotFoundError(f"Ground truth file not found: {file_path}")
        if file_path.suffix.lower() == ".edf":
            raise ValueError(
                f"{file_path} is an EDF recording, not a ground truth workbook. To load the workbook of this recording "
                "from the legacy project layout, use PSGRecording.load_ground_truth_legacy(path) or pass "
                "PSGRecording.legacy_ground_truth_path(path) to load_ground_truth."
            )
        return pd.read_excel(file_path, sheet_name="Schlafprofil", header=7, index_col=0)

    @staticmethod
    def legacy_ground_truth_path(path: path_t) -> Path:
        """Return the ground truth workbook of a recording in the legacy project layout.

        Parameters
        ----------
        path : :class:`pathlib.Path` or str
            path to a file in the ``edf`` folder of a subject (e.g., the .edf file)

        Returns
        -------
        :class:`pathlib.Path`
            path ``<subject>/labels/PSG_analyse.xlsx``, i.e., ``labels/PSG_analyse.xlsx`` next to the parent folder of
            ``path``. The file is not required to exist.

        """
        return Path(path).parents[1].joinpath("labels/PSG_analyse.xlsx")

    def load_ground_truth_legacy(self, path: path_t) -> pd.DataFrame:
        """Load ground truth data from the legacy project layout (``<subject>/labels/PSG_analyse.xlsx``).

        This reproduces the discovery that :meth:`~biopsykit.io.psg.PSGRecording.load_ground_truth` performed before it
        accepted explicit file paths, including the warning and the empty result if the workbook does not exist.

        Parameters
        ----------
        path : :class:`pathlib.Path` or str
            path to a file in the ``edf`` folder of a subject (e.g., the .edf file)

        Returns
        -------
        :class:`~pandas.DataFrame`
            ground truth data, or an empty DataFrame (with a warning) if the workbook does not exist

        Raises
        ------
        IsADirectoryError
            If the derived workbook path is an existing directory.

        """
        try:
            return self.load_ground_truth(self.legacy_ground_truth_path(path))
        except FileNotFoundError:
            warnings.warn("No ground truth found")
            return pd.DataFrame()

    @classmethod
    def load_data_folder(
        cls,
        folder_path: path_t,
        datastreams: Sequence | None = None,
        tz: str | None = "Europe/Berlin",
        *,
        edf_clock_ambiguous: Literal["raise", "dst", "standard"] = "raise",
        edf_clock_nonexistent: Literal["raise", "shift_forward", "shift_backward"] = "raise",
    ):
        """Load data from a folder containing a single .edf file.

        Parameters
        ----------
        folder_path : :class:`pathlib.Path` or str
            path to the folder containing the .edf file
        datastreams : str or Sequence of str, optional
            Datastreams to load, by default None. Each entry selects all EDF channels whose name contains it
            (case-sensitive, like :meth:`pandas.DataFrame.filter` with ``like``), e.g. ``"EEG"`` selects ``"EEG Fpz"``
            and ``"EEG Cz"``. If None, all datastreams are loaded.
        tz: str, optional
            timezone of the recording. If None, the timezone is set to UTC
        edf_clock_ambiguous : {"raise", "dst", "standard"}, optional
            Resolution of an EDF header clock that occurs twice in ``tz`` when daylight saving time ends, by default
            "raise". "dst" selects the first occurrence (daylight saving time) and "standard" the second one
            (standard time). For example, 2026-10-25 02:30 in Europe/Berlin is either 00:30 UTC ("dst") or 01:30 UTC
            ("standard").
        edf_clock_nonexistent : {"raise", "shift_forward", "shift_backward"}, optional
            Resolution of an EDF header clock that is skipped when daylight saving time starts, by default "raise".
            "shift_forward" moves it to the first valid time after the gap and "shift_backward" to the last
            nanosecond before the gap. For example, 2026-03-29 02:30 in Europe/Berlin becomes 03:00 local time
            (01:00 UTC) or 01:59:59.999999 local time (00:59:59.999999 UTC), the last
            microsecond before the gap.

        Returns
        -------
        data_dict: dict of datastreams
        fs: sampling rate
        start_time: start time of the recording

        Raises
        ------
        FileNotFoundError: if no .edf file is found in the folder
        ValueError: if more than one .edf file is found in the folder, if ``datastreams`` is empty, or if a
            requested datastream matches no channel of the .edf file

        """
        cls._validate_edf_clock_options(edf_clock_ambiguous, edf_clock_nonexistent)
        folder_path = Path(folder_path)
        _assert_is_dir(folder_path)

        # look for all PSG .edf files in the folder
        dataset_list = _glob_files(folder_path, "*.edf")
        if len(dataset_list) == 0:
            raise FileNotFoundError(f"No PSG files found in folder {folder_path}!")
        if len(dataset_list) > 1:
            raise ValueError(
                f"More than one PSG files found in folder {folder_path}!"
                f"This function only supports one recording per folder!"
            )
        result_dict, fs, start_time = cls.load_data(
            dataset_list[0],
            datastreams,
            tz=tz,
            edf_clock_ambiguous=edf_clock_ambiguous,
            edf_clock_nonexistent=edf_clock_nonexistent,
        )

        return result_dict, fs, start_time

    @classmethod
    def load_data(
        cls,
        path: path_t,
        datastreams: Sequence | None = None,
        tz: str | None = "Europe/Berlin",
        *,
        edf_clock_ambiguous: Literal["raise", "dst", "standard"] = "raise",
        edf_clock_nonexistent: Literal["raise", "shift_forward", "shift_backward"] = "raise",
    ):
        """Load PSG data from a valid .edf file.

        Parameters
        ----------
        path : :class:`pathlib.Path` or str
            path to the .edf file
        datastreams : str or Sequence of str, optional
            Datastreams to load, by default None. Each entry selects all EDF channels whose name contains it
            (case-sensitive, like :meth:`pandas.DataFrame.filter` with ``like``), e.g. ``"EEG"`` selects ``"EEG Fpz"``
            and ``"EEG Cz"``. If None, all datastreams are loaded.
        tz: str, optional
            timezone of the recording. If None, the timezone is set to UTC
        edf_clock_ambiguous : {"raise", "dst", "standard"}, optional
            Resolution of an EDF header clock that occurs twice in ``tz`` when daylight saving time ends, by default
            "raise". "dst" selects the first occurrence (daylight saving time) and "standard" the second one
            (standard time). For example, 2026-10-25 02:30 in Europe/Berlin is either 00:30 UTC ("dst") or 01:30 UTC
            ("standard").
        edf_clock_nonexistent : {"raise", "shift_forward", "shift_backward"}, optional
            Resolution of an EDF header clock that is skipped when daylight saving time starts, by default "raise".
            "shift_forward" moves it to the first valid time after the gap and "shift_backward" to the last
            nanosecond before the gap. For example, 2026-03-29 02:30 in Europe/Berlin becomes 03:00 local time
            (01:00 UTC) or 01:59:59.999999 local time (00:59:59.999999 UTC), the last
            microsecond before the gap.

        Returns
        -------
        data_dict: dict of datastreams
        fs: sampling rate
        start_time: start time of the recording

        Raises
        ------
        ValueError
            If ``datastreams`` is empty or contains a non-string entry, or if a requested datastream matches no
            channel of the .edf file. The message names the unmatched datastreams and lists the available ones; no
            partial result is returned.

        """
        # load raw data
        data_psg, fs = cls.load_data_raw(
            path, tz=tz, edf_clock_ambiguous=edf_clock_ambiguous, edf_clock_nonexistent=edf_clock_nonexistent
        )
        time_idx, _, start_time = cls._create_dt_index(data_psg.info["meas_date"], times_array=data_psg.times)

        # select datastreams to extract
        channels = cls._select_channels(data_psg.ch_names, datastreams, Path(path).name)

        # save extracted datastreams in dict
        result_dict = {}
        for datastream in channels:
            psg_datastream = data_psg.copy().pick([datastream]).get_data()[0, :]
            result_dict[datastream] = pd.DataFrame(psg_datastream, index=time_idx, columns=[datastream])

        return result_dict, fs, start_time

    @staticmethod
    def _select_channels(ch_names: Sequence[str], datastreams: str | Sequence[str] | None, file_name: str) -> list[str]:
        """Select all channels whose name contains one of the requested datastreams (like ``DataFrame.filter``)."""
        if datastreams is None:
            return list(ch_names)
        if isinstance(datastreams, str):
            datastreams = [datastreams]
        datastreams = list(datastreams)
        if len(datastreams) == 0:
            raise ValueError("`datastreams` must not be empty. Pass None to load all datastreams.")
        invalid = [ds for ds in datastreams if not isinstance(ds, str)]
        if invalid:
            raise ValueError(f"`datastreams` must be strings, got {invalid}.")

        # validate the full selection before extracting anything
        matches = {ds: [ch for ch in ch_names if ds in ch] for ds in dict.fromkeys(datastreams)}
        missing = [ds for ds, chs in matches.items() if not chs]
        if missing:
            raise ValueError(
                f"Datastreams {missing} not found in {file_name}. Available datastreams: {list(ch_names)}."
            )
        # requested order, channel order within each request, every channel once
        return list(dict.fromkeys(ch for chs in matches.values() for ch in chs))

    @classmethod
    def load_data_raw(
        cls,
        path: path_t,
        tz: str | None = "Europe/Berlin",
        *,
        edf_clock_ambiguous: Literal["raise", "dst", "standard"] = "raise",
        edf_clock_nonexistent: Literal["raise", "shift_forward", "shift_backward"] = "raise",
    ):
        """Load PSG data from .edf file.

        Parameters
        ----------
        path : :class:`pathlib.Path` or str
            path to the .edf file
        tz: str, optional
            Timezone of the EDF header clock, by default Europe/Berlin. If None, use UTC.
        edf_clock_ambiguous : {"raise", "dst", "standard"}, optional
            Resolution of an EDF header clock that occurs twice in ``tz`` when daylight saving time ends, by default
            "raise". "dst" selects the first occurrence (daylight saving time) and "standard" the second one
            (standard time). For example, 2026-10-25 02:30 in Europe/Berlin is either 00:30 UTC ("dst") or 01:30 UTC
            ("standard").
        edf_clock_nonexistent : {"raise", "shift_forward", "shift_backward"}, optional
            Resolution of an EDF header clock that is skipped when daylight saving time starts, by default "raise".
            "shift_forward" moves it to the first valid time after the gap and "shift_backward" to the last
            nanosecond before the gap. For example, 2026-03-29 02:30 in Europe/Berlin becomes 03:00 local time
            (01:00 UTC) or 01:59:59.999999 local time (00:59:59.999999 UTC), the last
            microsecond before the gap.

        Returns
        -------
        data: mne.io.Raw object
        fs: sampling rate

        Raises
        ------
        ValueError
            If the local EDF header clock is ambiguous or nonexistent in the recording timezone and the
            matching ``edf_clock_*`` option is "raise", or if an option has an unsupported value.

        """
        cls._validate_edf_clock_options(edf_clock_ambiguous, edf_clock_nonexistent)
        # ensure pathlib
        path = Path(path)
        _assert_file_extension(path, ".edf")

        # load data from edf file
        try:
            import mne  # noqa: PLC0415
            from mne.io.edf.edf import RawEDF  # noqa: PLC0415
        except ImportError as error:
            raise ImportError("EDF loading requires the 'biopsykit[mne]' extra.") from error
        edf = mne.io.read_raw_edf(path)
        if isinstance(edf, RawEDF) and edf.info["meas_date"] is not None:
            # MNE labels the local EDF header clock as UTC without converting it.
            local_clock = pd.Timestamp(edf.info["meas_date"]).tz_localize(None)
            recording_tz = tz or "UTC"
            start = local_clock.tz_localize(
                recording_tz,
                ambiguous=_AMBIGUOUS_OPTIONS[edf_clock_ambiguous],
                nonexistent=_NONEXISTENT_OPTIONS[edf_clock_nonexistent],
            )
            if pd.isna(start):
                is_ambiguous = pd.notna(local_clock.tz_localize(recording_tz, ambiguous=True, nonexistent="NaT"))
                reason = "ambiguous" if is_ambiguous else "nonexistent"
                raise ValueError(f"EDF header clock {local_clock} is {reason} in recording timezone {recording_tz!r}.")
            edf.set_meas_date(start.tz_convert("UTC").to_pydatetime())

        # get sampling rate
        fs = edf.info["sfreq"]

        return edf, fs

    @staticmethod
    def _validate_edf_clock_options(edf_clock_ambiguous, edf_clock_nonexistent) -> None:
        if edf_clock_ambiguous not in _AMBIGUOUS_OPTIONS:
            raise ValueError(
                f"edf_clock_ambiguous must be one of {list(_AMBIGUOUS_OPTIONS)}, got {edf_clock_ambiguous!r}."
            )
        if edf_clock_nonexistent not in _NONEXISTENT_OPTIONS:
            raise ValueError(
                f"edf_clock_nonexistent must be one of {list(_NONEXISTENT_OPTIONS)}, got {edf_clock_nonexistent!r}."
            )

    @classmethod
    def _create_dt_index(cls, starttime, times_array):
        """Create a datetime index from the start time and the times array."""
        if starttime is None:
            index = pd.to_timedelta(times_array, unit="s")
            epochs, _ = cls._generate_epochs(index)
            return index, epochs, None
        start = pd.Timestamp(starttime)
        start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
        index = start + pd.to_timedelta(times_array, unit="s")
        epochs, _ = cls._generate_epochs(index, origin=start)
        return index, epochs, start

    @classmethod
    def _generate_epochs(cls, datetime_index, origin=None):
        if len(datetime_index) == 0:
            return pd.array([], dtype="Int64"), None
        start = datetime_index[0] if origin is None else origin
        if pd.isna(start):
            raise ValueError(_ORIGIN_ERROR)
        elapsed = (datetime_index - start).total_seconds()
        # Nullable Int64: missing time points (NaT/NaN) give <NA>, all other samples keep their epoch number.
        return pd.array(np.floor(np.asarray(elapsed, dtype=float) / 30), dtype="Int64"), start

    def _add_index(self, data: pd.DataFrame, index: str) -> pd.DataFrame:
        index_names = {
            None: "n_samples",
            "time": "t",
            "utc": "utc",
            "utc_datetime": "date",
            "local_datetime": f"date ({self.timezone})",
        }
        if index not in index_names:
            raise ValueError(f"Unsupported index {index!r}; expected one of {list(index_names)}.")
        data = data.copy(deep=True)
        if index is None:
            data.index = pd.RangeIndex(len(data), name=index_names[index])
            return data
        relative, absolute = self._time_coordinates(data.index)
        if index == "time":
            if relative is None:
                raise ValueError(_ORIGIN_ERROR)
            data.index = pd.Index(relative.total_seconds(), name=index_names[index])
            return data
        if absolute is None:
            raise ValueError("No recording start time available for an absolute time index.")
        if index == "utc":
            timestamps = absolute.as_unit("ns").asi8 / 1e9
            timestamps[absolute.isna()] = np.nan
            data.index = pd.Index(timestamps, name=index_names[index])
        elif index == "local_datetime":
            data.index = absolute.tz_convert(self.timezone or "UTC").rename(index_names[index])
        else:
            data.index = absolute.rename(index_names[index])
        return data

    def _time_coordinates(self, index: pd.Index) -> tuple[pd.TimedeltaIndex | None, pd.DatetimeIndex | None]:
        if not np.isfinite(self.sampling_rate) or self.sampling_rate <= 0:
            raise ValueError("The sampling rate must be finite and greater than zero.")
        if isinstance(index, pd.DatetimeIndex):
            absolute = index
            if absolute.tz is None:
                absolute = absolute.tz_localize(self.timezone or "UTC")
            absolute = absolute.tz_convert("UTC")
            if absolute.empty:
                return pd.TimedeltaIndex([]), absolute
            origin = self.start_time_datetime if self.start_time_datetime is not None else absolute[0]
            relative = None if pd.isna(origin) else absolute - origin
            return relative, absolute
        if isinstance(index, pd.TimedeltaIndex):
            relative = index
        else:
            relative = pd.to_timedelta(index.to_numpy(dtype=float) / self.sampling_rate, unit="s")
        absolute = None if self.start_time_datetime is None else self.start_time_datetime + relative
        return relative, absolute
