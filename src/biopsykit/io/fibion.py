"""Module for importing data recorded by the Fibion sensor system."""

import re
from io import StringIO
from pathlib import Path
from typing import ClassVar

import pandas as pd

from biopsykit.io._recording import _SecondsRecording
from biopsykit.utils._datatype_validation_helper import _assert_file_extension
from biopsykit.utils._deprecation import _renamed_attribute_getter
from biopsykit.utils._types_internal import path_t
from biopsykit.utils.file_handling import _glob_files

__all__ = ["FibionRecording"]

__getattr__ = _renamed_attribute_getter(__name__, {"FibionDataset": "FibionRecording"})


class FibionRecording(_SecondsRecording):
    """Class for loading and processing Fibion data."""

    _CHANNEL_NAME_MAPPING: ClassVar[dict[str, str]] = {
        "ECG": "ecg",
        "Accelerometer_X": "acc_x",
        "Accelerometer_Y": "acc_y",
        "Accelerometer_Z": "acc_z",
        "Sample": "ecg",
        "AccX": "acc_x",
        "AccY": "acc_y",
        "AccZ": "acc_z",
    }

    def __init__(
        self,
        data_dict: dict[str, pd.DataFrame],
        sampling_rate_dict: dict[str, float],
        start_time: pd.Timestamp | None = None,
        tz: str | None = None,
    ):
        """Initialize a recording with elapsed seconds as the stream indices.

        Use ``data_as_df(datastreams=None, index=None, start_time=None)`` to select streams,
        choose a time representation or override the start. See :class:`~biopsykit.io.Recording`
        for the shared export options and :class:`~biopsykit.io.RecordingMetadata` for metadata.

        .. note::
            Usually you shouldn't use this init directly.
            Use the provided `from_edf_file`, `from_csv_file`, or `from_folder` constructors to handle loading
            recorded Fibion Sessions.

        Parameters
        ----------
        data_dict : dict
            Dictionary containing data of the channels as :class:`pandas.DataFrame`.
            The keys of the dictionary are the channel names.
        sampling_rate_dict : dict
            Dictionary containing the sampling rate of the channels.
            The keys of the dictionary are the channel names.
        start_time : :class:`pandas.Timestamp`, optional
            Start time of the recording, if present, or ``None`` if no start time is available.
        tz : str, optional
            Timezone of the recording, if present or ``None`` if no timezone is available.

        """
        super().__init__(data_dict, sampling_rate_dict, tz=tz)
        self._set_channel_attributes()
        self._start_time_unix = start_time

    @classmethod
    def from_edf_file(cls, path: path_t, tz: str | None = "Europe/Berlin"):
        """Create a new recording from a valid .edf file.

        Parameters
        ----------
        path : :class:`pathlib.Path` or str
            Path to the file
        tz : str, optional
            Timezone str of the recording. This can be used to localize the start and end time.
            Note, this should not be the timezone of your current PC, but the timezone relevant for the specific
            recording.

        Raises
        ------
        ImportError
            If the optional ``mne`` dependency is missing. Install ``biopsykit[mne]`` to read EDF files.

        """
        # assert that file is an edf file
        path = Path(path)
        _assert_file_extension(path, ".edf")
        try:
            from mne.io import read_raw_edf  # noqa: PLC0415
        except ImportError as e:
            raise ImportError(
                "The 'mne' package is required to read Fibion EDF data files. "
                "Install it with 'pip install \"biopsykit[mne]\"' or 'uv add \"biopsykit[mne]\"'."
            ) from e
        fibion_data = read_raw_edf(path, verbose=False)
        channel_type = path.stem.split("-")[0].lower()

        start_time = fibion_data.info["meas_date"]

        data = fibion_data.to_data_frame()
        data = data.set_index("time")
        data = data.rename(columns=cls._CHANNEL_NAME_MAPPING)

        return cls(
            data_dict={channel_type: data},
            sampling_rate_dict={channel_type: fibion_data.info["sfreq"]},
            start_time=start_time,
            tz=tz,
        )

    @classmethod
    def from_csv_file(cls, path: path_t, tz: str | None = "Europe/Berlin"):
        """Create a new recording from a valid .csv file.

        Parameters
        ----------
        path : :class:`pathlib.Path` or str
            Path to the file
        tz : str, optional
            Timezone str of the recording. This can be used to localize the start and end time.
            Note, this should not be the timezone of your current PC, but the timezone relevant for the specific
            recording.

        """
        _assert_file_extension(path, ".csv")
        path = Path(path)

        channel_type = path.stem.split("-")[0].lower()
        data, start_time, metadata_lines = cls._load_csv_data(path)
        data, start_time = cls._add_time_index(data, start_time)

        data = data.set_index("time")
        data = data.rename(columns=cls._CHANNEL_NAME_MAPPING)
        sampling_rate_hz = cls._infer_sampling_rate(data, metadata_lines)

        return cls(
            data_dict={channel_type: data},
            sampling_rate_dict={channel_type: float(sampling_rate_hz)},
            start_time=start_time,
            tz=tz,
        )

    @classmethod
    def from_folder(cls, path: path_t, tz: str | None = "Europe/Berlin"):
        """Create a new recording from a folder containing EDF or CSV files.

        Parameters
        ----------
        path : :class:`pathlib.Path` or str
            Path to the folder
        tz : str, optional
            Timezone str of the recording. This can be used to localize the start and end time.
            Note, this should not be the timezone of your current PC, but the timezone relevant for the specific
            recording.

        """
        path = Path(path)
        csv_files = _glob_files(path, "*.csv")
        edf_files = _glob_files(path, "*.edf")

        if edf_files:
            files = edf_files
            load_fn = cls.from_edf_file
        elif csv_files:
            files = csv_files
            load_fn = cls.from_csv_file
        else:
            raise ValueError(f"No .csv or .edf files found in folder {path}!")

        data_dict = {}
        sampling_rate_dict = {}
        start_time = None
        for file in files:
            recording = load_fn(file, tz=tz)
            data_dict.update(recording._data)
            sampling_rate_dict.update(recording._sampling_rate)
            if start_time is None:
                start_time = recording.start_time

        if edf_files and csv_files:
            csv_start_time = cls._get_start_time_from_csv_footer(csv_files[0])
            if csv_start_time is not None:
                start_time = csv_start_time

        return cls(data_dict=data_dict, sampling_rate_dict=sampling_rate_dict, start_time=start_time, tz=tz)

    @staticmethod
    def _read_csv_footer(path: path_t, n_lines: int = 4, chunk_size: int = 1024) -> list[str]:
        path = Path(path)
        with path.open("rb") as file:
            file.seek(0, 2)
            file_size = file.tell()
            buffer = b""
            position = file_size

            while position > 0 and buffer.count(b"\n") < n_lines + 1:
                read_size = min(chunk_size, position)
                position -= read_size
                file.seek(position)
                buffer = file.read(read_size) + buffer

        return [line.strip() for line in buffer.decode("utf-8", errors="replace").splitlines() if line.strip()][
            -n_lines:
        ]

    @classmethod
    def _get_start_time_from_csv_footer(cls, path: path_t) -> pd.Timestamp | None:
        for line in cls._read_csv_footer(path):
            match = re.search(r"UTC Timestamp at start\s*:\s*(\d+)\s*ms", line)
            if match:
                return pd.to_datetime(int(match.group(1)), unit="ms", utc=True)
        return None

    @staticmethod
    def _read_csv_lines(path: Path) -> list[str]:
        with path.open(encoding="utf-8", errors="replace") as file:
            return [line.strip() for line in file if line.strip()]

    @staticmethod
    def _split_csv_sections(lines: list[str], path: Path) -> tuple[str, list[str], list[str]]:
        body_lines = lines[:-4]
        header_idx = next((i for i, line in enumerate(body_lines) if "," in line), None)
        if header_idx is None:
            raise ValueError(f"Could not find CSV header in file {path}.")

        data_lines = body_lines[header_idx + 1 :]
        if not data_lines:
            raise ValueError(f"No data rows found in CSV file {path}.")
        return body_lines[header_idx], data_lines, body_lines[:header_idx]

    @classmethod
    def _load_csv_data(cls, path: Path) -> tuple[pd.DataFrame, pd.Timestamp | None, list[str]]:
        lines = cls._read_csv_lines(path)
        header, data_lines, metadata_lines = cls._split_csv_sections(lines, path)
        csv_body = "\n".join([header, *data_lines])
        data = pd.read_csv(StringIO(csv_body))
        start_time = cls._get_start_time_from_csv_footer(path)
        return data, start_time, metadata_lines

    @staticmethod
    def _add_time_index(
        data: pd.DataFrame, start_time: pd.Timestamp | None
    ) -> tuple[pd.DataFrame, pd.Timestamp | None]:
        if start_time is None and "Timestamp" in data.columns:
            start_time = pd.to_datetime(data["Timestamp"].iloc[0], unit="s", utc=True)

        if "Timestamp" in data.columns and start_time is not None:
            data["time"] = data["Timestamp"].astype(float) - start_time.timestamp()
            data = data.drop(columns=["Timestamp"])
        elif "Timestamp" in data.columns:
            first_timestamp = float(data["Timestamp"].iloc[0])
            data["time"] = data["Timestamp"].astype(float) - first_timestamp
            data = data.drop(columns=["Timestamp"])
        else:
            # Fallback if there is no timestamp column (e.g., HR exports).
            data["time"] = data.index.astype(float)
        return data, start_time

    @staticmethod
    def _infer_sampling_rate(data: pd.DataFrame, metadata_lines: list[str]) -> float:
        for line in reversed(metadata_lines):
            match = re.search(r"\d{2}\.\d{2}\.\d{2}\d{2}\.\d{2}\.\d{2}(\d+)\s*$", line)
            if match:
                return float(match.group(1))

            match = re.search(r"(\d+)\s*$", line)
            if match:
                candidate = float(match.group(1))
                if 0 < candidate < 5000:
                    return candidate

        if len(data) > 1:
            diffs = pd.Series(data.index).diff()
            positive_diffs = diffs[diffs > 0]
            if not positive_diffs.empty:
                sample_interval = positive_diffs.median()
                if sample_interval > 0:
                    return 1 / sample_interval
        return float("nan")
