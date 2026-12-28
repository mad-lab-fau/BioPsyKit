"""I/O functions for files related to EEG processing."""

import warnings
from collections.abc import Sequence

import pandas as pd

from biopsykit.io._recording import BaseRecording
from biopsykit.utils._datatype_validation_helper import _assert_has_columns
from biopsykit.utils._deprecation import _renamed_attribute_getter
from biopsykit.utils._types_internal import path_t

__all__ = ["MuseRecording", "load_eeg_raw_muse"]

__getattr__ = _renamed_attribute_getter(__name__, {"MuseDataset": "MuseRecording"})


class MuseRecording(BaseRecording):
    """Class for loading and processing EEG data from the Muse EEG wearable headband."""

    SAMPLING_RATE_HZ = 250.0

    def __init__(self, data: pd.DataFrame, tz: str | None = None):
        """Get new recording instance.

        .. note::
            Usually you shouldn't use this init directly.
            Use the provided `from_csv_file` constructor to handle loading recorded Muse data from a CSV file.

        Parameters
        ----------
        data : :class:`pandas.DataFrame`
            DataFrame containing the raw EEG data.
        tz : str, optional
            Timezone of the recording, if present or ``None`` if no timezone is available.

        """
        self._data = data
        self._tz = tz
        self.channels = list(self.sampling_rates_hz)

    @classmethod
    def from_csv_file(cls, file_path: path_t, tz: str | None = None):
        """Load Muse data from a CSV file.

        Parameters
        ----------
        file_path : str or :class:`pathlib.Path`
            Path to the CSV file.
        tz : str, optional
            Timezone of the recording, if present or ``None`` if no timezone is available.

        Returns
        -------
        :class:`~biopsykit.io.eeg.MuseRecording`
            Recording instance containing the loaded data.

        """
        data = pd.read_csv(file_path)
        _assert_has_columns(data, [["timestamps", "TP9", "AF7", "AF8", "TP10"]])
        # drop the AUX column, if present
        data = data.drop(columns="Right AUX", errors="ignore")
        return cls(data, tz=tz)

    @property
    def sampling_rates_hz(self) -> dict[str, float | None]:
        """Sampling rates of signal columns, excluding the timestamp column."""
        return {name: self.SAMPLING_RATE_HZ for name in self._data.columns if name != "timestamps"}

    @property
    def sampling_rate_hz(self) -> float:
        """Return the sampling rate of the EEG data in Hz."""
        return self.SAMPLING_RATE_HZ

    @property
    def start_time(self) -> pd.Timestamp | None:
        """First sample timestamp in UTC, or None when missing."""
        if self._data.empty or "timestamps" not in self._data:
            return None
        first = self._data["timestamps"].iloc[0]
        return None if pd.isna(first) else pd.to_datetime(first, unit="s", utc=True)

    def data_as_df(self, index: str | None = None, *, datastreams: str | Sequence[str] | None = None) -> pd.DataFrame:
        """Return selected Muse signals as one DataFrame.

        Parameters
        ----------
        index : str, optional
            Sample numbers (None), elapsed seconds ("time"), Unix seconds ("utc"),
            UTC timestamps ("utc_datetime") or local timestamps ("local_datetime").
        datastreams : str or sequence of str, optional
            Exact signal column names in output order. Defaults to all signals.

        """
        return super().data_as_df(index=index, datastreams=datastreams)

    def _get_frame(self, names):
        return self._data.set_index("timestamps").loc[:, names]

    @property
    def _local_timezone(self):
        return self.timezone

    def _coordinates(self, raw, index, _rate, _start_time, /):
        if index == "utc" or (raw.empty and index == "time"):
            return raw
        if index == "time":
            return raw - raw[0]
        return pd.to_datetime(raw, unit="s", utc=True)


def load_eeg_raw_muse(file_path: path_t, tz: str | None = "Europe/Berlin") -> tuple[pd.DataFrame, float]:
    """Load a csv file with raw EEG data recorded by the Muse headband.

    Parameters
    ----------
    file_path : :class:`~pathlib.Path` or str
        path to file
    tz : str, optional
        timezone of the recording, if present or ``None`` if no timezone is available. Default: "Europe/Berlin"

    Returns
    -------
    data : :class:`~pandas.DataFrame`
        dataframe with raw EEG data
    fs : float
        sampling rate

    Raises
    ------
    ValidationError
        if file specified by ``file_path`` does not contain the required `timestamp` column as well as the
        EEG channel columns

    """
    # raise deprecation warning
    warnings.warn(
        "The function `load_eeg_raw_muse` is deprecated and will be removed in a future version. "
        "Use the `MuseRecording` class instead.",
        category=DeprecationWarning,
    )
    fs = 250.0
    data = pd.read_csv(file_path)

    _assert_has_columns(data, [["timestamps", "TP9", "AF7", "AF8", "TP10"]])
    # convert timestamps to datetime object, set as dataframe index
    data["timestamps"] = pd.to_datetime(data["timestamps"], unit="s")
    data = data.set_index("timestamps")
    # convert timestamp from UTC into the correct time zone
    data = data.tz_localize("UTC").tz_convert(tz)
    # drop the AUX column, if present
    data = data.drop(columns="Right AUX", errors="ignore")
    return data, fs
