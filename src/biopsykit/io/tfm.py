"""Module for loading and processing Task Force Monitor (TFM) data."""

from typing import ClassVar

import pandas as pd
from scipy.io import loadmat

from biopsykit.io._recording import _ChannelMetadata
from biopsykit.utils._deprecation import _renamed_attribute_getter
from biopsykit.utils._types_internal import path_t

__all__ = ["TFMRecording"]

__getattr__ = _renamed_attribute_getter(__name__, {"TFMDataset": "TFMRecording"})


class TFMRecording(_ChannelMetadata):
    """Load Task Force Monitor data with the RecordingMetadata interface.

    MAT signals lack sampling-rate metadata. The dictionary export preserves the raw
    signals, which can differ in length and need not share a time axis.
    """

    CHANNEL_MAPPING: ClassVar[dict[str, str]] = {"ecg_1": "rawECG1", "ecg_2": "rawECG2", "icg_der": "rawICG"}

    def __init__(self, data_dict: dict[str, pd.DataFrame], sampling_rate_dict: dict[str, float], tz: str | None = None):
        """Initialize a TFM recording.

        Parameters
        ----------
        data_dict : dict
            Dictionary containing TFM data. Keys are channel names, values are dataframes with the TFM data.
        sampling_rate_dict : dict
            Available sampling rates by channel, in Hz.
        tz : str, optional
            Timezone of the data. Default: None

        """
        self._data = data_dict
        self._sampling_rate = sampling_rate_dict
        self.channels = list(data_dict)
        self._tz = tz
        self._set_channel_attributes()

    @property
    def start_time(self) -> pd.Timestamp | None:
        """Return None because no recording start is available."""
        return None

    @classmethod
    def from_mat_file(
        cls,
        path: path_t,
        # channel_mapping: Optional[Dict[str, str]] = None,
        tz: str | None = "Europe/Berlin",
    ):
        """Load a TFM recording from a .mat file.

        Parameters
        ----------
        path : str or :class:`~pathlib.Path`
            Path to the .mat file.
        tz : str, optional
            Timezone of the data. Default: "Europe/Berlin"

        """
        data = loadmat(path, struct_as_record=False, squeeze_me=True)
        data_raw = data["RAW_SIGNALS"]
        data_dict = {key: getattr(data_raw, value) for key, value in cls.CHANNEL_MAPPING.items()}
        return cls(data_dict=data_dict, tz=tz, sampling_rate_dict={})

    def data_as_df(self) -> dict[str, pd.DataFrame]:
        """Return TFM signals in their original representation.

        Returns
        -------
        dict
            Original channel names and values, including raw arrays for MAT files.

        """
        return self._data
