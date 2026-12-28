"""Module for importing data recorded by the Biopac system."""

from collections.abc import Sequence
from typing import ClassVar

try:
    import bioread
except ImportError as e:
    raise ImportError(
        "The 'bioread' package is required to read Biopac data files. "
        "Please install it using 'pip install bioread' or 'poetry add bioread'."
    ) from e

import pandas as pd

from biopsykit.io._recording import _SecondsRecording
from biopsykit.utils._datatype_validation_helper import _assert_file_extension
from biopsykit.utils._deprecation import _renamed_attribute_getter
from biopsykit.utils._types_internal import path_t

__all__ = ["BiopacRecording"]

__getattr__ = _renamed_attribute_getter(__name__, {"BiopacDataset": "BiopacRecording"})


class BiopacRecording(_SecondsRecording):
    """Class for loading and processing Biopac data."""

    _CHANNEL_NAME_MAPPING: ClassVar[dict[str, str]] = {
        "ECG": "ecg",
        "RSP": "rsp",
        "EDA": "eda",
        "EMG": "emg",
        "ICG - Magnitude": "icg_mag",
        "ICG - Derivative": "icg_der",
        "SYNC": "sync",
    }

    _event_markers: Sequence[bioread.reader.EventMarker] | None = None

    def __init__(
        self,
        data_dict: dict[str, pd.DataFrame],
        sampling_rate_dict: dict[str, int],
        start_time: pd.Timestamp | None = None,
        event_markers: Sequence[bioread.reader.EventMarker] | None = None,
        tz: str | None = None,
    ):
        """Initialize a recording with elapsed seconds as the stream indices.

        Use ``data_as_df(datastreams=None, index=None, start_time=None)`` to select streams,
        choose a time representation or override the start. See :class:`~biopsykit.io.Recording`
        for the shared export options and :class:`~biopsykit.io.RecordingMetadata` for metadata.

        .. note::
            Usually you shouldn't use this init directly.
            Use the provided `from_acq_file` constructor to handle loading recorded Biopac Sessions.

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
        event_markers : list of :class:`bioread.reader.EventMarker`, optional
            List of event markers set during the recording if present or ``None`` if no event markers are available.
        tz : str, optional
            Timezone of the recording, if present or ``None`` if no timezone is available.

        """
        super().__init__(data_dict, sampling_rate_dict, tz=tz)
        self._set_channel_attributes()
        self._start_time_unix = start_time
        self._event_markers = event_markers

    @classmethod
    def from_acq_file(
        cls, path: path_t, channel_mapping: dict[str, str] | None = None, tz: str | None = "Europe/Berlin"
    ):
        """Create a new recording from a valid .acq file.

        Parameters
        ----------
        path : :class:`pathlib.Path` or str
            Path to the file
        channel_mapping : dict, optional
            Dictionary containing the mapping of the channel names in the .acq to the channel names used in the
            recording.
        tz : str, optional
            Timezone str of the recording. This can be used to localize the start and end time.
            Note, this should not be the timezone of your current PC, but the timezone relevant for the specific
            recording.

        """
        # assert that file is an acq file
        _assert_file_extension(path, ".acq")
        biopac_data: bioread.reader.Datafile = bioread.read(str(path))

        start_time = None
        # if no event markers are available we can't compute a start time of the recording
        if biopac_data.event_markers is not None and len(biopac_data.event_markers) > 0:
            marker_time = pd.Timestamp(biopac_data.event_markers[0].date_created_utc)
            marker_sample_idx = biopac_data.event_markers[0].sample_index
            # start time is the marker time minus the time at the position of the marker sample
            start_time = marker_time - pd.Timedelta(seconds=biopac_data.time_index[marker_sample_idx])

        if channel_mapping is None:
            channel_mapping = cls._CHANNEL_NAME_MAPPING

        dict_channel_data, dict_sampling_rate = cls._extract_channel_information(biopac_data, channel_mapping)

        return cls(
            data_dict=dict_channel_data,
            sampling_rate_dict=dict_sampling_rate,
            start_time=start_time,
            event_markers=biopac_data.event_markers,
            tz=tz,
        )

    @property
    def event_markers(self):
        """Event markers set in the AcqKnowledge software during the recording."""
        return self._event_markers

    @classmethod
    def _extract_channel_information(
        cls, biopac_data: bioread.reader.Datafile, channel_mapping: dict[str, str]
    ) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
        # TODO raise warning or error when there are more channels than were extracted
        #  (might be an indication that mapping does not contain all channels)
        dict_channel_data = {}
        dict_sampling_rate = {}
        for channel in biopac_data.channels:
            # check if channel name is in mapping
            for key, value in channel_mapping.items():
                if channel.name.startswith(key):
                    ch_name = value
                    channel_df = pd.DataFrame(
                        channel.data, index=pd.Index(biopac_data.time_index, name="t"), columns=[ch_name]
                    )
                    if ch_name in dict_channel_data:
                        if dict_sampling_rate[ch_name] != channel.samples_per_second:
                            raise ValueError(f"Sampling rates for '{ch_name}' must be the same for all channels!")
                        dict_channel_data[ch_name] = pd.concat([dict_channel_data[ch_name], channel_df], axis=1)
                    else:
                        dict_channel_data[ch_name] = channel_df

                    dict_sampling_rate[ch_name] = channel.samples_per_second
                    break

        return dict_channel_data, dict_sampling_rate
