"""Common recording contracts and DataFrame export."""

import datetime
import warnings
from collections.abc import Mapping, Sequence
from typing import Protocol

import numpy as np
import pandas as pd

__all__ = ["BaseRecording", "Recording", "RecordingMetadata"]

_ORIGIN_ERROR = "Cannot determine elapsed-time origin without a valid first timestamp or recording start."


class RecordingMetadata(Protocol):
    """Metadata shared by time series and recordings without a time axis."""

    @property
    def sampling_rates_hz(self) -> Mapping[str, float | None]:
        """Sampling rate per datastream in Hz, with None for unknown rates."""
        ...

    @property
    def sampling_rate_hz(self) -> float | None:
        """Common sampling rate in Hz, or None for mixed, unknown or absent rates."""
        ...

    @property
    def start_time(self) -> pd.Timestamp | None:
        """Recording start as a timestamp, or None if unavailable."""
        ...

    @property
    def timezone(self) -> str | None:
        """Recording timezone, or None if unspecified."""
        ...


class Recording(RecordingMetadata, Protocol):
    """Structural interface for recordings that can export time series.

    Use keyword arguments across devices. Implementations may accept additional
    optional arguments. No inheritance or specific loader is required.
    """

    def data_as_df(self, *, index: str | None = None, datastreams: str | Sequence[str] | None = None) -> pd.DataFrame:
        """Return selected streams as one DataFrame without resampling.

        Parameters
        ----------
        index : str, optional
            Sample numbers (None), elapsed seconds ("time"), Unix seconds ("utc"),
            UTC timestamps ("utc_datetime") or local timestamps ("local_datetime").
        datastreams : str or sequence of str, optional
            Exact names from ``sampling_rates_hz``, in output order. Defaults to all streams.

        Raises
        ------
        ValueError
            If the selection is empty, unavailable or has different sampling rates,
            or the requested index cannot be constructed.

        """
        ...


def _common_rate(rates: Mapping[str, float | None]) -> float | None:
    unique = set(rates.values())
    return next(iter(unique)) if len(unique) == 1 else None


def _warn_alias(old: str, new: str) -> None:
    warnings.warn(
        f"`{old}` is deprecated and will be removed in version 1.0. Use `{new}` instead.",
        FutureWarning,
        stacklevel=3,
    )


class _ChannelMetadata:
    """Common metadata and legacy per-channel attributes for device loaders."""

    _tz: str | None
    _data: dict[str, pd.DataFrame] | pd.DataFrame
    _sampling_rate: Mapping[str, float]

    @property
    def timezone(self) -> str | None:
        """Recording timezone, or None if unspecified."""
        return self._tz

    @property
    def sampling_rates_hz(self) -> dict[str, float | None]:
        """Return a fresh mapping from stream names to sampling rates in Hz."""
        rates = {}
        for name in self._data:
            rate = self._sampling_rate.get(name)
            rates[name] = None if pd.isna(rate) else rate
        return rates

    @property
    def sampling_rate_hz(self) -> float | None:
        """Common sampling rate in Hz, or None for mixed or missing rates."""
        return _common_rate(self.sampling_rates_hz)

    def _set_channel_attributes(self):
        for name, data in self._data.items():
            if name not in vars(self) and not hasattr(type(self), name):
                setattr(self, name, data)
        for name, rate in self._sampling_rate.items():
            setattr(self, f"sampling_rate_hz_{name}", rate)


class BaseRecording(_ChannelMetadata):
    """Reusable implementation for recordings stored as one DataFrame per stream."""

    def __init__(
        self,
        data_dict: dict[str, pd.DataFrame],
        sampling_rate_dict: Mapping[str, float],
        start_time: pd.Timestamp | None = None,
        tz: str | None = None,
    ) -> None:
        """Initialize a time series from one DataFrame per stream.

        Device loaders can inherit this implementation of :class:`~biopsykit.io.Recording`.
        Numeric indices count samples, timedelta indices measure elapsed time and
        datetime indices represent instants. Naive times are local to the recording
        (UTC if unspecified). Export performs no interpolation or resampling.

        Parameters
        ----------
        data_dict : dict
            DataFrames keyed by datastream name.
        sampling_rate_dict : mapping
            Sampling rates in Hz keyed by datastream name.
        start_time : pandas.Timestamp, optional
            Time at sample zero.
        tz : str, optional
            Recording timezone.

        Examples
        --------
        >>> import pandas as pd
        >>> from biopsykit.io import BaseRecording
        >>> recording = BaseRecording({"ecg": pd.DataFrame({"ecg": [1, 2]})}, {"ecg": 2})
        >>> recording.data_as_df(index="time").index.tolist()
        [0.0, 0.5]

        """
        self._data = data_dict
        self._sampling_rate = sampling_rate_dict
        self._tz = tz
        self.channels = list(data_dict)
        start = None if pd.isna(start_time) else pd.Timestamp(start_time)
        if start is not None:
            start = start.tz_localize(tz or "UTC") if start.tzinfo is None else start
            start = start.tz_convert("UTC")
        self._start_time_datetime = start

    @property
    def start_time(self) -> pd.Timestamp | None:
        """Recording start, or None if unavailable."""
        return self._start_time_datetime

    def data_as_df(self, *, index: str | None = None, datastreams: str | Sequence[str] | None = None) -> pd.DataFrame:
        """Return selected datastreams as a DataFrame without resampling.

        Parameters
        ----------
        index : str, optional
            Sample numbers (None), elapsed seconds ("time"), Unix seconds ("utc"),
            UTC timestamps ("utc_datetime") or local timestamps ("local_datetime").
        datastreams : str or sequence of str, optional
            Exact stream names in output order. All selected streams must share
            one sampling rate. Defaults to all streams.

        """
        return self._export(datastreams, index, self.start_time)

    def _export(self, datastreams, index, start_time):
        rates = self.sampling_rates_hz
        if datastreams is None:
            names = list(rates)
        elif isinstance(datastreams, str):
            names = [datastreams]
        else:
            try:
                names = list(datastreams)
            except TypeError as error:
                raise ValueError("Expected a datastream name or a sequence of names.") from error
        if not names:
            raise ValueError("Select at least one datastream.")
        for name in names:
            if not isinstance(name, str) or name not in rates:
                raise ValueError(f"Datastream '{name}' is not available in the recording!")
        rate = _common_rate({name: rates[name] for name in names})
        if rate is None and len(names) > 1:
            raise ValueError(
                "All datastreams must have the same known sampling rate. Select a subset with datastreams=."
            )
        data = self._get_frame(names)
        return self._add_index(data, index, rate, start_time)

    def _get_frame(self, names):
        return pd.concat([self._data[name] for name in names], axis=1)

    def _add_index(self, data, index, rate, start_time):
        labels = {
            None: "n_samples",
            "time": "t",
            "utc": "utc",
            "utc_datetime": "date",
            "local_datetime": f"date ({self.timezone})",
        }
        if index not in labels:
            raise ValueError(f"Unsupported index {index!r}; expected one of {list(labels)}.")
        if index is None:
            data.index = pd.RangeIndex(len(data), name=labels[index])
        else:
            coordinates = self._coordinates(data.index, index, rate, start_time)
            if index == "local_datetime":
                coordinates = coordinates.tz_convert(self._local_timezone)
            data.index = coordinates.rename(labels[index])
        return data

    @property
    def _local_timezone(self):
        return self.timezone or "UTC"

    def _coordinates(self, raw, index, rate, start_time, /):
        if rate is None or not np.isfinite(rate) or rate <= 0:
            raise ValueError("The sampling rate must be finite and greater than zero.")
        if isinstance(raw, pd.DatetimeIndex):
            absolute = raw if raw.tz is not None else raw.tz_localize(self.timezone or "UTC")
            absolute = absolute.tz_convert("UTC")
            if index == "time":
                if absolute.empty:
                    return pd.Index([], dtype=float)
                origin = start_time if start_time is not None else absolute[0]
                if pd.isna(origin):
                    raise ValueError(_ORIGIN_ERROR)
                return (absolute - origin).total_seconds()
        else:
            relative = raw
            if not isinstance(raw, pd.TimedeltaIndex):
                relative = pd.to_timedelta(raw.to_numpy(dtype=float) / rate, unit="s")
            if index == "time":
                return relative.total_seconds()
            if start_time is None:
                raise ValueError("No recording start time available for an absolute time index.")
            absolute = start_time + relative
        if index == "utc":
            timestamps = absolute.as_unit("ns").asi8 / 1e9
            timestamps[absolute.isna()] = np.nan
            return pd.Index(timestamps)
        return absolute


class _SecondsRecording(BaseRecording):
    """Biopac and Fibion store elapsed seconds directly on each stream."""

    _start_time_unix: pd.Timestamp | None

    @property
    def start_time(self) -> pd.Timestamp | None:
        """Recording start as a timestamp, or None if unavailable."""
        return None if pd.isna(self._start_time_unix) else pd.Timestamp(self._start_time_unix)

    @property
    def start_time_unix(self) -> pd.Timestamp | None:
        """Deprecated start timestamp, retained until version 1.0."""
        _warn_alias("start_time_unix", "start_time")
        return self._start_time_unix

    def data_as_df(
        self,
        datastreams: str | Sequence[str] | None = None,
        index: str | None = None,
        start_time: str | datetime.datetime | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Return selected datastreams as one DataFrame without resampling.

        Parameters
        ----------
        datastreams : str or sequence of str, optional
            Exact stream names in output order. Defaults to all streams.
            Select streams with the same sampling rate.
        index : str, optional
            Sample numbers (None), elapsed seconds ("time"), Unix seconds ("utc"),
            UTC timestamps ("utc_datetime") or local timestamps ("local_datetime").
        start_time : str, datetime.datetime or pandas.Timestamp, optional
            Override the recording start for absolute indices.

        """
        return self._export(datastreams, index, self.start_time if start_time is None else start_time)

    @property
    def _local_timezone(self):
        return self.timezone

    def _coordinates(self, raw, index, _rate, start_time, /):
        if index == "time":
            return raw
        if start_time is None:
            raise ValueError("No start time available. Provide a custom start time using the 'start_time' parameter.")
        start = pd.Timestamp(start_time)
        if index == "utc":
            return raw + start.timestamp()
        return pd.to_timedelta(raw, unit="s") + start
