"""Module for loading and processing Task Force Monitor (TFM) data."""

from collections.abc import Sequence
from itertools import pairwise
from typing import ClassVar

import numpy as np
import pandas as pd
from scipy.io import loadmat

from biopsykit.io._recording import BaseRecording
from biopsykit.utils._deprecation import _renamed_attribute_getter
from biopsykit.utils._types_internal import path_t

__all__ = ["TFMRecording"]

__getattr__ = _renamed_attribute_getter(__name__, {"TFMDataset": "TFMRecording"})


class TFMRecording(BaseRecording):
    """Class for loading and processing Task Force Monitor (TFM) data."""

    CHANNEL_MAPPING: ClassVar[dict[str, str]] = {"ecg_1": "rawECG1", "ecg_2": "rawECG2", "icg_der": "rawICG"}
    SAMPLING_RATES_HZ: ClassVar[dict[str, float]] = {"ecg_1": 1000, "ecg_2": 1000, "icg_der": 500}

    # name of each phase and the rows it covers in each channel, in recording order
    _phases: list[tuple[str, dict[str, slice]]]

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
        super().__init__(data_dict, sampling_rate_dict, tz=tz)
        self._phases = []
        self._set_channel_attributes()

    @property
    def phases(self) -> list[str]:
        """Names of the recorded phases in recording order. Names can occur more than once."""
        return [name for name, _ in self._phases]

    @classmethod
    def from_mat_file(
        cls,
        path: path_t,
        tz: str | None = "Europe/Berlin",
    ):
        """Load a TFM recording from a .mat file.

        The file stores each signal in phases (e.g., "Ruhe", "Valsalva"). The phases are joined in recording order and
        placed on one time axis by their clock times, so that pauses between phases remain visible as gaps. All samples
        are kept: the end of a phase can overlap with the start of the next one by a few samples, which leads to
        repeated time points.

        The file contains the clock time, but not the date of the recording. Therefore, ``start_time`` is None and only
        ``index=None`` and ``index="time"`` are available in :meth:`data_as_df`.

        Parameters
        ----------
        path : str or :class:`~pathlib.Path`
            Path to the .mat file.
        tz : str, optional
            Timezone of the data. Default: "Europe/Berlin"

        Raises
        ------
        ValueError
            If the phases of the signals do not match the phase information in the file.

        """
        data = loadmat(path, struct_as_record=False, squeeze_me=True)
        signals = {}
        for channel, name in cls.CHANNEL_MAPPING.items():
            signal = np.asarray(getattr(data["RAW_SIGNALS"], name))
            # phases are stored in a cell array; a single phase is squeezed to its samples
            signals[channel] = [np.atleast_1d(s) for s in signal] if signal.dtype == object else [np.atleast_1d(signal)]

        names, starts = cls._extract_phases(data.get("IV"), {len(signal) for signal in signals.values()})

        data_dict = {}
        phases = [(name, {}) for name in names]
        for channel, signal in signals.items():
            elapsed = [
                start + pd.to_timedelta(np.arange(len(s)) / cls.SAMPLING_RATES_HZ[channel], unit="s")
                for start, s in zip(starts, signal, strict=True)
            ]
            index = pd.TimedeltaIndex(np.concatenate(elapsed), name="t")
            data_dict[channel] = pd.DataFrame({channel: np.concatenate(signal)}, index=index)
            stops = np.cumsum([len(s) for s in signal]).tolist()
            for (_, rows), start, stop in zip(phases, [0, *stops], stops, strict=False):
                rows[channel] = slice(start, stop)

        recording = cls(data_dict=data_dict, tz=tz, sampling_rate_dict=dict(cls.SAMPLING_RATES_HZ))
        recording._phases = phases
        return recording

    @staticmethod
    def _extract_phases(intervals, n_phases: set[int]) -> tuple[list[str], list[pd.Timedelta]]:
        """Return the names of the phases and their start relative to the first phase."""
        if intervals is None:
            if n_phases != {1}:
                raise ValueError("The file contains several phases per signal, but no phase information ('IV').")
            return [], [pd.Timedelta(0)]
        names = [str(name) for name in np.atleast_1d(intervals.Name)]
        # The last interval can be a marker for the end of the recording, which has no signal.
        if len(n_phases) != 1 or not n_phases <= {len(names), len(names) - 1}:
            raise ValueError(
                f"The number of phases per signal {sorted(n_phases)} does not match the {len(names)} intervals in 'IV'."
            )
        n = n_phases.pop()
        # "Reltime" omits pauses of the recording, "AbsTime" (clock time without date) does not.
        clock = [pd.to_timedelta(str(time)) for time in np.atleast_1d(intervals.AbsTime)[:n]]
        starts = [pd.Timedelta(0)]
        for previous, current in pairwise(clock):
            # recording past midnight
            days = pd.Timedelta(days=1 if current < previous else 0)
            starts.append(starts[-1] + current - previous + days)
        return names[:n], starts

    def data_as_df(
        self,
        index: str | None = None,
        *,
        datastreams: str | Sequence[str] | None = None,
        phase: str | None = None,
    ) -> pd.DataFrame:
        """Return selected TFM channels at their common sampling rate.

        Parameters
        ----------
        index : str, optional
            Sample numbers (None), elapsed seconds ("time"), Unix seconds ("utc"),
            UTC timestamps ("utc_datetime") or local timestamps ("local_datetime").
        datastreams : str or sequence of str, optional
            Exact channel names in output order. ECG and ICG have different sampling rates
            and cannot be combined. Defaults to all channels.
        phase : str, optional
            Name of the phase to return, see :attr:`phases`. All phases with this name are returned. Elapsed
            seconds still refer to the start of the recording. Defaults to the whole recording.

        """
        recording = self if phase is None else self._select_phase(phase)
        return super(TFMRecording, recording).data_as_df(index=index, datastreams=datastreams)

    def _select_phase(self, phase: str) -> "TFMRecording":
        selected = [rows for name, rows in self._phases if name == phase]
        if not selected:
            raise ValueError(f"Phase '{phase}' is not available in the recording! Available phases: {self.phases}.")
        data_dict = {name: pd.concat([data.iloc[rows[name]] for rows in selected]) for name, data in self._data.items()}
        return TFMRecording(data_dict, self._sampling_rate, tz=self._tz)
