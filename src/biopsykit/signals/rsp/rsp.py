"""Module for processing Respiration data."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from biopsykit.signals._base import _BaseProcessor
from biopsykit.signals.rsp._cycle_detection import _detect_cycles
from biopsykit.signals.rsp._rate_extraction import _compute_rate
from biopsykit.utils.array_handling import sanitize_input_1d

__all__ = ["RspProcessor"]


class RspProcessor(_BaseProcessor):
    """Class for processing Respiration data."""

    def __init__(
        self,
        data: pd.DataFrame | dict[str, pd.DataFrame],
        sampling_rate: float | None = None,
        time_intervals: pd.Series | dict[str, Sequence[str]] | None = None,
        include_start: bool | None = False,
    ):
        """Initialize an ``RspProcessor`` instance.

        You can either pass a data dictionary 'data_dict' containing Respiration data or dataframe containing
        Respiration data. For the latter, you can additionally supply time information via ``time_intervals`` parameter
        to automatically split the data into single phases.


        Parameters
        ----------
        data : :class:`~pandas.DataFrame` or dict
            dataframe (or dict of such) with Respiration data
        sampling_rate : float, optional
            sampling rate of recorded data
        time_intervals : dict or :class:`~pandas.Series`, optional
            time intervals indicating how ``data`` should be split.
            Can either be a :class:`~pandas.Series` with the `start` times of the single phases
            (the phase names are then derived from the index) or a dictionary with tuples indicating
            `start` and `end` times of phases (the phase names are then derived from the dict keys).
            Default: ``None`` (data is not split further)
        include_start : bool, optional
            ``True`` to include the data from the beginning of the recording to the first time interval as the
            first phase (then named ``Start``), ``False`` otherwise. Default: ``False``

        """
        super().__init__(
            data=data, sampling_rate=sampling_rate, time_intervals=time_intervals, include_start=include_start
        )

    @classmethod
    def rsp_compute_rate(cls, rsp_signal: pd.DataFrame, sampling_rate: float | None = 256.0) -> float:
        """Compute respiration rate for given interval from respiration signal.

        This is a shortcut for :class:`~biopsykit.signals.rsp.RspCycleDetection` (default parameters) followed by
        :class:`~biopsykit.signals.rsp.RspRateExtraction`; see there for the algorithm and its limitations. Unlike the
        algorithms, this method does not validate its input: missing values are not detected, and the rate can then be
        a finite number that bridges the gap. Use the algorithms for signals that may contain missing values.

        Parameters
        ----------
        rsp_signal : :class:`~pandas.DataFrame`
            Raw respiration signal (1D). Can be a 'true' respiration signal (e.g. from bioimpedance or Radar)
            or an 'estimated' respiration signal (e.g. from ECG-derived respiration)
        sampling_rate : float, optional
            Sampling rate of recorded data


        Returns
        -------
        float
            Respiration rate during the given interval in bpm (breaths per minute)


        References
        ----------
        Schäfer, A., & Kratky, K. W. (2008). Estimation of Breathing Rate from Respiratory Sinus Arrhythmia:
        Comparison of Various Methods. *Annals of Biomedical Engineering*, 36(3), 476-485.
        https://doi.org/10.1007/s10439-007-9428-1


        Examples
        --------
        >>> import neurokit2 as nk
        >>> from biopsykit.signals.rsp import RspProcessor
        >>> # ``pipeline`` is an EcgProcessingPipeline that was run on an ECG recording with `sampling_rate_hz`
        >>> # Extract respiration signal estimated from ECG (ECG-derived respiration, EDR) using NeuroKit2
        >>> rsp_signal = nk.ecg_rsp(pipeline.ecg_processed_["heart_rate_bpm"], sampling_rate=sampling_rate_hz)
        >>> # Compute respiration rate from respiration signal
        >>> rsp_rate = RspProcessor.rsp_compute_rate(rsp_signal, sampling_rate=sampling_rate_hz)

        """
        rsp_signal = sanitize_input_1d(rsp_signal)
        # fixed parameters of RspCycleDetection (minimal distance between extrema: 1 second). The private functions are
        # used directly because the algorithms validate their input and do not bridge missing values.
        cycles = _detect_cycles(rsp_signal, sampling_rate, 0.2, 75)
        # a rate is computed from the distance between cycles, so at least two are needed
        if len(cycles) < 2:
            return np.nan
        return _compute_rate(
            cycles["peak_sample"].to_numpy(dtype="int64"),
            cycles["trough_sample"].to_numpy(dtype="int64"),
            sampling_rate,
            len(rsp_signal),
        )
