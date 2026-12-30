"""Detection of respiration cycles in a respiration signal."""

import warnings
from itertools import pairwise

import numpy as np
import pandas as pd
import scipy.signal as ss
from tpcp import Algorithm, make_action_safe
from typing_extensions import Self

from biopsykit.signals.rsp._input import _as_real_array, _as_real_scalar

__all__ = ["RspCycleDetection"]

_CYCLE_COLUMNS = ["start_sample", "end_sample", "peak_sample", "trough_sample"]


class RspCycleDetection(Algorithm):
    """Detect respiration cycles (peak to peak) in a respiration signal.

    A cycle reaches from one respiration peak to the next one and contains exactly one trough. The detection is the
    one used by :meth:`~biopsykit.signals.rsp.RspProcessor.rsp_compute_rate`:

    1. Peaks are local maxima with a value of at least 0, troughs are local minima with a value of at most 0, each at
       least ``min_extrema_distance_s`` apart (:func:`scipy.signal.find_peaks`). The signal is therefore expected to
       oscillate around zero; no detrending or baseline correction is applied.
    2. Only peaks that are larger than ``peak_threshold_factor`` times the ``peak_threshold_percentile``-th
       percentile of all peak values are kept.
    3. Each pair of consecutive remaining peaks is a candidate cycle. It is a valid cycle if exactly one of the
       troughs of step 1 lies strictly between the two peaks.
    4. The trough of a valid cycle is the position of the smallest signal value in the cycle, which is not necessarily
       the trough found in step 1.

    Extrema positions are whole samples; they are not interpolated between samples.

    Signed integer signals are processed with their dtype, as by
    :meth:`~biopsykit.signals.rsp.RspProcessor.rsp_compute_rate`. Negating the smallest value of a signed dtype (e.g.,
    -32768 for ``int16``) overflows and yields the same value, so such a sample is not found as a trough. This
    limitation is kept for compatibility: at 1 Hz, ``[0, 2, -1, -32768, -1, 2, -1, 2, -1, 2, 0]`` gives 30.0 breaths
    per minute as ``int16``, but 23.75 as float. Convert the signal to float to avoid it.

    Parameters
    ----------
    min_extrema_distance_s : float, optional
        Minimal distance between two peaks (and between two troughs) in seconds. The product with the sampling rate
        must be at least 1 sample. Default: 1.0
    peak_threshold_factor : float, optional
        Factor of the percentile of the peak values that a peak must exceed. Default: 0.2
    peak_threshold_percentile : float, optional
        Percentile (0 to 100) of the peak values used for the threshold. Default: 75

    Examples
    --------
    >>> import numpy as np
    >>> from biopsykit.signals.rsp import RspCycleDetection, RspRateExtraction
    >>> sampling_rate_hz = 10.0
    >>> time_s = np.arange(0, 20, 1 / sampling_rate_hz)
    >>> signal = np.sin(2 * np.pi * 0.25 * time_s)
    >>> detection = RspCycleDetection().extract(rsp=signal, sampling_rate_hz=sampling_rate_hz)
    >>> detection.cycles_.to_numpy().tolist()
    [[10, 50, 10, 30], [50, 90, 50, 70], [90, 130, 90, 110], [130, 170, 130, 150]]
    >>> rate = RspRateExtraction().extract(
    ...     cycles=detection.cycles_,
    ...     sampling_rate_hz=sampling_rate_hz,
    ...     signal_length_samples=detection.signal_length_samples_,
    ... )
    >>> round(rate.respiration_rate_bpm_, 3)
    15.0

    """

    _action_methods = "extract"

    min_extrema_distance_s: float
    peak_threshold_factor: float
    peak_threshold_percentile: float

    cycles_: pd.DataFrame
    """One row per valid cycle with the nullable integer columns ``start_sample``, ``end_sample``, ``peak_sample``,
    and ``trough_sample``. All values are positions in samples relative to the start of the signal. A cycle is the
    half-open interval ``[start_sample, end_sample)``; it starts at its peak (``peak_sample`` equals
    ``start_sample``) and ``end_sample`` is the next peak. The index ``cycle_id`` numbers all candidate cycles of the
    signal, so a rejected candidate leaves a gap in the IDs.
    """
    signal_length_samples_: int
    """Length of the signal in samples."""

    def __init__(
        self,
        min_extrema_distance_s: float = 1.0,
        peak_threshold_factor: float = 0.2,
        peak_threshold_percentile: float = 75,
    ) -> None:
        self.min_extrema_distance_s = min_extrema_distance_s
        self.peak_threshold_factor = peak_threshold_factor
        self.peak_threshold_percentile = peak_threshold_percentile

    @make_action_safe
    def extract(self, *, rsp: pd.DataFrame | pd.Series | np.ndarray, sampling_rate_hz: float) -> Self:
        """Detect the respiration cycles of a respiration signal.

        Parameters
        ----------
        rsp : :class:`~pandas.DataFrame`, :class:`~pandas.Series`, or :class:`numpy.ndarray`
            1D respiration signal of real numbers (a dataframe must have exactly one column). Its index is not used.
            NaN, ``None``, ``pd.NA``, and masked values are missing values.
        sampling_rate_hz : float
            Sampling rate of the signal in Hz

        Returns
        -------
        self
            The results are stored in ``cycles_`` and ``signal_length_samples_``. If the signal contains missing
            values, ``cycles_`` is empty (gaps are not bridged) and a warning is raised. A complete signal without
            valid cycles (e.g., a constant one) gives an empty ``cycles_`` without a warning.

        Raises
        ------
        ValueError
            If the signal is not 1D, contains infinite values or anything else than real numbers and missing values
            (e.g., booleans, strings, complex numbers, or times), or if the sampling rate or a parameter is not a
            finite real number in its valid range

        """
        distance_samples, threshold_factor, threshold_percentile = self._check_parameters(sampling_rate_hz)
        signal = _as_signal(rsp)

        if np.isnan(signal).any():
            warnings.warn("The respiration signal contains missing values, no respiration cycles are detected.")
            cycles = _empty_cycles()
        else:
            cycles = _detect_cycles(signal, distance_samples, threshold_factor, threshold_percentile)

        self.cycles_ = cycles
        self.signal_length_samples_ = len(signal)
        return self

    def _check_parameters(self, sampling_rate_hz: float) -> tuple[float, float, float]:
        """Validate the parameters and return minimal extrema distance in samples, threshold factor, and percentile."""
        sampling_rate = _as_real_scalar(sampling_rate_hz, "sampling_rate_hz")
        if sampling_rate <= 0:
            raise ValueError(f"'sampling_rate_hz' must be a positive number, got {sampling_rate_hz!r}.")
        distance_samples = _as_real_scalar(self.min_extrema_distance_s, "min_extrema_distance_s") * sampling_rate
        if not (np.isfinite(distance_samples) and distance_samples >= 1):
            raise ValueError("'min_extrema_distance_s' times 'sampling_rate_hz' must be at least 1 sample.")
        factor = _as_real_scalar(self.peak_threshold_factor, "peak_threshold_factor")
        if factor < 0:
            raise ValueError(f"'peak_threshold_factor' must be at least 0, got {self.peak_threshold_factor!r}.")
        percentile = _as_real_scalar(self.peak_threshold_percentile, "peak_threshold_percentile")
        if not 0 <= percentile <= 100:
            raise ValueError(
                f"'peak_threshold_percentile' must be between 0 and 100, got {self.peak_threshold_percentile!r}."
            )
        return distance_samples, factor, percentile


def _as_signal(rsp: pd.DataFrame | pd.Series | np.ndarray) -> np.ndarray:
    """Return the signal as 1D signed integer or float array (missing values as NaN) and validate it."""
    if isinstance(rsp, pd.DataFrame):
        if rsp.shape[1] != 1:
            raise ValueError("Only 1-d dataframes allowed!")
        rsp = rsp.iloc[:, 0]
    signal = _as_real_array(rsp, "The respiration signal")
    if signal.ndim != 1:
        raise ValueError(f"The respiration signal must be 1-d, got {signal.ndim} dimensions.")
    if np.isinf(signal).any():
        raise ValueError("The respiration signal must not contain infinite values.")
    return signal


def _empty_cycles() -> pd.DataFrame:
    return _cycles_dataframe([], [], [], [])


def _cycles_dataframe(cycle_ids: list, starts: list, ends: list, troughs: list) -> pd.DataFrame:
    return pd.DataFrame(
        dict(zip(_CYCLE_COLUMNS, [starts, ends, starts, troughs], strict=True)),
        index=pd.Index(cycle_ids, name="cycle_id", dtype="int64"),
        columns=_CYCLE_COLUMNS,
    ).astype("Int64")


def _detect_cycles(
    signal: np.ndarray, distance_samples: float, threshold_factor: float, threshold_percentile: float
) -> pd.DataFrame:
    """Detect valid respiration cycles without input validation.

    Shared with :meth:`~biopsykit.signals.rsp.RspProcessor.rsp_compute_rate`, whose results must not change.
    """
    maxima = ss.find_peaks(signal, height=0, distance=distance_samples)[0]
    minima = ss.find_peaks(-1 * signal, height=0, distance=distance_samples)[0]
    # no peaks (e.g., constant signal): no respiration cycle
    if maxima.size == 0:
        return _empty_cycles()
    threshold = threshold_factor * np.percentile(signal[maxima], threshold_percentile)
    maxima = maxima[signal[maxima] > threshold]

    cycle_ids, starts, ends, troughs = [], [], [], []
    for cycle_id, (start, end) in enumerate(pairwise(maxima)):
        # valid cycles contain exactly one minimum
        if np.count_nonzero((minima > start) & (minima < end)) != 1:
            continue
        cycle_ids.append(cycle_id)
        starts.append(start)
        ends.append(end)
        troughs.append(start + np.argmin(signal[start:end]))
    return _cycles_dataframe(cycle_ids, starts, ends, troughs)
