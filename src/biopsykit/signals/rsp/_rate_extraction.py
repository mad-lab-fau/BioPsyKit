"""Computation of the respiration rate from respiration cycles."""

import neurokit2 as nk
import numpy as np
import pandas as pd
from tpcp import Algorithm, make_action_safe
from typing_extensions import Self

__all__ = ["RspRateExtraction"]

_EXTREMA_COLUMNS = ["peak_sample", "trough_sample"]


class RspRateExtraction(Algorithm):
    """Compute the mean respiration rate from detected respiration cycles.

    The computation is the one used by :meth:`~biopsykit.signals.rsp.RspProcessor.rsp_compute_rate`: instantaneous
    rates are computed from the distances between the peaks of consecutive rows of ``cycles``, linearly interpolated
    to ``signal_length_samples`` equidistant points between the first and the second to last peak. The same is done
    for the troughs, and the result is the mean of both interpolated series.

    Known limitations, kept for compatibility with previously computed results:

    * The sampling rate is truncated to an integer. For fractional sampling rates, the rate is scaled by
      ``int(sampling_rate_hz) / sampling_rate_hz`` (e.g., about 4 % too low at 12.5 Hz).
    * Distances are taken between consecutive *valid* cycles. If a cycle between them was rejected, the distance spans
      more than one breath and lowers the rate.
    * The last cycle only ends the last distance; its own duration does not enter the rate.

    Attributes
    ----------
    respiration_rate_bpm_ : float
        Respiration rate in breaths per minute. NaN if there are fewer than two cycles or if a peak or trough
        position is missing.

    """

    _action_methods = "extract"

    respiration_rate_bpm_: float

    @make_action_safe
    def extract(self, *, cycles: pd.DataFrame, sampling_rate_hz: float, signal_length_samples: int) -> Self:
        """Compute the respiration rate.

        Parameters
        ----------
        cycles : :class:`~pandas.DataFrame`
            Respiration cycles with the columns ``peak_sample`` and ``trough_sample`` (positions in samples,
            increasing), e.g., ``cycles_`` of :class:`~biopsykit.signals.rsp.RspCycleDetection`
        sampling_rate_hz : float
            Sampling rate of the signal in Hz, at least 1
        signal_length_samples : int
            Length of the signal the cycles were detected in, e.g., ``signal_length_samples_`` of
            :class:`~biopsykit.signals.rsp.RspCycleDetection`

        Returns
        -------
        self
            The result is stored in ``respiration_rate_bpm_``

        Raises
        ------
        ValueError
            If the sampling rate or signal length is invalid, a column is missing, or the positions are infinite, not
            whole numbers, not strictly increasing, or outside the signal

        """
        if not (np.isfinite(sampling_rate_hz) and sampling_rate_hz >= 1):
            raise ValueError(f"'sampling_rate_hz' must be a number of at least 1, got {sampling_rate_hz!r}.")
        if not isinstance(signal_length_samples, int | np.integer) or signal_length_samples < 0:
            raise ValueError(f"'signal_length_samples' must be a non-negative integer, got {signal_length_samples!r}.")
        missing_columns = [col for col in _EXTREMA_COLUMNS if col not in cycles.columns]
        if missing_columns:
            raise ValueError(f"'cycles' is missing the columns {missing_columns}.")

        extrema = [_check_positions(cycles[col], col, signal_length_samples) for col in _EXTREMA_COLUMNS]

        rate = np.nan
        # a rate is computed from the distance between cycles, so at least two are needed
        if len(cycles) >= 2 and not any(np.isnan(positions).any() for positions in extrema):
            peaks, troughs = (positions.astype("int64") for positions in extrema)
            rate = float(_compute_rate(peaks, troughs, sampling_rate_hz, signal_length_samples))

        self.respiration_rate_bpm_ = rate
        return self


def _check_positions(positions: pd.Series, name: str, signal_length_samples: int) -> np.ndarray:
    """Return sample positions as float array (missing values as NaN) and validate the observed values."""
    values = positions.to_numpy(dtype=float, na_value=np.nan)
    observed = values[~np.isnan(values)]
    if not (np.isfinite(observed).all() and (observed == np.round(observed)).all()):
        raise ValueError(f"'{name}' must contain whole, finite sample positions.")
    if (observed < 0).any() or (observed >= signal_length_samples).any():
        raise ValueError(f"'{name}' must lie within the signal of {signal_length_samples} samples.")
    if (np.diff(observed) <= 0).any():
        raise ValueError(f"'{name}' must be strictly increasing.")
    return values


def _compute_rate(peaks: np.ndarray, troughs: np.ndarray, sampling_rate: float, signal_length: int) -> float:
    """Compute the mean respiration rate of at least two cycles without input validation.

    Shared with :meth:`~biopsykit.signals.rsp.RspProcessor.rsp_compute_rate`, whose results must not change.
    """
    rates = [_interpolated_rate(extrema, int(sampling_rate), signal_length) for extrema in (peaks, troughs)]
    return np.concatenate(rates).mean()


def _interpolated_rate(extrema: np.ndarray, sampling_rate: int, desired_length: int) -> np.ndarray:
    """Compute the continuous respiration rate from the distances between extrema."""
    rate_raw = (sampling_rate * 60) / np.ediff1d(extrema)
    # remove last sample
    x_old = extrema[:-1]
    x_new = np.linspace(x_old[0], x_old[-1], desired_length)
    return nk.signal_interpolate(x_old, rate_raw, x_new, method="linear")
