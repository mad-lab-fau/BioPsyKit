"""Computation of the respiration rate from respiration cycles."""

import numbers

import neurokit2 as nk
import numpy as np
import pandas as pd
from tpcp import Algorithm, make_action_safe
from typing_extensions import Self

from biopsykit.signals.rsp._input import _as_real_array, _as_real_scalar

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

    """

    _action_methods = "extract"

    respiration_rate_bpm_: float
    """Respiration rate in breaths per minute. NaN if there are fewer than two cycles (no warning) or if a peak or
    trough position is missing.
    """

    @make_action_safe
    def extract(self, *, cycles: pd.DataFrame, sampling_rate_hz: float, signal_length_samples: int) -> Self:
        """Compute the respiration rate.

        Parameters
        ----------
        cycles : :class:`~pandas.DataFrame`
            Respiration cycles with the columns ``peak_sample`` and ``trough_sample`` (positions in samples), one row
            per cycle in temporal order, e.g., ``cycles_`` of :class:`~biopsykit.signals.rsp.RspCycleDetection`. Each
            trough must lie after the peak of its row and before the peak of the next row. Cycles do not have to be
            adjacent.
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
            If the sampling rate or signal length is invalid, ``cycles`` is not a dataframe with exactly one column of
            each name, or the positions are not real numbers, infinite, not whole numbers, outside the signal, or not
            in the order peak, trough, next peak

        """
        sampling_rate = _as_real_scalar(sampling_rate_hz, "sampling_rate_hz")
        if sampling_rate < 1:
            raise ValueError(f"'sampling_rate_hz' must be a number of at least 1, got {sampling_rate_hz!r}.")
        if (
            not isinstance(signal_length_samples, numbers.Integral)
            or isinstance(signal_length_samples, bool | np.timedelta64)
            or signal_length_samples < 0
        ):
            raise ValueError(f"'signal_length_samples' must be a non-negative integer, got {signal_length_samples!r}.")
        extrema = _check_cycles(cycles, signal_length_samples)

        rate = np.nan
        # a rate is computed from the distance between cycles, so at least two are needed
        if len(cycles) >= 2 and not any(np.isnan(positions).any() for positions in extrema):
            peaks, troughs = (positions.astype("int64") for positions in extrema)
            rate = float(_compute_rate(peaks, troughs, sampling_rate, signal_length_samples))

        self.respiration_rate_bpm_ = rate
        return self


def _check_cycles(cycles: pd.DataFrame, signal_length_samples: int) -> list[np.ndarray]:
    """Validate the cycle table and return peak and trough positions (missing values as NaN)."""
    if not isinstance(cycles, pd.DataFrame):
        raise ValueError(f"'cycles' must be a DataFrame, got {type(cycles).__name__}.")  # noqa: TRY004
    columns = cycles.columns.tolist()
    invalid_columns = [col for col in _EXTREMA_COLUMNS if columns.count(col) != 1]
    if invalid_columns:
        raise ValueError(f"'cycles' must have exactly one column of each name in {invalid_columns}.")

    extrema = [_check_positions(cycles[col], col, signal_length_samples) for col in _EXTREMA_COLUMNS]
    # peak, trough, next peak, ...: missing positions do not restrict the order of the observed ones
    ordered = np.column_stack(extrema).ravel()
    if (np.diff(ordered[~np.isnan(ordered)]) <= 0).any():
        raise ValueError("'cycles' positions must be strictly increasing in the order peak, trough, next peak.")
    return extrema


def _check_positions(positions: pd.Series, name: str, signal_length_samples: int) -> np.ndarray:
    """Return sample positions as float array (missing values as NaN) and validate the observed values."""
    values = _as_real_array(positions, f"'{name}'").astype(float)
    observed = values[~np.isnan(values)]
    if not (np.isfinite(observed).all() and (observed == np.round(observed)).all()):
        raise ValueError(f"'{name}' must contain whole, finite sample positions.")
    if (observed < 0).any() or (observed >= signal_length_samples).any():
        raise ValueError(f"'{name}' must lie within the signal of {signal_length_samples} samples.")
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
