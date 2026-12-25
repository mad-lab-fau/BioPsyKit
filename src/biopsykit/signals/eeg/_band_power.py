"""Reusable EEG band power extraction based on Welch's method with explicit window coordinates."""

from collections.abc import Mapping, Sequence
from typing import ClassVar

import numpy as np
import pandas as pd
from tpcp import Algorithm, Parameter
from typing_extensions import Self

from biopsykit.utils.exceptions import InsufficientSignalDurationError

__all__ = ["DEFAULT_FREQ_BANDS", "EegBandPower"]

DEFAULT_FREQ_BANDS: dict[str, tuple[float, float]] = {
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 44),
}
"""Default EEG frequency bands in Hz (same definition as :meth:`EegProcessor.relative_band_energy`)."""


class EegBandPower(Algorithm):
    """Compute (relative) EEG band power in sliding Welch windows and report the window coordinates.

    The PSD is computed with :func:`mne.time_frequency.psd_array_welch` (``average=None``, i.e., one PSD per Welch
    window), the PSD bins of each band (``fmin <= f < fmax``) are summed, and the result is averaged over all columns
    (EEG channels) of the input. With ``relative=True`` (default) the band values of each window are divided by their
    sum over all bands. With the default parameters, the band power values are identical to those of
    :meth:`~biopsykit.signals.eeg.EegProcessor.relative_band_energy`; only the time axis differs
    (see below).

    The Welch windows are derived from the actual settings (window length ``n_per_seg`` samples, step
    ``n_per_seg - n_overlap`` samples) and the timestamps of the input samples:

    * ``start``: timestamp of the first sample of the window
    * ``end``: timestamp of the last sample of the window (inclusive)
    * ``center``: exact midpoint between ``start`` and ``end`` (computed in nanoseconds, so it is not rounded to the
      resolution of the input index; the returned timestamps have nanosecond resolution)

    The center is ``(n_per_seg - 1) / 2`` samples after ``start``. The time axis of
    :func:`scipy.signal.spectrogram` uses ``n_per_seg / 2`` samples (half a sample, i.e., ``0.5 / sampling_rate_hz``,
    later), because it refers to the window as an interval of ``n_per_seg`` sample periods.

    The timezone of the input index is preserved (a timezone-naive index stays naive). The coordinates are looked up
    in the index at the actual sample positions of each window. Consequently:

    * Gaps: if samples are missing from a window (e.g., a recording interruption), the window still consists of
      ``n_per_seg`` consecutive samples. Its power is computed as if the signal were continuous, and ``start``,
      ``center`` and ``end`` show the true (longer) time span. Gaps are neither detected nor flagged.
    * Sampling rate: ``sampling_rate_hz`` defines the frequency axis and the default ``n_overlap``. It is **not**
      compared to the spacing of the index. It is the responsibility of the caller to pass the true sampling rate;
      if it differs from the index spacing (e.g., data sampled at 256 Hz but declared as 250 Hz), the PSD frequencies
      are scaled by the ratio of the two rates, and the window coordinates still follow the index.

    Samples after the last full window are not analyzed (as in Welch's method).

    Missing data propagates as NaN: a window that contains a NaN sample in any channel is NaN in all bands, all other
    windows are unchanged. A missing timestamp (``NaT``) is handled in the same way: windows that contain a ``NaT``
    sample have NaN band power and ``NaT`` coordinates (``start``, ``center``, ``end``), all other windows are
    unchanged. The remaining timestamps must be strictly increasing. Infinite values raise a :class:`ValueError`.

    Parameters
    ----------
    freq_bands : dict, optional
        dictionary with names and ``(fmin, fmax)`` bounds (in Hz) of the frequency bands. ``fmin`` is inclusive,
        ``fmax`` is exclusive. By default (``None``): theta ``(4, 8)``, alpha ``(8, 13)``, beta ``(13, 30)``,
        gamma ``(30, 44)``.
    relative : bool, optional
        ``True`` to normalize the band power of each window by the sum over all bands, ``False`` to return the
        summed PSD values (unit of the input squared per Hz, summed over the PSD bins). Default: ``True``
    n_fft : int, optional
        number of FFT points, passed to :func:`mne.time_frequency.psd_array_welch`. Default: 256
    n_per_seg : int, optional
        number of samples per Welch window. ``None`` (default) uses ``n_fft``.
    n_overlap : int, optional
        number of overlapping samples between successive windows. ``None`` (default) uses
        ``int(0.9 * sampling_rate_hz)`` (the setting of ``EegProcessor``; note that this depends on the sampling rate,
        not on the window length).
    fmin : float, optional
        lower bound (in Hz) of the PSD frequencies that are computed. Default: 0.5
    fmax : float, optional
        upper bound (in Hz) of the PSD frequencies that are computed. ``None`` (default) uses the Nyquist frequency
        ``sampling_rate_hz / 2``.

    Attributes
    ----------
    band_power_ : :class:`~pandas.DataFrame`
        one row per Welch window, one column per frequency band. The index (name ``"time"``) holds the window
        center timestamps (same as ``windows_["center"]``).
    windows_ : :class:`~pandas.DataFrame`
        window coordinates, same row order as ``band_power_`` and index name ``"window"`` (0, 1, ...). Columns:
        ``start``, ``center``, ``end`` (timestamps, see above), ``start_sample`` (position of the first sample,
        inclusive) and ``end_sample`` (position after the last sample, exclusive).
    freqs_ : :class:`~numpy.ndarray`
        frequencies (in Hz) of the PSD bins used for the band power

    """

    _action_methods = "extract"

    freq_bands: Parameter[Mapping[str, Sequence[float]] | None]
    relative: Parameter[bool]
    n_fft: Parameter[int]
    n_per_seg: Parameter[int | None]
    n_overlap: Parameter[int | None]
    fmin: Parameter[float]
    fmax: Parameter[float | None]

    band_power_: pd.DataFrame
    windows_: pd.DataFrame
    freqs_: np.ndarray

    _COLUMNS: ClassVar[tuple[str, ...]] = ("start", "center", "end", "start_sample", "end_sample")

    def __init__(
        self,
        freq_bands: Mapping[str, Sequence[float]] | None = None,
        *,
        relative: bool = True,
        n_fft: int = 256,
        n_per_seg: int | None = None,
        n_overlap: int | None = None,
        fmin: float = 0.5,
        fmax: float | None = None,
    ):
        self.freq_bands = freq_bands
        self.relative = relative
        self.n_fft = n_fft
        self.n_per_seg = n_per_seg
        self.n_overlap = n_overlap
        self.fmin = fmin
        self.fmax = fmax

    def extract(self, data: pd.DataFrame, *, sampling_rate_hz: float) -> Self:
        """Compute the band power per Welch window.

        Parameters
        ----------
        data : :class:`~pandas.DataFrame`
            EEG data with a :class:`~pandas.DatetimeIndex` (strictly increasing, ``NaT`` allowed) and one column per
            channel. Nullable dtypes (e.g., ``Float64``) are supported, ``pd.NA`` is treated as NaN.
        sampling_rate_hz : float
            sampling rate of ``data`` in Hz

        Returns
        -------
        self
            the instance with the results in ``band_power_``, ``windows_`` and ``freqs_``

        Raises
        ------
        TypeError
            if ``data`` is not a :class:`~pandas.DataFrame`
        ImportError
            if ``mne`` is not installed (``pip install "biopsykit[mne]"``)
        ValueError
            if the index is not a :class:`~pandas.DatetimeIndex` with strictly increasing timestamps (ignoring
            ``NaT``), ``data`` has no column, contains infinite values, the sampling rate, the frequency bands or
            the Welch settings are invalid
        :class:`~biopsykit.utils.exceptions.InsufficientSignalDurationError`
            if ``data`` has fewer samples than one Welch window (derives from :class:`ValueError`)

        """
        try:
            from mne.time_frequency import psd_array_welch  # noqa: PLC0415
        except ImportError as error:
            raise ImportError("EegBandPower requires the 'biopsykit[mne]' extra.") from error

        freq_bands = self._get_freq_bands()
        values, index = self._validate_data(data, sampling_rate_hz)

        self._check_parameters()
        n_per_seg = self.n_fft if self.n_per_seg is None else self.n_per_seg
        n_overlap = int(0.9 * sampling_rate_hz) if self.n_overlap is None else self.n_overlap
        fmax = sampling_rate_hz / 2 if self.fmax is None else self.fmax
        if not 0 < n_per_seg <= self.n_fft:
            raise ValueError(f"'n_per_seg' ({n_per_seg}) must be positive and not larger than 'n_fft' ({self.n_fft}).")
        if not 0 <= n_overlap < n_per_seg:
            raise ValueError(f"'n_overlap' ({n_overlap}) must be in [0, 'n_per_seg' = {n_per_seg}).")
        n_samples = values.shape[0]
        if n_samples < n_per_seg:
            raise InsufficientSignalDurationError(
                f"'data' has {n_samples} samples, but one Welch window needs 'n_per_seg' = {n_per_seg} samples."
            )

        # window positions: same segmentation as scipy.signal.spectrogram, which is used by MNE
        step = n_per_seg - n_overlap
        n_windows = 1 + (n_samples - n_per_seg) // step
        start_samples = np.arange(n_windows) * step
        end_samples = start_samples + n_per_seg  # exclusive

        nan_mask = np.isnan(values)
        # NaN is propagated per window below. Zero-fill so that MNE does not set whole channels to NaN.
        raw_array = np.where(nan_mask, 0.0, values).T
        psds, freqs = psd_array_welch(
            raw_array,
            sfreq=sampling_rate_hz,
            fmin=self.fmin,
            fmax=fmax,
            n_fft=self.n_fft,
            n_per_seg=n_per_seg,
            n_overlap=n_overlap,
            average=None,
            verbose=0,
        )
        if psds.shape[-1] != n_windows:  # pragma: no cover
            raise RuntimeError(f"Expected {n_windows} Welch windows, but MNE returned {psds.shape[-1]}.")

        if nan_mask.any():
            # a window is invalid for a channel if any of its samples is NaN
            cum = np.vstack([np.zeros((1, nan_mask.shape[1]), dtype=int), np.cumsum(nan_mask, axis=0)])
            window_has_nan = (cum[end_samples] - cum[start_samples]) > 0  # (n_windows, n_channels)
            psds = np.where(window_has_nan.T[:, None, :], np.nan, psds)

        # a window is invalid if it contains a missing timestamp
        cum_nat = np.concatenate([[0], np.cumsum(index.isna())])
        window_has_nat = (cum_nat[end_samples] - cum_nat[start_samples]) > 0

        bands = []
        for fmin_band, fmax_band in freq_bands.values():
            psds_band = psds[:, (freqs >= fmin_band) & (freqs < fmax_band)]
            # sum over the frequency bins, mean over the channels -> (n_windows,)
            bands.append(psds_band.sum(axis=1).mean(axis=0))
        band_power = pd.DataFrame(np.array(bands).T, columns=list(freq_bands.keys()))
        band_power.loc[window_has_nat] = np.nan
        if self.relative:
            band_power = band_power.div(band_power.sum(axis=1), axis=0)

        start = index[start_samples]
        end = index[end_samples - 1]
        center = start + (end - start) / 2  # `index` has ns resolution, so the midpoint is not rounded to ms or us
        start, center, end = (x.where(~window_has_nat) for x in (start, center, end))
        windows = pd.DataFrame(
            {"start": start, "center": center, "end": end, "start_sample": start_samples, "end_sample": end_samples}
        )
        windows.index.name = "window"
        band_power.index = pd.DatetimeIndex(center, name="time")

        self.band_power_ = band_power
        self.windows_ = windows
        self.freqs_ = freqs
        return self

    def _get_freq_bands(self) -> dict[str, tuple[float, float]]:
        freq_bands = DEFAULT_FREQ_BANDS if self.freq_bands is None else self.freq_bands
        if len(freq_bands) == 0:
            raise ValueError("'freq_bands' must contain at least one band.")
        result = {}
        for name, bounds in freq_bands.items():
            if len(bounds) != 2:
                raise ValueError(f"Frequency band {name!r} must be given as (fmin, fmax), got {bounds!r}.")
            fmin, fmax = bounds
            if not fmin < fmax:
                raise ValueError(f"Frequency band {name!r} needs fmin < fmax, got {bounds!r}.")
            result[name] = (fmin, fmax)
        return result

    def _check_parameters(self) -> None:
        if not isinstance(self.relative, (bool, np.bool_)):
            raise TypeError(f"'relative' must be a bool, got {self.relative!r}.")
        for name in ("n_fft", "n_per_seg", "n_overlap"):
            value = getattr(self, name)
            if value is None and name != "n_fft":
                continue
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"'{name}' must be an integer, got {value!r}.")

    @staticmethod
    def _validate_data(data: pd.DataFrame, sampling_rate_hz: float) -> tuple[np.ndarray, pd.DatetimeIndex]:
        if sampling_rate_hz is None or not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
            raise ValueError(f"'sampling_rate_hz' must be a positive finite number, got {sampling_rate_hz!r}.")
        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"'data' must be a pandas DataFrame, got {type(data).__name__}.")
        if data.shape[1] == 0:
            raise ValueError("'data' must contain at least one channel column.")
        if not isinstance(data.index, pd.DatetimeIndex):
            raise ValueError(  # noqa: TRY004
                f"'data' needs a DatetimeIndex to derive window timestamps, got {type(data.index).__name__}."
            )
        valid_index = data.index[~data.index.isna()]
        if not valid_index.is_monotonic_increasing or not valid_index.is_unique:
            raise ValueError("The timestamps of 'data' must be strictly increasing (missing timestamps are allowed).")
        values = data.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(values).any():
            raise ValueError("'data' contains infinite values.")
        return values, data.index.as_unit("ns")
