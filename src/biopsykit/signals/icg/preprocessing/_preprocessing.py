"""ICG preprocessing algorithms."""

import datetime
import math
from numbers import Real
from typing import ClassVar

import numpy as np
import pandas as pd
from scipy import signal
from tpcp import Algorithm, Parameter

from biopsykit.utils.array_handling import sanitize_input_dataframe_1d
from biopsykit.utils.dtypes import is_icg_raw_dataframe
from biopsykit.utils.exceptions import InsufficientSignalDurationError

_SAVGOL_WINDOW_LENGTH = 61


def _validate_icg_sampling_rate_hz(value: object) -> float:
    """Return ``value`` as float if it is a finite positive real number (booleans and date/time values are invalid)."""
    message = f"Invalid ICG sampling rate: expected a finite positive real number in Hz, got {value!r}."
    if not isinstance(value, Real) or isinstance(
        value, (bool, np.bool_, np.datetime64, np.timedelta64, datetime.date, datetime.timedelta)
    ):
        raise ValueError(message)  # noqa: TRY004
    try:
        rate = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(message)
    return rate


def _numpy_float_dtype(dtype: object) -> np.dtype:
    """Return the NumPy float dtype (float32 or float64) matching a pandas/NumPy dtype, float64 for all others.

    Nullable pandas dtypes ``Float32`` and ``Float64`` map to ``float32`` and ``float64``.
    """
    numpy_dtype = getattr(dtype, "numpy_dtype", dtype)
    if pd.api.types.is_float_dtype(dtype) and np.dtype(numpy_dtype) in (np.dtype(np.float32), np.dtype(np.float64)):
        return np.dtype(numpy_dtype)
    return np.dtype(np.float64)


def _savgol_filter_nan_safe(icg: pd.Series) -> np.ndarray:
    """Apply the Savitzky-Golay filter (window 61, polyorder 3, ``mode="interp"``) and propagate NaN locally.

    Finite input is passed to :func:`scipy.signal.savgol_filter` unchanged. Otherwise, NaN samples are replaced by 0 and
    exactly the outputs that depend on a NaN sample are set to NaN, independent of the NumPy/SciPy version (newer
    versions raise for NaN in the polynomial fit of the edges). With ``mode="interp"``, SciPy computes
    the interior outputs ``[30, n - 31]`` by convolution with the window ``[i - 30, i + 30]``, the first 30 outputs
    from a polynomial fit of the first 61 samples, and the last 30 outputs from a fit of the last 61 samples.
    """
    values = icg.to_numpy(dtype=_numpy_float_dtype(icg.dtype), na_value=np.nan)
    nan_mask = np.isnan(values)
    if not nan_mask.any():
        return signal.savgol_filter(icg, window_length=_SAVGOL_WINDOW_LENGTH, polyorder=3)

    window = _SAVGOL_WINDOW_LENGTH
    half = window // 2
    clean_signal = signal.savgol_filter(
        np.where(nan_mask, values.dtype.type(0), values), window_length=window, polyorder=3
    )
    n = len(values)

    affected = np.convolve(nan_mask.astype(int), np.ones(window, dtype=int), mode="same") > 0
    affected[:half] = nan_mask[:window].any()
    affected[n - half :] = nan_mask[n - window :].any()
    clean_signal[affected] = np.nan
    return clean_signal


class IcgPreprocessingBandpass(Algorithm):
    """Preprocessing algorithm for ICG signals using a band-pass filter.

    This algorithm applies a band-pass filter to the ICG signal to clean it from noise.

    Parameters
    ----------
    method : str, optional
        Method to use for filtering. Can be one of {"butterworth", "elliptic", "savgol"}. Default: "butterworth"

    Attributes
    ----------
    icg_clean_ : :class:`~pandas.DataFrame`
        Cleaned ICG signal

    """

    _action_methods = "clean"

    PREPROCESSING_METHODS: ClassVar[tuple[str, ...]] = ("butterworth", "elliptic", "savgol")

    # Fixed minimums, identical for all methods. They cover the filter limits measured with SciPy (see ``clean``).
    MIN_DURATION_S: ClassVar[float] = 1.0
    MIN_SAMPLING_RATE_HZ: ClassVar[float] = 100.0

    method: Parameter[str]

    icg_clean_: pd.DataFrame

    def __init__(self, method: str = "butterworth"):
        """Initialize new ``IcgPreprocessingBandpass`` instance.

        Parameters
        ----------
        method : str, optional
            Method to use for filtering. Can be one of {"butterworth", "elliptic", "savgol"}. Default: "butterworth"

        """
        self.method = method

    def _set_all_nan_result(self, icg: pd.Series) -> None:
        """Store an all-NaN result with the index of ``icg`` and its floating dtype (float64 otherwise)."""
        dtype = _numpy_float_dtype(icg.dtype)
        self.icg_clean_ = pd.DataFrame({"icg_der": np.full(len(icg), np.nan, dtype=dtype)}, index=icg.index)

    def clean(self, *, icg: pd.DataFrame, sampling_rate_hz: float):
        """Clean ICG signal using a band-pass filter.

        Parameters
        ----------
        icg : :class:`~pandas.DataFrame`
            pandas DataFrame containing the raw ICG signal
        sampling_rate_hz : float
            Sampling rate of the ICG signal in Hz. Must be at least ``MIN_SAMPLING_RATE_HZ`` (100 Hz).

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If ``sampling_rate_hz`` is not a finite positive real number (booleans are rejected), if it is below
            ``MIN_SAMPLING_RATE_HZ`` (100 Hz), or if the filter type is not one of
            {"butterworth", "elliptic", "savgol"}
        InsufficientSignalDurationError
            If the signal has fewer than ``ceil(MIN_DURATION_S * sampling_rate_hz)`` samples (at least 1 s).
            :class:`~biopsykit.utils.exceptions.InsufficientSignalDurationError` is a ``ValueError``.

        Notes
        -----
        All methods share the same fixed minimums, which are class-level constants: a signal of at least
        ``MIN_DURATION_S = 1.0`` s and a sampling rate of at least ``MIN_SAMPLING_RATE_HZ = 100.0`` Hz. They cover the
        limits of the individual filters, measured with SciPy (independent of the sampling rate unless noted):

        * ``butterworth`` (order 4, 0.5-25 Hz): at least 28 samples and a sampling rate above 50 Hz
        * ``elliptic`` (order 2, 0.75-40 Hz): at least 16 samples and a sampling rate above 80 Hz
        * ``savgol`` (window 61, polyorder 3): at least 61 samples

        ``icg`` is validated first (as for ECG), then ``sampling_rate_hz``, ``method`` and the minimum sampling
        rate. Empty input then returns an empty ``icg_clean_`` frame (as for ECG). An entirely NaN signal that is
        shorter than the minimum duration returns NaN of the same length and dtype instead of raising (missing data).
        ``savgol`` handles missing values locally and identically on all NumPy/SciPy versions (recent versions
        reject NaN in the edge fit of ``savgol_filter``): fully finite signals go through ``savgol_filter``
        unchanged, an entirely NaN signal returns NaN of the same dtype without filtering, and for partly NaN signals
        exactly the outputs that depend on a NaN sample are NaN (interior outputs whose window of 61 samples contains
        a NaN; the first 30 outputs if a NaN lies in the first 61 samples; the last 30 outputs if a NaN lies in the
        last 61 samples). All other outputs are unchanged. For ``butterworth`` and ``elliptic``, NaN samples spread
        to the whole output (``sosfiltfilt``), as before. All finite output values of signals that are long enough are
        bit-identical to the previous implementation; only the sign bit of NaN values may differ (entirely NaN
        ``savgol`` input). Nullable ``Float32``/``Float64`` input behaves like the NumPy float dtypes.

        """
        is_icg_raw_dataframe(icg)
        icg = sanitize_input_dataframe_1d(icg, column="icg_der")
        icg = icg.iloc[:, 0]

        rate = _validate_icg_sampling_rate_hz(sampling_rate_hz)
        if self.method not in self.PREPROCESSING_METHODS:
            raise ValueError("Filter type can only be 'butterworth', 'elliptic', or 'savgol'")
        if rate < self.MIN_SAMPLING_RATE_HZ:
            raise ValueError(
                f"Sampling rate {rate:.10g} Hz is too low for ICG preprocessing with method '{self.method}'. "
                f"The minimum is {self.MIN_SAMPLING_RATE_HZ:g} Hz."
            )

        if icg.empty:
            self.icg_clean_ = pd.DataFrame(index=icg.index, columns=["icg_der"])
            return self

        min_samples = math.ceil(self.MIN_DURATION_S * rate)
        if len(icg) < min_samples:
            if icg.isna().all():
                # Missing data, not a too-short signal: return NaN (input dtype kept) without filtering.
                self._set_all_nan_result(icg)
                return self
            raise InsufficientSignalDurationError(
                f"Signal has {len(icg)} samples at {rate:.10g} Hz, but ICG preprocessing with method '{self.method}' "
                f"requires at least {self.MIN_DURATION_S:g} s ({min_samples} samples)."
            )

        if self.method == "butterworth":
            sos = signal.butter(N=4, Wn=[0.5, 25], btype="bandpass", output="sos", fs=sampling_rate_hz)
            clean_signal = signal.sosfiltfilt(sos, icg)
        elif self.method == "elliptic":
            rp = 1.0
            rs = 80.0
            sos = signal.ellip(
                N=2, rp=rp, rs=rs, Wn=[0.75, 40], btype="bandpass", output="sos", fs=sampling_rate_hz, analog=False
            )
            clean_signal = signal.sosfiltfilt(sos, icg)
        else:  # savgol (Savitzky-Golay filter, for high frequency noise?!)
            if icg.isna().all():
                # Newer NumPy/SciPy versions reject NaNs in the edge fit of savgol_filter; entirely missing data must
                # not raise, so return NaN without filtering (dtype of the input is kept).
                self._set_all_nan_result(icg)
                return self
            clean_signal = _savgol_filter_nan_safe(icg)

        self.icg_clean_ = pd.DataFrame(clean_signal, index=icg.index, columns=["icg_der"])
        return self
