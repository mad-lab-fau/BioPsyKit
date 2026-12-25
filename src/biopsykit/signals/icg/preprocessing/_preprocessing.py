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


def _to_dense_float_array(icg: pd.Series) -> np.ndarray:
    """Return the values of ``icg`` as dense NumPy array with missing values as NaN.

    NumPy float dtypes (including float16 and non-native byte order) are kept, nullable ``Float32``/``Float64`` and
    sparse float dtypes are converted to the corresponding NumPy float dtype, and all other dtypes to float64 (which is
    what the SciPy filters would do with them).
    """
    dtype = icg.dtype
    if isinstance(dtype, pd.SparseDtype):
        dtype = dtype.subtype
    dtype = getattr(dtype, "numpy_dtype", dtype)
    if not (isinstance(dtype, np.dtype) and dtype.kind == "f"):
        dtype = np.dtype(np.float64)
    return icg.to_numpy(dtype=dtype, na_value=np.nan)


def _filter(method: str, values: np.ndarray, sampling_rate_hz: float) -> np.ndarray:
    """Apply the filter of ``method`` to ``values`` (dense float array) exactly like the previous implementation.

    ``savgol`` is made NaN-safe (see :func:`_savgol_nan_safe`); ``sosfiltfilt`` spreads NaN to the whole output.
    """
    if method == "butterworth":
        sos = signal.butter(N=4, Wn=[0.5, 25], btype="bandpass", output="sos", fs=sampling_rate_hz)
        return signal.sosfiltfilt(sos, values)
    if method == "elliptic":
        rp = 1.0
        rs = 80.0
        sos = signal.ellip(
            N=2, rp=rp, rs=rs, Wn=[0.75, 40], btype="bandpass", output="sos", fs=sampling_rate_hz, analog=False
        )
        return signal.sosfiltfilt(sos, values)
    # savgol (Savitzky-Golay filter, for high frequency noise?!)
    return _savgol_nan_safe(values)


def _filter_output_dtype(method: str, dtype: np.dtype) -> np.dtype:
    """Return the dtype that the finite filter path of ``method`` returns for a dense float array of ``dtype``.

    ``savgol_filter`` returns float32 only for native float32 input and float64 for everything else (float16,
    non-native byte order, longdouble, ...). ``sosfiltfilt`` returns float64, except that a longdouble that is wider
    than float64 (e.g., float128 on x86 Linux) is kept; on platforms where longdouble is float64 the result is float64.
    NaN results that are produced without filtering use this dtype, so they match the finite path of the same method.
    """
    if method == "savgol":
        return np.dtype(np.float32) if dtype == np.dtype(np.float32) else np.dtype(np.float64)
    return np.result_type(dtype, np.float64)


def _savgol_nan_safe(values: np.ndarray) -> np.ndarray:
    """Apply the Savitzky-Golay filter (window 61, polyorder 3, ``mode="interp"``) and propagate NaN locally.

    Finite input is passed to :func:`scipy.signal.savgol_filter` unchanged. Entirely NaN input returns NaN without
    filtering. Otherwise, NaN samples are replaced by 0 and exactly the outputs that depend on a NaN sample are set to
    NaN, independent of the NumPy/SciPy version (newer versions raise for NaN in the polynomial fit of the edges).
    With ``mode="interp"``, SciPy computes the interior outputs ``[30, n - 31]`` by convolution with the window
    ``[i - 30, i + 30]``, the first 30 outputs from a polynomial fit of the first 61 samples, and the last 30 outputs
    from a fit of the last 61 samples. The output dtype is always the dtype of the finite filter path.
    """
    nan_mask = np.isnan(values)
    if not nan_mask.any():
        return signal.savgol_filter(values, window_length=_SAVGOL_WINDOW_LENGTH, polyorder=3)

    n = len(values)
    if nan_mask.all():
        dtype = _filter_output_dtype("savgol", values.dtype)
        return np.full(n, np.nan, dtype=dtype)

    window = _SAVGOL_WINDOW_LENGTH
    half = window // 2
    filled = values.copy()
    filled[nan_mask] = 0
    clean_signal = signal.savgol_filter(filled, window_length=window, polyorder=3)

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
        rate. Empty input then returns an empty ``icg_clean_`` frame (as for ECG). The signal is then converted once
        to a dense NumPy float array (NumPy float dtypes are kept; nullable ``Float32``/``Float64`` and sparse float
        dtypes use the corresponding NumPy dtype; other dtypes, including integers, become float64). Integer input is
        therefore filtered as float64. The previous implementation passed integers to SciPy unchanged, where the
        reflected edge padding of ``sosfiltfilt`` can overflow or wrap (always possible for unsigned integers, and for
        signed integers with large values), which gave wrong results.

        An entirely NaN signal that is shorter than the minimum duration returns NaN of the same length instead of
        raising (missing data). ``savgol`` handles missing values locally and identically on all NumPy/SciPy versions
        (recent versions reject NaN in the edge fit of ``savgol_filter``): fully finite signals go through
        ``savgol_filter`` unchanged, an entirely NaN signal returns NaN without filtering, and for partly NaN signals
        exactly the outputs that depend on a NaN sample are NaN (interior outputs whose window of 61 samples contains
        a NaN; the first 30 outputs if a NaN lies in the first 61 samples; the last 30 outputs if a NaN lies in the
        last 61 samples). All other outputs are unchanged. For ``butterworth`` and ``elliptic``, NaN samples spread
        to the whole output (``sosfiltfilt``), as before.

        Every NaN result that is produced without filtering has the dtype of the finite filter path of the same
        method: ``savgol`` gives float32 for float32 input (including ``Float32`` and ``Sparse[float32]``) and float64
        otherwise, ``butterworth`` and ``elliptic`` give float64 (a longdouble wider than float64 is kept).

        Compared with the previous implementation, finite output values of signals that are long enough are
        bit-identical and the missing positions are identical, with these exceptions: (a) integer input whose
        padding overflowed (see above) now gives the float64 result; (b) ``Sparse[float32]`` input with ``savgol``
        and partly NaN values now gives float32 instead of float64 (differences up to about 1.5e-8, identical after
        rounding to float32). No claim is made about the sign bit of NaN values.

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

        values = _to_dense_float_array(icg)
        if len(values) == 0:
            self.icg_clean_ = pd.DataFrame(index=icg.index, columns=["icg_der"])
            return self

        min_samples = math.ceil(self.MIN_DURATION_S * rate)
        if len(values) < min_samples:
            if np.isnan(values).all():
                # Missing data, not a too-short signal: return NaN without filtering (dtype of the finite filter path).
                dtype = _filter_output_dtype(self.method, values.dtype)
                self.icg_clean_ = pd.DataFrame({"icg_der": np.full(len(values), np.nan, dtype=dtype)}, index=icg.index)
                return self
            raise InsufficientSignalDurationError(
                f"Signal has {len(values)} samples at {rate:.10g} Hz, but ICG preprocessing with method "
                f"'{self.method}' requires at least {self.MIN_DURATION_S:g} s ({min_samples} samples)."
            )

        clean_signal = _filter(self.method, values, sampling_rate_hz)
        self.icg_clean_ = pd.DataFrame(clean_signal, index=icg.index, columns=["icg_der"])
        return self
