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
from biopsykit.utils.dtypes import is_icg_derivative_dataframe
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


def _savgol_nan_safe(icg: pd.Series) -> np.ndarray:
    """Apply Savitzky-Golay filtering and mark outputs whose window or edge fit contains NaN."""
    window = _SAVGOL_WINDOW_LENGTH
    missing = icg.isna().to_numpy()
    if not missing.any():
        return signal.savgol_filter(icg, window_length=window, polyorder=3)

    clean_signal = signal.savgol_filter(icg.fillna(0), window_length=window, polyorder=3)
    half = window // 2
    affected = np.convolve(missing.astype(int), np.ones(window, dtype=int), mode="same") > 0
    affected[:half] = missing[:window].any()
    affected[-half:] = missing[-window:].any()
    clean_signal[affected] = np.nan
    return clean_signal


class IcgPreprocessingBandpass(Algorithm):
    """Preprocessing algorithm for ICG signals using a band-pass filter.

    This algorithm applies a band-pass filter to the ICG derivative signal (column ``icg_der``) to clean it from
    noise. The cleaned signal is returned in the column ``icg_der`` as well.

    Parameters
    ----------
    method : str, optional
        Method to use for filtering. Can be one of {"butterworth", "elliptic", "savgol"}. Default: "butterworth"

    Attributes
    ----------
    icg_clean_ : :class:`~pandas.DataFrame`
        Cleaned ICG derivative signal (column ``icg_der``)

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
            pandas DataFrame with the column ``icg_der`` (ICG derivative signal, usually in Ohm/s,
            :obj:`~biopsykit.utils.dtypes.IcgDerivativeDataFrame`). The raw impedance (column ``icg``) is rejected with
            a ``ValidationError`` instead of being treated as a derivative; it is not differentiated implicitly.
        sampling_rate_hz : float
            Sampling rate of the ICG signal in Hz. Must be at least ``MIN_SAMPLING_RATE_HZ`` (100 Hz).

        Returns
        -------
        self

        Raises
        ------
        ValidationError
            If ``icg`` is not a DataFrame with the column ``icg_der``, e.g., if it has only the column ``icg``
            (raw impedance). :class:`~biopsykit.utils.exceptions.ValidationError` is a ``ValueError``.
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
        rate. Empty input returns an empty frame. Integer signals are cast to float64 before filtering to prevent
        overflow in the reflected edge padding of the IIR filters. Integers above 2**53 in magnitude may lose
        precision during this conversion.

        Entirely missing signals shorter than the minimum duration return a float64 NaN frame. For longer signals,
        the Butterworth and elliptic filters propagate missing samples to the entire output as before. Savitzky-Golay
        filtering fills missing samples with zero for the computation, then marks exactly the affected output samples
        as NaN: interior windows containing missing samples and the first or last 30 outputs when their respective
        61-sample edge fits contain missing samples. For sparse input, filling missing samples can change the dtype
        inferred by SciPy (e.g., sparse float32 with a zero fill value may give float64 output).

        """
        is_icg_derivative_dataframe(icg)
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
                self.icg_clean_ = pd.DataFrame(np.nan, index=icg.index, columns=["icg_der"])
                return self
            raise InsufficientSignalDurationError(
                f"Signal has {len(icg)} samples at {rate:.10g} Hz, but ICG preprocessing with method "
                f"'{self.method}' requires at least {self.MIN_DURATION_S:g} s ({min_samples} samples)."
            )

        if pd.api.types.is_integer_dtype(icg.dtype):
            icg = icg.astype(np.float64)

        if self.method == "butterworth":
            sos = signal.butter(N=4, Wn=[0.5, 25], btype="bandpass", output="sos", fs=rate)
        elif self.method == "elliptic":
            sos = signal.ellip(
                N=2, rp=1.0, rs=80.0, Wn=[0.75, 40], btype="bandpass", output="sos", fs=rate, analog=False
            )

        if self.method in ("butterworth", "elliptic"):
            clean_signal = signal.sosfiltfilt(sos, icg)
        else:
            clean_signal = _savgol_nan_safe(icg)
        self.icg_clean_ = pd.DataFrame(clean_signal, index=icg.index, columns=["icg_der"])
        return self
