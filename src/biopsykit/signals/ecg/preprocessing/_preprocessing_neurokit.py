import math
from typing import ClassVar

import neurokit2 as nk
import numpy as np
import pandas as pd
from tpcp import Parameter

__all__ = ["EcgPreprocessingNeurokit"]

from biopsykit.signals.ecg._rpeak_validation import _validate_sampling_rate_hz
from biopsykit.signals.ecg.preprocessing import BaseEcgPreprocessing
from biopsykit.utils.array_handling import sanitize_input_dataframe_1d
from biopsykit.utils.dtypes import EcgRawDataFrame, is_ecg_raw_dataframe
from biopsykit.utils.exceptions import EcgProcessingError, InsufficientSignalDurationError


class EcgPreprocessingNeurokit(BaseEcgPreprocessing):
    """ECG preprocessing algorithm using NeuroKit2.

    This class provides an interface to the ECG preprocessing functions of NeuroKit2.

    For more information on the NeuroKit2 library, see [Mak21]_.

    Parameters
    ----------
    method : str, optional
        Cleaning method to use. Options are:
            * "biosppy" (the default): Use the preprocessing parameters provided by
            `biosppy <https://biosppy.readthedocs.io/en/stable/>`_ library for cleaning. It uses an FIR filter
            with cut-off frequencies of [0.67, 45] Hz and order = 1.5 * sampling_rate.
            * "neurokit": Use the `NeuroKit2 <https://neurokit2.readthedocs.io/en/latest/>`_ library for cleaning.

    Attributes
    ----------
    ecg_clean_ : :class:`~pandas.DataFrame`
        Cleaned ECG signal

    References
    ----------
    .. [Mak21] Makowski, D., Pham, T., Lau, Z. J., Brammer, J. C., Lesspinasse, F., Pham, H., Schölzel, C., & S.H. Chen
        (2021). NeuroKit2: A Python Toolbox for Neurophysiological Signal Processing. Behavior Research Methods.
        https://doi.org/10.3758/s13428-020-01516-y

    """

    _action_methods = "clean"

    PRPROCESSING_METHODS: ClassVar[list[str]] = ["biosppy", "neurokit"]

    # Fixed minimum requirements per method. NeuroKit's internal filters fail below these; the limits are
    # deliberately rounded up from the values measured with NeuroKit 0.2.13 and SciPy 1.15.3.
    MIN_DURATION_S: ClassVar[dict[str, float]] = {"neurokit": 0.5, "biosppy": 5.0}
    MIN_SAMPLING_RATE_HZ: ClassVar[dict[str, float]] = {"neurokit": 50.0, "biosppy": 100.0}

    method: Parameter[str]

    def __init__(self, *, method: str = "biosppy"):
        """Initialize ``EcgPreprocessingNeurokit`` instance.

        Parameters
        ----------
        method : str, optional
            Cleaning method to use. Options are:
                * "biosppy" (the default): Use the preprocessing parameters provided by
                `biosppy <https://biosppy.readthedocs.io/en/stable/>`_ library for cleaning. It uses an FIR filter
                with cut-off frequencies of [0.67, 45] Hz and order = 1.5 * sampling_rate.
                * "neurokit": Use the `NeuroKit2 <https://neurokit2.readthedocs.io/en/latest/>`_ library for cleaning.

        """
        self.method = method

    def clean(self, *, ecg: EcgRawDataFrame, sampling_rate_hz: int):
        """Clean ECG signal using :func:`~neurokit2.ecg_clean`.

        Parameters
        ----------
        ecg : :class:`~pandas.DataFrame`
            ECG signal
        sampling_rate_hz : int
            Sampling rate of the ECG signal in Hz

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If the specified method is not implemented yet
        EcgProcessingError
            If ``sampling_rate_hz`` is not a finite positive number, or is below the minimum sampling rate of the
            method (``neurokit``: 50 Hz, ``biosppy``: 100 Hz).
        InsufficientSignalDurationError
            If the signal is shorter than the minimum duration of the method (``neurokit``: 0.5 s, ``biosppy``: 5 s).
            :class:`~biopsykit.utils.exceptions.InsufficientSignalDurationError` is a ``ValueError``.

        Notes
        -----
        An all-NaN signal returns all-NaN output for any length, without calling NeuroKit. Signals that are long
        enough and contain no missing values are processed exactly as before.

        Missing values (NaN) stay missing: for filtering, each gap is filled with the last valid value before it
        (forward fill; leading gaps with the first valid value), and the filtered values at the missing positions are
        set back to NaN afterwards. All other samples are kept. Close to a gap, they can contain small filter
        transients, as at the start and end of any filtered signal.

        """
        is_ecg_raw_dataframe(ecg)
        ecg = sanitize_input_dataframe_1d(ecg, column="ecg")
        ecg = ecg.iloc[:, 0]

        if self.method not in self.PRPROCESSING_METHODS:
            raise ValueError(
                f"Preprocessing method not implemented yet! "
                f"Got: {self.method}, must be one of {self.PRPROCESSING_METHODS}."
            )
        rate = _validate_sampling_rate_hz(sampling_rate_hz)
        min_rate = self.MIN_SAMPLING_RATE_HZ[self.method]
        if rate < min_rate:
            raise EcgProcessingError(
                f"Sampling rate {rate:g} Hz is too low for method '{self.method}'. The minimum is {min_rate:g} Hz."
            )

        if ecg.empty:
            self.ecg_clean_ = pd.DataFrame(index=ecg.index, columns=["ecg"])
            return self
        if ecg.isna().all():
            self.ecg_clean_ = pd.DataFrame(np.nan, index=ecg.index, columns=["ecg"])
            return self

        min_duration_s = self.MIN_DURATION_S[self.method]
        min_samples = math.ceil(min_duration_s * rate)
        if len(ecg) < min_samples:
            raise InsufficientSignalDurationError(
                f"Signal has {len(ecg)} samples at {rate:g} Hz, but method '{self.method}' requires at least "
                f"{min_duration_s:g} s ({min_samples} samples)."
            )

        missing = ecg.isna().to_numpy()
        if not missing.any():
            clean_signal = nk.ecg_clean(ecg, sampling_rate=sampling_rate_hz, method=self.method)
        else:
            # Fill gaps only for filtering (as NeuroKit itself would, but without its warning), then restore them.
            ecg_filled = ecg.astype("float64").ffill().bfill()
            clean_signal = np.asarray(
                nk.ecg_clean(ecg_filled, sampling_rate=sampling_rate_hz, method=self.method), dtype=float
            )
            clean_signal[missing] = np.nan
        self.ecg_clean_ = pd.DataFrame(clean_signal, index=ecg.index, columns=["ecg"])

        return self
