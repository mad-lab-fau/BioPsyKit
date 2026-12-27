import math
from typing import ClassVar

import neurokit2 as nk
import numpy as np
import pandas as pd
from typing_extensions import Self

from biopsykit.signals.ecg._rpeak_validation import _call_backend, _check_real_parameter, _validate_ecg_input
from biopsykit.signals.ecg.outlier_correction._base_outlier_detection import BaseRPeakOutlierDetection
from biopsykit.utils.exceptions import InsufficientSignalDurationError

__all__ = ["RPeakOutlierDetectionCorrelation"]


class RPeakOutlierDetectionCorrelation(BaseRPeakOutlierDetection):
    """R-peak outlier detection algorithm through cross-correlation between beats.

    This class detects outliers in R-peak data using cross-correlation between heartbeats. It segments the ECG signal
    into individual heartbeats, computes the average heartbeat, and then calculates the correlation coefficient between
    each heartbeat and the average. If the correlation coefficient is below a specified threshold, the heartbeat is
    considered an outlier.

    Requires at least 4 R-peaks (the NeuroKit heartbeat segmentation fails with fewer). Fewer R-peaks
    raise :class:`~biopsykit.utils.exceptions.InsufficientRPeaksError`. The NeuroKit heartbeat segmentation also needs
    an ECG of at least 4 s; shorter signals raise :class:`~biopsykit.utils.exceptions.InsufficientSignalDurationError`.

    """

    correlation_threshold: float

    _MIN_RPEAKS: ClassVar[int] = 4
    _REQUIRED_COLUMNS: ClassVar[tuple[str, ...]] = ("r_peak_sample",)
    _MIN_DURATION_S: ClassVar[float] = 4.0

    def __init__(self, correlation_threshold: float = 0.3) -> None:
        """Initialize new ``RPeakOutlierDetectionCorrelation`` algorithm instance.

        Parameters
        ----------
        correlation_threshold : float, optional
            Threshold for the cross-correlation coefficient below which a beat is considered an outlier.
            Default: 0.3

        """
        self.correlation_threshold = correlation_threshold
        super().__init__()

    def _assert_params(self):
        _check_real_parameter("correlation_threshold", self.correlation_threshold, minimum=0, maximum=1)

    def detect_outlier(self, *, ecg: pd.DataFrame, rpeaks: pd.DataFrame, sampling_rate_hz: float) -> Self:
        """Detect outliers in the R-peak data.

        Parameters
        ----------
        ecg : :class:`~pandas.DataFrame`
            ECG signal (dataframe with the column ``ecg``) of at least 4 s.
        rpeaks : :class:`~pandas.DataFrame`
            The R-peak data. Needs the column ``r_peak_sample`` (real-valued) and a unique index.
        sampling_rate_hz : float
            The sampling rate of the ECG signal in Hz.

        Returns
        -------
        Self
            The instance with ``points_`` set: a dataframe with the boolean column ``is_outlier`` and the index of
            ``rpeaks``.

        Raises
        ------
        ValueError
            If ``correlation_threshold`` is not a finite real number between 0 and 1, or ``ecg`` contains infinite
            values.
        EcgProcessingError
            If ``sampling_rate_hz`` is not a finite positive number.
        ValidationError
            If ``rpeaks`` is not a dataframe with the column ``r_peak_sample``, its index is not unique, or ``ecg``
            is not a dataframe with the real-valued numeric column ``ecg`` (no MultiIndex columns).
        EcgProcessingError
            If the NeuroKit heartbeat segmentation fails on valid input.
        InsufficientRPeaksError
            If there are fewer than 4 R-peaks.
        InsufficientSignalDurationError
            If the ECG is shorter than 4 s (``ceil(4 * sampling_rate_hz)`` samples).

        """
        self._validate_inputs(rpeaks, sampling_rate_hz)

        _validate_ecg_input(ecg)
        min_samples = math.ceil(self._MIN_DURATION_S * sampling_rate_hz)
        if len(ecg) < min_samples:
            raise InsufficientSignalDurationError(
                f"{type(self).__name__} requires an ECG of at least {self._MIN_DURATION_S} s "
                f"({min_samples} samples at {sampling_rate_hz:g} Hz), got {len(ecg)} samples."
            )

        corr_coeff = _call_backend(
            "Heartbeat segmentation and correlation", self._correlate_beats, ecg, rpeaks, sampling_rate_hz
        )
        outlier_beats = corr_coeff[corr_coeff < self.correlation_threshold]
        outlier = rpeaks["r_peak_sample"].isin(outlier_beats.index)
        outlier = outlier.to_frame(name="is_outlier")
        self.points_ = outlier
        return self

    @staticmethod
    def _correlate_beats(ecg: pd.DataFrame, rpeaks: pd.DataFrame, sampling_rate_hz: float) -> pd.Series:
        # segment individual heart beats
        rpeaks_arr = rpeaks["r_peak_sample"].to_numpy()
        # plain float array: NeuroKit cannot handle pd.NA of nullable dtypes (missing samples)
        ecg_arr = ecg["ecg"].to_numpy(dtype=float, na_value=np.nan)
        heartbeats = nk.ecg_segment(ecg_arr, rpeaks_arr, int(sampling_rate_hz))
        heartbeats = nk.epochs_to_df(heartbeats)
        heartbeats_pivoted = heartbeats.pivot(index="Time", columns="Label", values="Signal")
        heartbeats = heartbeats.set_index("Index")
        heartbeats = heartbeats.loc[heartbeats.index.intersection(rpeaks["r_peak_sample"])].sort_values(by="Label")
        heartbeats = heartbeats[~heartbeats.index.duplicated()]
        heartbeats_pivoted.columns = heartbeats.index

        # compute the average over all heart beats and compute the correlation coefficient between all beats and
        # the average
        mean_beat = heartbeats_pivoted.mean(axis=1)
        heartbeats_pivoted["mean"] = mean_beat
        corr_coeff = heartbeats_pivoted.corr()["mean"].abs().sort_values(ascending=True)
        corr_coeff = corr_coeff.drop(index="mean")
        corr_coeff.index.name = "r_peak_sample"
        return corr_coeff
