from typing import ClassVar

import neurokit2 as nk
import pandas as pd
from typing_extensions import Self

from biopsykit.signals.ecg.outlier_correction._base_outlier_detection import (
    BaseRPeakOutlierDetection,
    _validate_ecg_column,
)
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
    _MIN_DURATION_S: ClassVar[int] = 4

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
        if not 0 <= self.correlation_threshold <= 1:
            raise ValueError(
                f"correlation_threshold must be a float between 0 and 1. Got {self.correlation_threshold}."
            )

    def detect_outlier(self, *, ecg: pd.DataFrame, rpeaks: pd.DataFrame, sampling_rate_hz: float) -> Self:
        self._validate_inputs(rpeaks, sampling_rate_hz, ("r_peak_sample",))

        _validate_ecg_column(ecg)
        if len(ecg) < int(sampling_rate_hz) * self._MIN_DURATION_S:
            raise InsufficientSignalDurationError(
                f"{type(self).__name__} requires an ECG of at least {self._MIN_DURATION_S} s "
                f"({int(sampling_rate_hz) * self._MIN_DURATION_S} samples at {sampling_rate_hz:g} Hz), "
                f"got {len(ecg)} samples."
            )

        # signal outlier
        # segment individual heart beats
        rpeaks_arr = rpeaks["r_peak_sample"].to_numpy()
        heartbeats = nk.ecg_segment(ecg["ecg"], rpeaks_arr, int(sampling_rate_hz))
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

        outlier_beats = corr_coeff[corr_coeff < self.correlation_threshold]
        outlier = rpeaks["r_peak_sample"].isin(outlier_beats.index)
        outlier = outlier.to_frame(name="is_outlier")
        self.points_ = outlier
        return self
