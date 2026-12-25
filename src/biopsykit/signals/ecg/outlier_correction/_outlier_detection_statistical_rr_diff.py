from typing import ClassVar

import numpy as np
import pandas as pd
from typing_extensions import Self

from biopsykit.signals.ecg._rpeak_validation import _check_real_parameter
from biopsykit.signals.ecg.outlier_correction._base_outlier_detection import BaseRPeakOutlierDetection

__all__ = ["RPeakOutlierDetectionRRDiffIntervalStatistics"]


class RPeakOutlierDetectionRRDiffIntervalStatistics(BaseRPeakOutlierDetection):
    """R-peak outlier detection algorithm based on statistics of successive RR intervals.

    This class detects R-peak outliers based on statistical outlier of successive RR interval differences. If the
    z-score of the successive RR interval differences is outside certain multiple of the standard deviation, it is
    considered an outlier.

    Requires at least 2 R-peaks (contract minimum for outlier detectors). Fewer R-peaks
    raise :class:`~biopsykit.utils.exceptions.InsufficientRPeaksError`.

    """

    rr_diff_statistics_threshold: float

    _MIN_RPEAKS: ClassVar[int] = 2
    _REQUIRED_COLUMNS: ClassVar[tuple[str, ...]] = ("rr_interval_ms",)

    def __init__(self, rr_diff_statistics_threshold: float = 1.96) -> None:
        """Initialize new ``RPeakOutlierDetectionRRDiffIntervalStatistics`` algorithm instance.

        Parameters
        ----------
        rr_diff_statistics_threshold : float, optional
            Threshold for the successive RR interval statistics above which a beat is considered an outlier.
            Default: 1.96 (95% confidence interval)

        """
        self.rr_diff_statistics_threshold = rr_diff_statistics_threshold
        super().__init__()

    def _assert_params(self):
        _check_real_parameter("rr_diff_statistics_threshold", self.rr_diff_statistics_threshold, minimum=0)

    def detect_outlier(self, *, ecg: pd.DataFrame, rpeaks: pd.DataFrame, sampling_rate_hz: float) -> Self:  # noqa: ARG002
        """Detect outliers in the R-peak data.

        Parameters
        ----------
        ecg : :class:`~pandas.DataFrame`
            Not used by this detector.
        rpeaks : :class:`~pandas.DataFrame`
            The R-peak data. Needs the column ``rr_interval_ms`` (real-valued) and a unique index.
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
            If ``rr_diff_statistics_threshold`` is negative.
        EcgProcessingError
            If ``sampling_rate_hz`` is not a finite positive number.
        ValidationError
            If ``rpeaks`` is not a dataframe with the column ``rr_interval_ms`` or its index is not unique.
        InsufficientRPeaksError
            If there are fewer than 2 R-peaks.

        """
        self._validate_inputs(rpeaks, sampling_rate_hz)

        # compute z-score of RR intervals
        rri_diff = np.ediff1d(rpeaks["rr_interval_ms"], to_end=0)
        rri_diff = pd.Series(rri_diff, index=rpeaks.index, name="rri_diff_ms")
        z_score = np.abs((rri_diff - np.nanmean(rri_diff)) / np.nanstd(rri_diff, ddof=1))

        outlier = z_score > self.rr_diff_statistics_threshold
        outlier = outlier.to_frame(name="is_outlier")

        self.points_ = outlier
        return self
