import warnings
from typing import ClassVar

import pandas as pd
from typing_extensions import Self

from biopsykit.signals.ecg.outlier_correction._base_outlier_detection import BaseRPeakOutlierDetection
from biopsykit.utils.exceptions import ValidationError

__all__ = ["RPeakOutlierDetectionQuality"]


class RPeakOutlierDetectionQuality(BaseRPeakOutlierDetection):
    """R-peak outlier detection algorithm based on signal quality.

    This class detects R-peak outliers based on the quality of the ECG signal.

    Requires at least 2 R-peaks (contract minimum for outlier detectors). Fewer R-peaks
    raise :class:`~biopsykit.utils.exceptions.InsufficientRPeaksError`. Beats with a missing ``r_peak_quality`` (e.g.,
    because the quality estimation was not available for a short signal) are not marked as outliers; one warning
    names the number of skipped beats.

    """

    quality_threshold: float

    _MIN_RPEAKS: ClassVar[int] = 2

    def __init__(self, quality_threshold: float = 0.4) -> None:
        """Initialize new ``RPeakOutlierDetectionQuality`` algorithm instance.

        Parameters
        ----------
        quality_threshold : float, optional
            Threshold for the signal quality below which a beat is considered an outlier.
            Default: 0.4

        """
        self.quality_threshold = quality_threshold
        super().__init__()

    def _assert_params(self):
        if not 0 <= self.quality_threshold <= 1:
            raise ValueError(f"quality_threshold must be a float between 0 and 1. Got {self.quality_threshold}.")

    def detect_outlier(self, *, ecg: pd.DataFrame, rpeaks: pd.DataFrame, sampling_rate_hz: float) -> Self:  # noqa: ARG002
        self._validate_inputs(rpeaks, sampling_rate_hz, ("r_peak_quality",))

        quality = rpeaks["r_peak_quality"]
        if not pd.api.types.is_numeric_dtype(quality.dtype) or pd.api.types.is_bool_dtype(quality.dtype):
            raise ValidationError("Column 'r_peak_quality' is not real-valued numeric!")
        # a beat without a quality estimate cannot be judged: it is not an outlier (and is reported once)
        n_missing = int(quality.isna().sum())
        if n_missing > 0:
            warnings.warn(
                f"{n_missing} of {len(quality)} beats have a missing 'r_peak_quality' and were skipped by the quality "
                "check (they are not marked as outliers).",
                UserWarning,
                stacklevel=2,
            )
        outlier = (quality < self.quality_threshold).fillna(False).astype(bool)
        outlier = outlier.to_frame(name="is_outlier")
        self.points_ = outlier
        return self
