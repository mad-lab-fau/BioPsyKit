from typing import ClassVar

import numpy as np
import pandas as pd
from scipy.stats import iqr
from typing_extensions import Self

from biopsykit.signals.ecg.outlier_correction._base_outlier_detection import BaseRPeakOutlierDetection

__all__ = ["RPeakOutlierDetectionBerntson1990"]


class RPeakOutlierDetectionBerntson1990(BaseRPeakOutlierDetection):
    """R-peak outlier detection algorithm by Berntson et al. (1990) [Ber90]_.

    This algorithm detects outliers in R-peak data using the method described by Berntson et al. (1990).

    Requires at least 2 R-peaks (RR intervals are only defined for at least two peaks). Fewer R-peaks raise
    :class:`~biopsykit.utils.exceptions.InsufficientRPeaksError`.

    """

    _MIN_RPEAKS: ClassVar[int] = 2

    def __init__(self) -> None:
        """Initialize new ``RPeakOutlierDetectionBerntson1990`` algorithm instance."""
        super().__init__()

    def detect_outlier(self, *, ecg: pd.DataFrame, rpeaks: pd.DataFrame, sampling_rate_hz: float) -> Self:  # noqa: ARG002
        self._assert_enough_rpeaks(rpeaks)
        # QD = Quartile Deviation = IQR / 2
        qd = iqr(rpeaks["rr_interval_ms"], nan_policy="omit") / 2.0
        # MAD = Minimal Artifact Difference
        mad = (rpeaks["rr_interval_ms"].median() - 2.9 * qd) / 3.0
        # MED = Maximum Expected Difference
        med = 3.32 * qd
        criterion = np.mean([mad, med])

        outlier = np.abs(rpeaks["rr_interval_ms"] - rpeaks["rr_interval_ms"].median()) > criterion
        outlier = outlier.to_frame(name="is_outlier")

        self.points_ = outlier
        return self
