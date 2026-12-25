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

    Requires at least 2 R-peaks (contract minimum for outlier detectors). Fewer R-peaks
    raise :class:`~biopsykit.utils.exceptions.InsufficientRPeaksError`.

    """

    _MIN_RPEAKS: ClassVar[int] = 2
    _REQUIRED_COLUMNS: ClassVar[tuple[str, ...]] = ("rr_interval_ms",)

    def __init__(self) -> None:
        """Initialize new ``RPeakOutlierDetectionBerntson1990`` algorithm instance."""
        super().__init__()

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
        EcgProcessingError
            If ``sampling_rate_hz`` is not a finite positive number.
        ValidationError
            If ``rpeaks`` is not a dataframe with the column ``rr_interval_ms`` or its index is not unique.
        InsufficientRPeaksError
            If there are fewer than 2 R-peaks.

        """
        self._validate_inputs(rpeaks, sampling_rate_hz)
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
