from typing import ClassVar

import pandas as pd
from typing_extensions import Self

from biopsykit.signals.ecg._rpeak_validation import _check_real_parameter
from biopsykit.signals.ecg.outlier_correction._base_outlier_detection import BaseRPeakOutlierDetection

__all__ = ["RPeakOutlierDetectionPhysiological"]


class RPeakOutlierDetectionPhysiological(BaseRPeakOutlierDetection):
    """R-peak outlier detection algorithm through physiological limits.

    This algorithm detects outliers in R-peak data using physiological limits based on the RR intervals.

    Requires at least 2 R-peaks (contract minimum for outlier detectors). Fewer R-peaks
    raise :class:`~biopsykit.utils.exceptions.InsufficientRPeaksError`.

    """

    hr_thresholds: tuple[int, int]

    _MIN_RPEAKS: ClassVar[int] = 2
    _REQUIRED_COLUMNS: ClassVar[tuple[str, ...]] = ("rr_interval_ms",)

    def __init__(self, hr_thresholds: tuple[int, int] = (45, 200)) -> None:
        """Initialize new ``RPeakOutlierDetectionPhysiological`` algorithm instance.

        Parameters
        ----------
        hr_thresholds : tuple of int, optional
            Tuple containing the lower and upper heart rate thresholds in beats per minute (bpm).
            Default: (45, 200)

        """
        self.hr_thresholds = hr_thresholds
        super().__init__()

    def _assert_params(self):
        thresholds = self.hr_thresholds
        if not isinstance(thresholds, (tuple, list)) or len(thresholds) != 2:
            raise ValueError(f"hr_thresholds must be a tuple of two numbers. Got {thresholds!r}.")
        lower = _check_real_parameter("hr_thresholds[0]", thresholds[0], minimum=0, allow_equal_minimum=False)
        upper = _check_real_parameter("hr_thresholds[1]", thresholds[1], minimum=0, allow_equal_minimum=False)
        if lower >= upper:
            raise ValueError(
                f"The first element of hr_thresholds must be less than the second element. Got {thresholds}."
            )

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
            If ``hr_thresholds`` is invalid.
        EcgProcessingError
            If ``sampling_rate_hz`` is not a finite positive number.
        ValidationError
            If ``rpeaks`` is not a dataframe with the column ``rr_interval_ms`` or its index is not unique.
        InsufficientRPeaksError
            If there are fewer than 2 R-peaks.

        """
        self._validate_inputs(rpeaks, sampling_rate_hz)

        outlier = (rpeaks["rr_interval_ms"] / 1000 > (60 / self.hr_thresholds[0])) | (
            (rpeaks["rr_interval_ms"] / 1000) < (60 / self.hr_thresholds[1])
        )
        outlier = outlier.to_frame(name="is_outlier")

        self.points_ = outlier
        return self
