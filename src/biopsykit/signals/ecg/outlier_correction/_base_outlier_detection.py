from typing import ClassVar

import pandas as pd
from tpcp import Algorithm

from biopsykit.signals.ecg._rpeak_validation import _assert_min_rpeaks


class BaseRPeakOutlierDetection(Algorithm):
    """Base class for outlier detection algorithms for R-peak data.

    This class provides a template for outlier detection algorithms for R-peak data.

    Attributes
    ----------
    points_ : :class:`~pandas.DataFrame`
        DataFrame containing the R-peak data with the outliers detected.

    """

    _action_methods = "detect_outlier"

    # Minimum number of R-peaks required by ``detect_outlier``. Subclasses override this value.
    _MIN_RPEAKS: ClassVar[int] = 0

    points_: pd.DataFrame

    def __init__(self) -> None:
        """Initialize new Outlier Correction Algorithm."""
        super().__init__()

    def _required_rpeaks(self) -> int:
        return self._MIN_RPEAKS

    def _assert_enough_rpeaks(self, rpeaks: pd.DataFrame) -> None:
        _assert_min_rpeaks(rpeaks, self._required_rpeaks(), type(self).__name__)

    def detect_outlier(
        self,
        *,
        ecg: pd.DataFrame,
        rpeaks: pd.DataFrame,
        sampling_rate_hz: float,
    ):
        raise NotImplementedError("Method 'detect_outlier' must be implemented in a subclass!")
