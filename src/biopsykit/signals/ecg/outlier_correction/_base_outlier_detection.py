from typing import ClassVar

import pandas as pd
from tpcp import Algorithm

from biopsykit.signals.ecg._rpeak_validation import (
    _assert_min_rpeaks,
    _validate_rpeak_columns,
    _validate_sampling_rate_hz,
)
from biopsykit.utils.exceptions import ValidationError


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

    # R-peak columns ``detect_outlier`` uses. Subclasses override this value.
    _REQUIRED_COLUMNS: ClassVar[tuple[str, ...]] = ()

    points_: pd.DataFrame

    def __init__(self) -> None:
        """Initialize new Outlier Correction Algorithm."""
        super().__init__()

    def _required_rpeaks(self) -> int:
        return self._MIN_RPEAKS

    def _required_columns(self) -> tuple[str, ...]:
        return self._REQUIRED_COLUMNS

    def _assert_enough_rpeaks(self, rpeaks: pd.DataFrame) -> None:
        _assert_min_rpeaks(rpeaks, self._required_rpeaks(), type(self).__name__)

    def _assert_params(self) -> None:
        """Raise ``ValueError`` for invalid parameters. Subclasses with parameters override this."""

    def _validate_inputs(
        self,
        rpeaks: pd.DataFrame,
        sampling_rate_hz: float,
        columns: tuple[str, ...] | None = None,
    ) -> None:
        """Validate parameters, sampling rate, the used R-peak columns (incl. unique index), and the R-peak count.

        Raises
        ------
        ValueError
            If a parameter of the detector is invalid.
        EcgProcessingError
            If ``sampling_rate_hz`` is not a finite positive number.
        ValidationError
            If ``rpeaks`` is not a dataframe with the columns the detector uses, or its index is not unique.
        InsufficientRPeaksError
            If there are fewer R-peaks than the detector requires.

        """
        self._assert_params()
        _validate_sampling_rate_hz(sampling_rate_hz, "sampling_rate_hz")
        _validate_rpeak_columns(rpeaks, self._required_columns() if columns is None else columns, unique_index=True)
        self._assert_enough_rpeaks(rpeaks)

    def detect_outlier(
        self,
        *,
        ecg: pd.DataFrame,
        rpeaks: pd.DataFrame,
        sampling_rate_hz: float,
    ):
        raise NotImplementedError("Method 'detect_outlier' must be implemented in a subclass!")


def _validate_ecg_column(ecg: object) -> None:
    """Raise :class:`~biopsykit.utils.exceptions.ValidationError` if ``ecg`` is not a dataframe with column ``ecg``."""
    if not isinstance(ecg, pd.DataFrame) or "ecg" not in ecg.columns:
        raise ValidationError("The ECG data must be a dataframe with the column 'ecg'.")
