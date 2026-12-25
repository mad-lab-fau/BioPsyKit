from collections.abc import Sequence
from numbers import Integral
from typing import Any, ClassVar

import neurokit2 as nk
import numpy as np
import pandas as pd
from tpcp import Algorithm
from typing_extensions import Self

from biopsykit.signals.ecg._rpeak_validation import (
    _assert_min_rpeaks,
    _call_backend,
    _check_real_parameter,
    _validate_ecg_input,
    _validate_rpeak_columns,
)
from biopsykit.utils.exceptions import ValidationError

__all__ = ["RPeakOutlierCorrection"]


class RPeakOutlierCorrection(Algorithm):
    """Outlier correction algorithm for R-peaks.

    This algorithm is used to correct outliers in the R-peak data. It uses the detected outliers from the
    :class:`~biopsykit.signals.ecg.outlier_correction.RPeakOutlierDetection` algorithms and replaces them with
    interpolated or smoothed (moving averaged) values.

    Requires at least 3 R-peaks, which the interpolation of the heart rate needs. Fewer R-peaks raise
    :class:`~biopsykit.utils.exceptions.InsufficientRPeaksError`. The minimum also applies to the distinct
    R-peaks that remain after outlier removal and interpolation (the error message then ends with
    "(after outlier removal)").

    Only outliers are imputed. Missing ``rr_interval_ms`` values in the input (e.g., RR intervals that span missing
    ECG samples, see :class:`~biopsykit.signals.ecg.event_extraction.RPeakExtractionNeurokit`) stay missing, and so does
    their ``heart_rate_bpm``. The interpolated heart rate in ``ecg_processed_`` is NaN at missing ECG samples.

    Attributes
    ----------
    ecg_processed_ : :class:`~pandas.DataFrame`
        The processed ECG data with outliers corrected and interpolated instantaneous heart rate time-series.
    points_ : :class:`~pandas.DataFrame`
        The processed R-peak data with corrected outliers and heart rate re-calculated.

    """

    _action_methods = "correct_outlier"

    IMPUTATION_TYPES: ClassVar[Sequence[str]] = ["linear_interpolation", "moving_average"]
    _MIN_RPEAKS: ClassVar[int] = 3

    imputation_type: str
    imputation_params: dict[str, Any] | None

    ecg_processed_: pd.DataFrame
    points_: pd.DataFrame

    def __init__(
        self, *, imputation_type: str = "linear_interpolation", imputation_params: dict[str, Any] | None = None
    ) -> None:
        """Initialize new ``RPeakOutlierCorrection`` algorithm instance.

        Parameters
        ----------
        imputation_type : str, optional
            The type of imputation to use. Options are:
                * "linear_interpolation" (default): Use linear interpolation to fill in missing values.
                * "moving_average": Use moving average to fill in missing values. The window size (centered) can be
                specified in the ``imputation_params`` dictionary with the key "window_size".
            Default: "linear_interpolation"
        imputation_params : dict, optional
            additional parameters for the imputation method. For "moving_average", the window size can be specified with
            the key "window_size". Default: None

        """
        self.imputation_type = imputation_type
        self.imputation_params = imputation_params
        super().__init__()

    def _required_rpeaks(self) -> int:
        return self._MIN_RPEAKS

    def _assert_params(self) -> None:
        """Raise ``ValueError`` if ``imputation_type`` or ``imputation_params`` is invalid."""
        if not isinstance(self.imputation_type, str) or self.imputation_type not in self.IMPUTATION_TYPES:
            raise ValueError(
                f"Invalid imputation type {self.imputation_type!r}. Valid options are: {list(self.IMPUTATION_TYPES)}."
            )
        params = self.imputation_params
        if params is None:
            return
        if not isinstance(params, dict):
            raise ValueError(f"imputation_params must be a dict or None. Got {params!r}.")  # noqa: TRY004
        if "window_size" in params:
            window_size = params["window_size"]
            if not isinstance(window_size, Integral) or isinstance(window_size, (np.timedelta64, np.datetime64)):
                raise ValueError(f"imputation_params['window_size'] must be a positive integer. Got {window_size!r}.")
            _check_real_parameter(
                "imputation_params['window_size']", window_size, minimum=1, maximum=np.iinfo(np.int32).max
            )

    @staticmethod
    def _combine_detection_results(rpeaks: pd.DataFrame, results: pd.DataFrame | Sequence[pd.DataFrame]) -> pd.Series:
        """Validate the outlier masks and return the combined (OR) boolean mask."""
        items = [results] if isinstance(results, pd.DataFrame) else results
        message = "'outlier_detection_results' must be a dataframe or a non-empty list of dataframes."
        if not isinstance(items, Sequence) or isinstance(items, (str, bytes)) or len(items) == 0:
            raise ValidationError(message)
        for item in items:
            if not isinstance(item, pd.DataFrame):
                raise ValidationError(message)
            if not item.index.equals(rpeaks.index):
                raise ValidationError("'outlier_detection_results' must have the same index as 'rpeaks'.")
            if item.shape[1] == 0 or not all(pd.api.types.is_bool_dtype(dtype) for dtype in item.dtypes):
                raise ValidationError("'outlier_detection_results' must contain only boolean columns.")
            if item.isna().any(axis=None):
                raise ValidationError("'outlier_detection_results' must not contain missing values.")
        return pd.concat(list(items), axis=1).any(axis=1)

    @staticmethod
    def _interpolate_heart_rate(
        rpeaks: pd.DataFrame, n_samples: int, rr_missing_index: pd.Index, ecg_missing: np.ndarray
    ) -> np.ndarray:
        """Interpolate the heart rate of the R-peaks to all ECG samples; NaN at missing ECG samples."""
        if rr_missing_index.empty and not ecg_missing.any():
            return _call_backend(
                "Heart rate interpolation",
                nk.signal_interpolate,
                x_values=np.squeeze(rpeaks["r_peak_sample"].values),
                y_values=np.squeeze(rpeaks["heart_rate_bpm"].values),
                x_new=np.arange(0, n_samples),
            )
        hr_valid = rpeaks.dropna(subset=["r_peak_sample", "heart_rate_bpm"])
        if len(hr_valid) < 2:
            return np.full(n_samples, np.nan)
        heart_rate = np.asarray(
            _call_backend(
                "Heart rate interpolation",
                nk.signal_interpolate,
                x_values=hr_valid["r_peak_sample"].to_numpy(dtype=float),
                y_values=hr_valid["heart_rate_bpm"].to_numpy(dtype=float),
                x_new=np.arange(0, n_samples),
            ),
            dtype=float,
        )
        heart_rate[ecg_missing] = np.nan
        return heart_rate

    def correct_outlier(
        self,
        *,
        ecg: pd.DataFrame,
        rpeaks: pd.DataFrame,
        outlier_detection_results: pd.DataFrame | Sequence[pd.DataFrame],
    ) -> Self:
        """Correct outliers in the R-peak data.

        Parameters
        ----------
        ecg : :class:`~pandas.DataFrame`
            The ECG data.
        rpeaks : :class:`~pandas.DataFrame`
            The R-peak data.
        outlier_detection_results : list of :class:`~pandas.DataFrame`
            The results of the outlier detection algorithms.

        Returns
        -------
        Self
            The instance with ``ecg_processed_`` and ``points_`` set.

        Raises
        ------
        ValueError
            If ``imputation_type`` or ``imputation_params`` is invalid, or ``ecg`` contains infinite values.
        ValidationError
            If ``ecg`` is not a dataframe with a real-valued numeric column ``ecg`` (no MultiIndex columns),
            ``rpeaks`` is not a valid R-peak result dataframe (columns
            ``r_peak_time``, ``r_peak_sample``, ``rr_interval_ms``, and ``r_peak_quality``; unique index),
            ``outlier_detection_results`` are not boolean dataframes without missing values and with the index of
            ``rpeaks``, or the ``r_peak_time`` of an outlier is not in the index of ``ecg``.
        InsufficientRPeaksError
            If there are fewer than 3 R-peaks (before or after outlier removal).

        """
        _validate_ecg_input(ecg)
        _validate_rpeak_columns(
            rpeaks,
            ("r_peak_sample", "rr_interval_ms", "r_peak_quality"),
            unique_index=True,
            other_columns=("r_peak_time",),
        )
        self._assert_params()
        _assert_min_rpeaks(rpeaks, self._required_rpeaks(), type(self).__name__)
        outlier_detection_results = self._combine_detection_results(rpeaks, outlier_detection_results)
        removed_times = rpeaks.loc[outlier_detection_results, "r_peak_time"]
        if not removed_times.isin(ecg.index).all():
            raise ValidationError("The 'r_peak_time' of every outlier must be contained in the index of 'ecg'.")
        imputation_params = self.imputation_params if self.imputation_params is not None else {}
        rpeaks = rpeaks.copy()
        # RR intervals that are already missing (they span missing ECG samples) stay missing: only outliers are imputed
        rr_missing_index = rpeaks.index[rpeaks["rr_interval_ms"].isna().to_numpy()]
        ecg_missing = ecg["ecg"].isna().to_numpy() if "ecg" in ecg.columns else np.zeros(len(ecg), dtype=bool)
        # get the last sample because it will get lost when computing the RR interval
        # last_sample = rpeaks.iloc[-1]

        # mark all outliers in the rpeaks dataframe
        removed_beats = rpeaks.loc[outlier_detection_results.squeeze()]

        rpeaks = rpeaks.assign(r_peak_outlier=0)
        rpeaks.loc[outlier_detection_results] = pd.NA
        rpeaks = rpeaks.fillna({"r_peak_outlier": 1.0})

        if ecg is not None:
            # also mark outlier in the ECG signal dataframe
            ecg = ecg.assign(r_peak_outlier=0)
            ecg.loc[removed_beats["r_peak_time"], "r_peak_outlier"] = 1.0

        # replace the last beat by average
        # if "R_Peak_Quality" in rpeaks.columns:
        #     rpeaks.loc[last_sample.name] = [
        #         rpeaks["R_Peak_Quality"].mean(),
        #         last_sample["R_Peak_Idx"],
        #         rpeaks["RR_Interval"].mean(),
        #         0.0,
        #     ]

        if self.imputation_type == "moving_average":
            rpeaks["rr_interval_ms"] = rpeaks["rr_interval_ms"].fillna(
                rpeaks["rr_interval_ms"]
                .rolling(imputation_params.get("window_size", 21), center=True, min_periods=0)
                .mean()
            )

        # interpolate all columns (except rr_interval_ms if imputation_type is moving average)
        rpeaks = rpeaks.interpolate(method="linear", limit_direction="both")
        rpeaks.loc[rr_missing_index, "rr_interval_ms"] = np.nan
        # drop duplicate R peaks (can happen during outlier correction at edge cases)
        rpeaks = rpeaks.drop_duplicates(subset="r_peak_sample")
        # outlier removal can leave too few distinct peaks for the heart-rate interpolation
        _assert_min_rpeaks(
            rpeaks.dropna(subset=["r_peak_sample"]),
            self._required_rpeaks(),
            type(self).__name__,
            qualifier=" (after outlier removal)",
        )

        rpeaks = rpeaks.assign(heart_rate_bpm=(60 / rpeaks["rr_interval_ms"]) * 1000)
        ecg = ecg.assign(heart_rate_bpm=self._interpolate_heart_rate(rpeaks, len(ecg), rr_missing_index, ecg_missing))

        rpeaks = rpeaks.assign(r_peak_sample=rpeaks["r_peak_sample"].round())
        # reindex
        rpeaks = rpeaks.reset_index(drop=True)
        # rpeaks = rpeaks.reset_index()
        # rpeaks = rpeaks.rename(columns={"heartbeat_id": "heartbeat_id_original"})
        rpeaks.index.name = "heartbeat_id"

        # reorder columns
        rpeaks = rpeaks[
            [
                "r_peak_time",
                "r_peak_sample",
                "rr_interval_ms",
                "heart_rate_bpm",
                "r_peak_quality",
                "r_peak_outlier",
                # "heartbeat_id_original",
            ]
        ]
        rpeaks = rpeaks.astype(
            {
                "r_peak_sample": "Int64",
                "rr_interval_ms": "Float64",
                "heart_rate_bpm": "Float64",
                "r_peak_quality": "Float64",
                "r_peak_outlier": "Int64",
                # "heartbeat_id_original": "Int64",
            }
        )

        self.ecg_processed_ = ecg
        self.points_ = rpeaks
        return self
