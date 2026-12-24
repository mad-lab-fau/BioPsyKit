from collections.abc import Sequence
from typing import Any, ClassVar

import neurokit2 as nk
import numpy as np
import pandas as pd
from tpcp import Algorithm
from typing_extensions import Self

from biopsykit.signals.ecg._rpeak_validation import _assert_min_rpeaks, _validate_rpeak_columns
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

    def _check_imputation_type_valid(self):
        if self.imputation_type not in self.IMPUTATION_TYPES:
            raise ValueError(
                f"Invalid imputation type '{self.imputation_type}'. Valid options are: {self.IMPUTATION_TYPES}."
            )

    @staticmethod
    def _validate_detection_results(rpeaks: pd.DataFrame, results: pd.DataFrame | Sequence[pd.DataFrame]) -> None:
        items = [results] if isinstance(results, pd.DataFrame) else results
        if not isinstance(items, Sequence) or isinstance(items, (str, bytes)) or len(items) == 0:
            raise ValidationError("'outlier_detection_results' must be a dataframe or a non-empty list of dataframes.")
        for item in items:
            if not isinstance(item, pd.DataFrame):
                raise ValidationError(
                    "'outlier_detection_results' must be a dataframe or a non-empty list of dataframes."
                )
            if not item.index.equals(rpeaks.index):
                raise ValidationError("'outlier_detection_results' must have the same index as 'rpeaks'.")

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
        ValidationError
            If ``ecg`` is not a dataframe, ``rpeaks`` is not a valid R-peak result dataframe (columns
            ``r_peak_time``, ``r_peak_sample``, ``rr_interval_ms``, and ``r_peak_quality``; unique index), or
            ``outlier_detection_results`` are not dataframes with the index of ``rpeaks``.
        InsufficientRPeaksError
            If there are fewer than 3 R-peaks (before or after outlier removal).
        ValueError
            If ``imputation_type`` is invalid.

        """
        if not isinstance(ecg, pd.DataFrame):
            raise ValidationError("The ECG data must be a dataframe.")
        _validate_rpeak_columns(rpeaks, ("r_peak_sample", "rr_interval_ms", "r_peak_quality"), unique_index=True)
        if "r_peak_time" not in rpeaks.columns:
            raise ValidationError("The R-peak data are missing the required column 'r_peak_time'.")
        _assert_min_rpeaks(rpeaks, self._required_rpeaks(), type(self).__name__)
        self._check_imputation_type_valid()
        self._validate_detection_results(rpeaks, outlier_detection_results)
        imputation_params = self.imputation_params if self.imputation_params is not None else {}
        rpeaks = rpeaks.copy()
        # get the last sample because it will get lost when computing the RR interval
        # last_sample = rpeaks.iloc[-1]

        if isinstance(outlier_detection_results, Sequence):
            outlier_detection_results = pd.concat(outlier_detection_results, axis=1)
        outlier_detection_results = outlier_detection_results.any(axis=1)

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
        heart_rate_interpolated = nk.signal_interpolate(
            x_values=np.squeeze(rpeaks["r_peak_sample"].values),
            y_values=np.squeeze(rpeaks["heart_rate_bpm"].values),
            x_new=np.arange(0, len(ecg)),
        )
        ecg = ecg.assign(heart_rate_bpm=heart_rate_interpolated)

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
