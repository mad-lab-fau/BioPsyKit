"""Shared helpers to compute HRV from R-peaks with the ECG pipeline algorithms.

The helpers wire R-peak correction and HRV extraction in the same way as
:class:`~biopsykit.signals.ecg.EcgProcessingPipeline` and are used by the protocol classes and the HRV plots.
"""

import warnings
from typing import Literal

import pandas as pd

from biopsykit.signals.ecg._rpeak_validation import (
    _check_rpeak_values,
    _validate_rpeaks_schema,
    _validate_sampling_rate_hz,
    _validate_step,
)
from biopsykit.signals.ecg.event_extraction import BaseEcgExtraction
from biopsykit.signals.ecg.hrv_extraction import HrvExtraction
from biopsykit.signals.ecg.outlier_correction import RPeakOutlierCorrection, RPeakOutlierCorrectionHrvLipponen2019
from biopsykit.utils.exceptions import InsufficientRPeaksError

__all__ = ["HRV_ALGO_DEFAULT", "compute_hrv_from_rpeaks", "correct_rpeaks_for_hrv", "resolve_hrv_algos"]

HRV_ALGO_DEFAULT = "default"
"""Sentinel to select the default R-peak correction (:class:`RPeakOutlierCorrectionHrvLipponen2019`)."""


def resolve_hrv_algos(
    hrv_r_peak_correction_algo: RPeakOutlierCorrectionHrvLipponen2019 | Literal["default"] | None,
    hrv_extraction_algo: HrvExtraction | None,
) -> tuple[RPeakOutlierCorrectionHrvLipponen2019 | None, HrvExtraction]:
    """Resolve defaults and return unexecuted clones of the HRV algorithms.

    Parameters
    ----------
    hrv_r_peak_correction_algo : RPeakOutlierCorrectionHrvLipponen2019 or None or "default"
        R-peak correction applied before HRV extraction. ``"default"`` uses a new
        ``RPeakOutlierCorrectionHrvLipponen2019``, ``None`` disables the correction.
    hrv_extraction_algo : :class:`~biopsykit.signals.ecg.hrv_extraction.HrvExtraction` or None
        HRV extraction algorithm. ``None`` uses a new ``HrvExtraction`` with its default parameters.

    Returns
    -------
    tuple
        clone of the correction algorithm (or ``None``) and clone of the extraction algorithm. The passed
        instances are never executed or modified.

    """
    if isinstance(hrv_r_peak_correction_algo, str):
        if hrv_r_peak_correction_algo != HRV_ALGO_DEFAULT:
            raise ValueError("hrv_r_peak_correction_algo must be an algorithm instance, None, or 'default'.")
        hrv_r_peak_correction_algo = RPeakOutlierCorrectionHrvLipponen2019()
    elif hrv_r_peak_correction_algo is not None and not isinstance(
        hrv_r_peak_correction_algo, RPeakOutlierCorrectionHrvLipponen2019
    ):
        raise ValueError(
            "hrv_r_peak_correction_algo must be a RPeakOutlierCorrectionHrvLipponen2019, None, or 'default'."
        )
    if hrv_extraction_algo is None:
        hrv_extraction_algo = HrvExtraction()
    elif not isinstance(hrv_extraction_algo, HrvExtraction):
        raise ValueError("hrv_extraction_algo must be a HrvExtraction or None.")
    _check_hrv_algos(hrv_r_peak_correction_algo, hrv_extraction_algo)
    correction = None if hrv_r_peak_correction_algo is None else hrv_r_peak_correction_algo.clone()
    return correction, hrv_extraction_algo.clone()


def _check_hrv_algos(
    correction: RPeakOutlierCorrectionHrvLipponen2019 | None,
    extraction: HrvExtraction | None,
    *,
    optional: bool = False,
) -> None:
    """Validate type and parameters of both HRV algorithms; must run before any correction is executed.

    Raises
    ------
    ValueError
        If an algorithm has the wrong type or invalid parameters (e.g., an invalid ``hrv_types``).

    """
    _validate_step(
        "hrv_r_peak_correction_algo",
        correction,
        RPeakOutlierCorrectionHrvLipponen2019,
        "correct_outlier_hrv",
        optional=True,
        reject=(RPeakOutlierCorrection,),
    )
    _validate_step(
        "hrv_extraction_algo", extraction, HrvExtraction, "extract_hrv", optional=optional, reject=(BaseEcgExtraction,)
    )
    if extraction is not None:
        extraction._assert_params()


def _check_sampling_rate(sampling_rate_hz: float) -> float:
    return _validate_sampling_rate_hz(sampling_rate_hz, "sampling_rate_hz")


def _check_rpeaks(rpeaks: pd.DataFrame, require_rr_interval: bool) -> bool:
    """Validate R-peaks and return whether they contain missing values.

    Raises
    ------
    ValidationError
        If the structure is invalid (including complex values). ``ValidationError`` is a ``ValueError``.
    ValueError
        If values are infinite, RR intervals are not positive, or R-peak samples are not strictly increasing.

    """
    _validate_rpeaks_schema(rpeaks, require_rr_interval=require_rr_interval)
    return _check_rpeak_values(rpeaks, require_rr_interval)


def correct_rpeaks_for_hrv(
    rpeaks: pd.DataFrame, sampling_rate_hz: float, correction: RPeakOutlierCorrectionHrvLipponen2019 | None
) -> pd.DataFrame:
    """Apply the (cloned) HRV R-peak correction and return the corrected R-peaks.

    Parameters
    ----------
    rpeaks : :obj:`~biopsykit.utils.dtypes.RPeakResultDataFrame`
        R-peaks. Needs ``rr_interval_ms`` if ``correction`` is not ``None``.
    sampling_rate_hz : float
        sampling rate of the ECG signal in Hz
    correction : :class:`~biopsykit.signals.ecg.outlier_correction.RPeakOutlierCorrectionHrvLipponen2019` or None
        correction algorithm (already resolved, see :func:`resolve_hrv_algos`) or ``None`` for no correction

    Returns
    -------
    :obj:`~biopsykit.utils.dtypes.RPeakResultDataFrame`
        corrected R-peaks (only ``r_peak_sample``), or the input R-peaks if ``correction`` is ``None``

    Raises
    ------
    ValueError
        If the R-peak data are invalid or contain missing values (a plot or correction cannot handle them).
    :class:`~biopsykit.utils.exceptions.InsufficientRPeaksError`
        If there are too few R-peaks.

    """
    _check_hrv_algos(correction, None, optional=True)
    sampling_rate_hz = _check_sampling_rate(sampling_rate_hz)
    if _check_rpeaks(rpeaks, require_rr_interval=correction is not None):
        raise ValueError(
            "R-peak data contain missing values. Plots and R-peak correction need complete R-peaks; "
            "remove or impute missing R-peaks first."
        )
    return _apply_correction(rpeaks, sampling_rate_hz, correction)


def _apply_correction(
    rpeaks: pd.DataFrame, sampling_rate_hz: float, correction: RPeakOutlierCorrectionHrvLipponen2019 | None
) -> pd.DataFrame:
    if correction is None:
        return rpeaks
    correction.correct_outlier(rpeaks=rpeaks.copy(deep=True), sampling_rate_hz=sampling_rate_hz)
    return correction.points_.copy(deep=True)


def compute_hrv_from_rpeaks(
    rpeaks: pd.DataFrame,
    sampling_rate_hz: float,
    correction: RPeakOutlierCorrectionHrvLipponen2019 | None,
    extraction: HrvExtraction,
    label: str | None = None,
) -> pd.DataFrame:
    """Compute HRV the same way as :class:`~biopsykit.signals.ecg.EcgProcessingPipeline` does.

    Parameters
    ----------
    rpeaks : :obj:`~biopsykit.utils.dtypes.RPeakResultDataFrame`
        R-peaks of one recording or phase. Needs ``rr_interval_ms`` if ``correction`` is not ``None``.
    sampling_rate_hz : float
        sampling rate of the ECG signal in Hz
    correction : :class:`~biopsykit.signals.ecg.outlier_correction.RPeakOutlierCorrectionHrvLipponen2019` or None
        correction algorithm (already resolved, see :func:`resolve_hrv_algos`) or ``None`` for no correction
    extraction : :class:`~biopsykit.signals.ecg.hrv_extraction.HrvExtraction`
        HRV extraction algorithm (already resolved, see :func:`resolve_hrv_algos`)
    label : str, optional
        description of the recording or phase (e.g., subject and phase) used in the warning for too few R-peaks.
        Default: ``None``

    Returns
    -------
    :class:`~pandas.DataFrame`
        dataframe with one row of HRV parameters. If ``r_peak_sample`` contains missing values, there are no R-peaks,
        or there are too few R-peaks for the correction or the requested HRV types, all parameters of the configured
        HRV types are NaN. A warning (naming ``label``) is emitted for no or too few R-peaks, not for missing values.
        Missing ``rr_interval_ms`` values mark RR intervals that span gaps in the ECG; they are excluded from the HRV
        (see :class:`~biopsykit.signals.ecg.hrv_extraction.HrvExtraction`).

    Raises
    ------
    ValueError
        If the R-peak data are invalid (wrong columns, complex or infinite values, non-positive RR intervals,
        non-increasing samples) or the sampling rate is invalid.
    EcgProcessingError
        If NeuroKit fails on valid input.

    """
    _check_hrv_algos(correction, extraction)
    sampling_rate_hz = _check_sampling_rate(sampling_rate_hz)
    _check_rpeaks(rpeaks, require_rr_interval=correction is not None)
    where = f" for {label}" if label else ""
    if rpeaks["r_peak_sample"].isna().any():
        # missing R-peaks: NaN for every HRV parameter. Missing RR intervals (gaps in the ECG) are handled by the
        # correction and the extraction.
        return extraction._nan_result()
    if len(rpeaks) == 0:
        warnings.warn(f"HRV is NaN{where}: there are no R-peaks.", UserWarning, stacklevel=2)
        return extraction._nan_result()
    try:
        rpeaks_hrv = _apply_correction(rpeaks, sampling_rate_hz, correction)
        extraction.extract(rpeaks=rpeaks_hrv, sampling_rate_hz=sampling_rate_hz)
    except InsufficientRPeaksError as e:
        # one phase with too few R-peaks must not abort the computation for all other subjects and phases
        warnings.warn(f"HRV is NaN{where}: {e}", UserWarning, stacklevel=2)
        return extraction._nan_result()
    return extraction.hrv_extracted_.copy(deep=True)
