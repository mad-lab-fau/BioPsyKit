"""Shared helpers to compute HRV from R-peaks with the ECG pipeline algorithms.

The helpers wire R-peak correction and HRV extraction in the same way as
:class:`~biopsykit.signals.ecg.EcgProcessingPipeline` and are used by the protocol classes and the HRV plots.
"""

import warnings
from functools import lru_cache
from typing import Literal

import numpy as np
import pandas as pd

from biopsykit.signals.ecg._rpeak_validation import _validate_sampling_rate_hz
from biopsykit.signals.ecg.hrv_extraction import HrvExtraction
from biopsykit.signals.ecg.outlier_correction import RPeakOutlierCorrectionHrvLipponen2019
from biopsykit.utils.dtypes import is_r_peak_result_dataframe
from biopsykit.utils.exceptions import ValidationError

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
        raise TypeError(
            "hrv_r_peak_correction_algo must be a RPeakOutlierCorrectionHrvLipponen2019, None, or 'default'."
        )
    if hrv_extraction_algo is None:
        hrv_extraction_algo = HrvExtraction()
    elif not isinstance(hrv_extraction_algo, HrvExtraction):
        raise TypeError("hrv_extraction_algo must be a HrvExtraction or None.")
    correction = None if hrv_r_peak_correction_algo is None else hrv_r_peak_correction_algo.clone()
    return correction, hrv_extraction_algo.clone()


def _check_sampling_rate(sampling_rate_hz: float) -> float:
    return _validate_sampling_rate_hz(sampling_rate_hz, "sampling_rate_hz")


def _check_rpeaks(rpeaks: pd.DataFrame, require_rr_interval: bool) -> bool:
    """Validate R-peaks and return whether they contain missing values.

    Raises
    ------
    ValueError
        If the structure is invalid (including complex values), values are infinite, RR intervals are not positive,
        or R-peak samples are not strictly increasing.

    """
    try:
        is_r_peak_result_dataframe(rpeaks, require_rr_interval=require_rr_interval)
    except ValidationError as e:
        raise ValueError(str(e)) from e
    columns = ["r_peak_sample", "rr_interval_ms"] if require_rr_interval else ["r_peak_sample"]
    values = rpeaks[columns].to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        raise ValueError("R-peak data must not contain infinite values.")
    if require_rr_interval:
        rr_valid = values[~np.isnan(values[:, 1]), 1]
        if (rr_valid <= 0).any():
            raise ValueError("'rr_interval_ms' must be positive.")
    has_missing = bool(np.isnan(values).any())
    if not has_missing and (np.diff(values[:, 0]) <= 0).any():
        raise ValueError("'r_peak_sample' must be strictly increasing.")
    return has_missing


_SCHEMA_REFERENCE_RATE_HZ = 1000


@lru_cache(maxsize=32)
def _hrv_column_schema(hrv_types: tuple[str, ...]) -> tuple[str, ...]:
    """Return the output columns of ``HrvExtraction`` for the given HRV types.

    The columns are derived by running the extraction on a deterministic, regular reference series of R-peaks.
    The column set does not depend on the sampling rate, so the reference series always uses 1000 Hz (and thus also
    works for the user's very low sampling rates). Some nonlinear columns depend on the recording length, so the
    schema reflects a recording of about 8 minutes. NeuroKit offers no static list of the columns, and other phases
    of the same call may not exist (e.g., a single subject with one missing phase), hence the reference series.
    Columns that exist for other (longer or shorter) recordings are aligned by ``pandas.concat`` and are NaN where a
    recording does not provide them.
    """
    fs = _SCHEMA_REFERENCE_RATE_HZ
    rng = np.random.default_rng(0)
    rr_samples = np.round(fs * (0.8 + 0.05 * rng.standard_normal(600))).astype(int)
    reference = pd.DataFrame({"r_peak_sample": np.cumsum(rr_samples)})
    extraction = HrvExtraction(hrv_types=list(hrv_types))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        extraction.extract(rpeaks=reference, sampling_rate_hz=fs)
    return tuple(extraction.hrv_extracted_.columns)


def _nan_hrv(extraction: HrvExtraction) -> pd.DataFrame:
    columns = _hrv_column_schema(tuple(extraction._sanitize_hrv_types()))
    return pd.DataFrame(np.nan, index=pd.RangeIndex(1), columns=list(columns))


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

    Returns
    -------
    :class:`~pandas.DataFrame`
        dataframe with one row of HRV parameters. If the R-peak data are empty or contain missing values, all
        parameters of the configured HRV types are NaN.

    Raises
    ------
    ValueError
        If the R-peak data are invalid (wrong columns, complex or infinite values, non-positive RR intervals,
        non-increasing samples) or the sampling rate is invalid.
    :class:`~biopsykit.utils.exceptions.InsufficientRPeaksError`
        If there are too few R-peaks for the correction or the requested HRV types.

    """
    sampling_rate_hz = _check_sampling_rate(sampling_rate_hz)
    has_missing = _check_rpeaks(rpeaks, require_rr_interval=correction is not None)
    if has_missing or len(rpeaks) == 0:
        # unavailable recording (no R-peaks at all) or missing values: NaN for every HRV parameter. Non-empty
        # recordings with too few R-peaks are invalid input and raise InsufficientRPeaksError below.
        return _nan_hrv(extraction)
    rpeaks_hrv = _apply_correction(rpeaks, sampling_rate_hz, correction)
    extraction.extract(rpeaks=rpeaks_hrv, sampling_rate_hz=sampling_rate_hz)
    return extraction.hrv_extracted_.copy(deep=True)
