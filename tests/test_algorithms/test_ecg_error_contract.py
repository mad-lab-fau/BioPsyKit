"""Uniform error contract of the ECG processing steps.

Every invalid-input error is a ``ValueError``; the exact class depends on the cause (see the CHANGELOG).
"""

import pytest

from biopsykit.utils import exceptions
from biopsykit.utils.exceptions import (
    EcgProcessingError,
    InsufficientRPeaksError,
    InsufficientSignalDurationError,
    ValidationError,
)


def test_exception_hierarchy():
    assert issubclass(ValidationError, ValueError)
    assert issubclass(EcgProcessingError, ValueError)
    assert issubclass(InsufficientRPeaksError, EcgProcessingError)
    assert issubclass(InsufficientSignalDurationError, ValueError)
    assert not issubclass(InsufficientSignalDurationError, EcgProcessingError)
    assert not issubclass(ValidationError, EcgProcessingError)


@pytest.mark.parametrize("name", ["InsufficientRPeaksError", "InsufficientSignalDurationError", "ValidationError"])
def test_exceptions_exported(name):
    assert name in exceptions.__all__


# --- shared fixtures ---------------------------------------------------------------------------------------------

import warnings  # noqa: E402

import neurokit2 as nk  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from biopsykit.example_data import get_ecg_example  # noqa: E402
from biopsykit.signals.ecg.event_extraction import RPeakExtractionNeurokit  # noqa: E402
from biopsykit.signals.ecg.preprocessing import EcgPreprocessingNeurokit  # noqa: E402

MODES = ["raise", "warn", "ignore"]
EMPTY_POINTS_COLUMNS = ["r_peak_time", "r_peak_sample", "rr_interval_ms", "r_peak_quality", "heart_rate_bpm"]


@pytest.fixture(scope="module")
def example_ecg():
    ecg, fs = get_ecg_example()
    return ecg[["ecg"]], fs


@pytest.fixture(scope="module")
def example_clean(example_ecg):
    ecg, fs = example_ecg
    return EcgPreprocessingNeurokit(method="neurokit").clean(ecg=ecg, sampling_rate_hz=fs).ecg_clean_, fs


def _crop(df: pd.DataFrame, seconds: float, fs: float) -> pd.DataFrame:
    return df.iloc[: int(round(seconds * fs))]


def _extract(mode, ecg, fs, **kwargs):
    algo = RPeakExtractionNeurokit(handle_missing_events=mode, **kwargs)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        algo.extract(ecg=ecg, sampling_rate_hz=fs)
    return algo, caught


def _assert_empty_typed(algo, ecg):
    assert list(algo.points_.columns) == EMPTY_POINTS_COLUMNS
    assert len(algo.points_) == 0
    assert algo.points_.index.name == "heartbeat_id"
    assert len(algo.ecg_processed_) == len(ecg)
    assert algo.ecg_processed_["r_peak_indicator"].eq(0).all()
    assert algo.ecg_processed_["heart_rate_bpm"].isna().all()


# --- RPeakExtractionNeurokit: parameters and sampling rate (never via handle_missing_events) -----------------------


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("method", ["foo", "", None, 3, "neurokit3"])
def test_extractor_invalid_method_raises_value_error_in_every_mode(mode, method, example_clean):
    # #123: an invalid method was swallowed under warn/ignore
    ecg, fs = example_clean
    with pytest.raises(ValueError, match="method"):
        RPeakExtractionNeurokit(handle_missing_events=mode, method=method).extract(ecg=ecg, sampling_rate_hz=fs)


@pytest.mark.parametrize("method", RPeakExtractionNeurokit.SUPPORTED_METHODS)
def test_extractor_supported_methods_are_known_to_neurokit(method):
    # raises ValueError("... not implemented") for unknown names; the ts2vg based methods are only imported when run
    from neurokit2.ecg.ecg_findpeaks import _ecg_findpeaks_findmethod

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert callable(_ecg_findpeaks_findmethod(method))


@pytest.mark.parametrize("method", ["Neurokit", "NK2", "pantompkins1985"])
def test_extractor_accepts_supported_method_names_case_insensitively(method, example_clean):
    ecg, fs = example_clean
    algo, _ = _extract("raise", _crop(ecg, 20, fs), fs, method=method)
    assert len(algo.points_) > 10


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fs", [np.nan, np.inf, 0, -256, True, "256", None])
def test_extractor_invalid_sampling_rate_raises_in_every_mode(mode, fs, example_clean):
    ecg, _ = example_clean
    with pytest.raises(EcgProcessingError) as err:
        RPeakExtractionNeurokit(handle_missing_events=mode).extract(ecg=_crop(ecg, 20, 256), sampling_rate_hz=fs)
    assert isinstance(err.value, ValueError)


def test_extractor_invalid_handle_missing_events_raises_value_error(example_clean):
    ecg, fs = example_clean
    with pytest.raises(ValueError, match="handle_missing_events"):
        RPeakExtractionNeurokit(handle_missing_events="foo").extract(ecg=ecg, sampling_rate_hz=fs)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", ["ndarray", "series", "wrong_column", "two_columns", "list"])
def test_extractor_wrong_schema_raises_validation_error(mode, kind, example_clean):
    ecg, fs = example_clean
    ecg = _crop(ecg, 20, fs)
    data = {
        "ndarray": ecg["ecg"].to_numpy(),
        "series": ecg["ecg"],
        "wrong_column": ecg.rename(columns={"ecg": "x"}),
        "two_columns": ecg.assign(other=1.0),
        "list": [1.0, 2.0],
    }[kind]
    with pytest.raises(ValidationError) as err:
        RPeakExtractionNeurokit(handle_missing_events=mode).extract(ecg=data, sampling_rate_hz=fs)
    assert isinstance(err.value, ValueError)


# --- RPeakExtractionNeurokit: unavailable R-peaks (via handle_missing_events) --------------------------------------


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("seconds", [0.0, 0.004, 0.008, 0.5, 0.99])
def test_extractor_too_short_signal(mode, seconds, example_clean):
    # 0 s (empty) and 1 sample used to give "at least two samples" / a raw NeuroKit TypeError (2 samples up to ~0.5 s)
    ecg, fs = example_clean
    short = _crop(ecg, seconds, fs)
    if mode == "raise":
        with pytest.raises(InsufficientSignalDurationError) as err:
            _extract(mode, short, fs)
        assert isinstance(err.value, ValueError)
        assert not isinstance(err.value, EcgProcessingError)
        return
    algo, caught = _extract(mode, short, fs)
    assert len(caught) == (1 if mode == "warn" else 0)
    _assert_empty_typed(algo, short)


def test_extractor_minimum_duration_is_inclusive(example_clean):
    # exactly the minimum duration passes the duration check (and then only has too few R-peaks)
    ecg, fs = example_clean
    with pytest.raises(InsufficientRPeaksError):
        _extract("raise", _crop(ecg, RPeakExtractionNeurokit.MIN_DURATION_S, fs), fs)


@pytest.mark.parametrize("mode", MODES)
def test_extractor_all_nan_is_no_rpeaks(mode, example_clean):
    ecg, fs = example_clean
    nan_ecg = _crop(ecg, 20, fs).assign(ecg=np.nan)
    if mode == "raise":
        with pytest.raises(InsufficientRPeaksError, match="missing values"):
            _extract(mode, nan_ecg, fs)
        return
    algo, caught = _extract(mode, nan_ecg, fs)
    assert len(caught) == (1 if mode == "warn" else 0)
    _assert_empty_typed(algo, nan_ecg)


@pytest.mark.parametrize("mode", MODES)
def test_extractor_flat_signal_has_too_few_rpeaks(mode, example_clean):
    ecg, fs = example_clean
    flat = _crop(ecg, 20, fs).assign(ecg=0.0)
    if mode == "raise":
        with pytest.raises(InsufficientRPeaksError):
            _extract(mode, flat, fs)
        return
    algo, caught = _extract(mode, flat, fs)
    assert len(caught) == (1 if mode == "warn" else 0)
    _assert_empty_typed(algo, flat)


@pytest.mark.parametrize("mode", MODES)
def test_extractor_partly_nan_warns_with_count_and_keeps_detection(mode, example_clean):
    ecg, fs = example_clean
    full = _crop(ecg, 20, fs)
    nan_ecg = full.copy()
    nan_ecg.iloc[1000:1010] = np.nan
    expected, _ = _extract("ignore", nan_ecg, fs)
    algo, caught = _extract(mode, nan_ecg, fs)
    missing = [str(w.message) for w in caught if "missing samples" in str(w.message)]
    assert len(missing) == (0 if mode == "ignore" else 1)
    if missing:
        assert "10 missing samples" in missing[0]
    # the detection itself equals the one of the plain NeuroKit call (same peaks as without the warning)
    _, peaks = nk.ecg_peaks(nan_ecg["ecg"], sampling_rate=int(fs))
    np.testing.assert_array_equal(algo.points_["r_peak_sample"], peaks["ECG_R_Peaks"])
    pd.testing.assert_frame_equal(algo.points_, expected.points_)


@pytest.mark.parametrize("mode", MODES)
def test_extractor_short_but_valid_signal_keeps_peaks_with_nan_quality(mode, example_clean):
    # 3.5 s of the example ECG: 4 valid R-peaks, the NeuroKit quality estimation needs about 4 s
    ecg, fs = example_clean
    short = _crop(ecg, 3.5, fs)
    algo, caught = _extract(mode, short, fs)
    quality_warnings = [w for w in caught if "quality" in str(w.message)]
    assert len(quality_warnings) == (0 if mode == "ignore" else 1)
    assert len(algo.points_) == 4
    assert algo.points_["r_peak_quality"].isna().all()
    assert algo.ecg_processed_["ecg_quality"].isna().all()
    _, peaks = nk.ecg_peaks(short["ecg"], sampling_rate=int(fs))
    np.testing.assert_array_equal(algo.points_["r_peak_sample"], peaks["ECG_R_Peaks"])


@pytest.mark.parametrize("mode", MODES)
def test_extractor_backend_failure_on_valid_input_is_never_swallowed(mode, example_clean):
    # manikandan2012 fails for signals of up to ~2.25 s inside NeuroKit
    ecg, fs = example_clean
    with pytest.raises(EcgProcessingError) as err:
        _extract(mode, _crop(ecg, 1.5, fs), fs, method="manikandan2012")
    assert isinstance(err.value.__cause__, ValueError)
    assert not isinstance(err.value, (InsufficientRPeaksError,))
