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
def test_extractor_partly_nan_warns_with_count_and_detects_after_gap(mode, example_clean):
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
    # NeuroKit finds no R-peaks after the first NaN, so the detection runs on a gap-filled copy and drops peaks in the
    # gap; the warning mode does not change the result
    _, peaks = nk.ecg_peaks(nan_ecg["ecg"].ffill().bfill(), sampling_rate=int(fs))
    expected_peaks = [p for p in peaks["ECG_R_Peaks"] if not 1000 <= p < 1010]
    np.testing.assert_array_equal(algo.points_["r_peak_sample"], expected_peaks)
    assert (algo.points_["r_peak_sample"] >= 1010).sum() > 10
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
    # re-pinned: manikandan2012 (short signals) is a predictable duration limit and follows the duration policy now.
    # gamboa2008 fails inside NeuroKit for the example ECG at any duration: a genuine backend failure.
    ecg, fs = example_clean
    with pytest.raises(EcgProcessingError) as err:
        _extract(mode, _crop(ecg, 20, fs), fs, method="gamboa2008")
    assert isinstance(err.value.__cause__, Exception)
    assert not isinstance(err.value, (InsufficientRPeaksError,))


# --- standalone steps: sampling rate, schema, parameters -----------------------------------------------------------

from biopsykit.signals.ecg.hrv_extraction import HrvExtraction  # noqa: E402
from biopsykit.signals.ecg.outlier_correction import (  # noqa: E402
    RPeakOutlierCorrection,
    RPeakOutlierCorrectionHrvLipponen2019,
    RPeakOutlierDetectionBerntson1990,
    RPeakOutlierDetectionChain,
    RPeakOutlierDetectionCorrelation,
    RPeakOutlierDetectionPhysiological,
    RPeakOutlierDetectionQuality,
    RPeakOutlierDetectionRRDiffIntervalStatistics,
    RPeakOutlierDetectionRRIntervalStatistics,
)


@pytest.fixture(scope="module")
def extracted(example_clean):
    ecg, fs = example_clean
    algo = RPeakExtractionNeurokit(handle_missing_events="raise").extract(ecg=_crop(ecg, 60, fs), sampling_rate_hz=fs)
    return algo.ecg_processed_, algo.points_, fs


def _detector_chain():
    return RPeakOutlierDetectionChain(
        detectors=[("berntson", RPeakOutlierDetectionBerntson1990()), ("quality", RPeakOutlierDetectionQuality())]
    )


DETECTORS = [
    RPeakOutlierDetectionBerntson1990,
    RPeakOutlierDetectionPhysiological,
    RPeakOutlierDetectionRRIntervalStatistics,
    RPeakOutlierDetectionRRDiffIntervalStatistics,
    RPeakOutlierDetectionQuality,
    RPeakOutlierDetectionCorrelation,
    _detector_chain,
]


def _run_detector(factory, ecg, rpeaks, fs):
    return factory().detect_outlier(ecg=ecg, rpeaks=rpeaks, sampling_rate_hz=fs)


def _run_correction(ecg, rpeaks, fs, **kwargs):  # noqa: ARG001
    mask = pd.DataFrame({"is_outlier": False}, index=rpeaks.index) if isinstance(rpeaks, pd.DataFrame) else None
    return RPeakOutlierCorrection(**kwargs).correct_outlier(ecg=ecg, rpeaks=rpeaks, outlier_detection_results=mask)


def _run_lipponen(ecg, rpeaks, fs):  # noqa: ARG001
    return RPeakOutlierCorrectionHrvLipponen2019().correct_outlier(rpeaks=rpeaks, sampling_rate_hz=fs)


def _run_hrv(ecg, rpeaks, fs, hrv_types="time"):  # noqa: ARG001
    return HrvExtraction(hrv_types=hrv_types).extract(rpeaks=rpeaks, sampling_rate_hz=fs)


# every R-peak consumer: (id, runner(ecg, rpeaks, fs), takes_sampling_rate)
CONSUMERS = [
    (f"{getattr(f, '__name__', 'chain')}", lambda e, r, fs, f=f: _run_detector(f, e, r, fs), True) for f in DETECTORS
]
CONSUMERS += [
    ("RPeakOutlierCorrection", _run_correction, False),
    ("Lipponen", _run_lipponen, True),
    ("HrvExtraction", _run_hrv, True),
]
CONSUMER_IDS = [c[0] for c in CONSUMERS]


@pytest.mark.parametrize(("name", "run", "takes_fs"), CONSUMERS, ids=CONSUMER_IDS)
def test_consumers_accept_valid_input(name, run, takes_fs, extracted):
    ecg, rpeaks, fs = extracted
    run(ecg, rpeaks, fs)


@pytest.mark.parametrize(("name", "run", "takes_fs"), CONSUMERS, ids=CONSUMER_IDS)
@pytest.mark.parametrize("fs", [np.nan, np.inf, 0, -1, True, "256", None])
def test_consumers_validate_sampling_rate(name, run, takes_fs, fs, extracted):
    if not takes_fs:
        pytest.skip("takes no sampling rate")
    ecg, rpeaks, _ = extracted
    with pytest.raises(EcgProcessingError) as err:
        run(ecg, rpeaks, fs)
    assert isinstance(err.value, ValueError)


@pytest.mark.parametrize(("name", "run", "takes_fs"), CONSUMERS, ids=CONSUMER_IDS)
@pytest.mark.parametrize("kind", ["ndarray", "list", "none", "series", "empty_frame", "string_samples"])
def test_consumers_validate_rpeak_schema(name, run, takes_fs, kind, extracted):
    ecg, rpeaks, fs = extracted
    bad = {
        "ndarray": rpeaks["r_peak_sample"].to_numpy(),
        "list": [1, 2, 3, 4],
        "none": None,
        "series": rpeaks["r_peak_sample"],
        "empty_frame": pd.DataFrame(),
        "string_samples": rpeaks.assign(**{c: rpeaks[c].astype(str) for c in rpeaks.columns}),
    }[kind]
    with pytest.raises(ValidationError) as err:
        run(ecg, bad, fs)
    assert isinstance(err.value, ValueError)


@pytest.mark.parametrize("name", ["RPeakOutlierCorrection", "Lipponen", "HrvExtraction"])
def test_non_detector_consumers_reject_missing_required_columns(name, extracted):
    ecg, rpeaks, fs = extracted
    run = {"RPeakOutlierCorrection": _run_correction, "Lipponen": _run_lipponen, "HrvExtraction": _run_hrv}[name]
    with pytest.raises(ValidationError):
        run(ecg, rpeaks.drop(columns=["r_peak_sample"]), fs)
    if name != "HrvExtraction":
        with pytest.raises(ValidationError):
            run(ecg, rpeaks.drop(columns=["rr_interval_ms"]), fs)


@pytest.mark.parametrize(
    ("factory", "column"),
    [
        (RPeakOutlierDetectionBerntson1990, "rr_interval_ms"),
        (RPeakOutlierDetectionPhysiological, "rr_interval_ms"),
        (RPeakOutlierDetectionRRIntervalStatistics, "rr_interval_ms"),
        (RPeakOutlierDetectionRRDiffIntervalStatistics, "rr_interval_ms"),
        (RPeakOutlierDetectionQuality, "r_peak_quality"),
        (RPeakOutlierDetectionCorrelation, "r_peak_sample"),
        (_detector_chain, "rr_interval_ms"),
    ],
)
def test_detectors_reject_missing_used_column(factory, column, extracted):
    ecg, rpeaks, fs = extracted
    with pytest.raises(ValidationError):
        _run_detector(factory, ecg, rpeaks.drop(columns=[column]), fs)


@pytest.mark.parametrize("factory", DETECTORS, ids=[getattr(f, "__name__", "chain") for f in DETECTORS])
def test_detectors_reject_duplicate_index_with_validation_error(factory, extracted):
    ecg, rpeaks, fs = extracted
    dup = rpeaks.copy()
    dup.index = [0, *dup.index[1:-1], 0] if len(dup) > 2 else dup.index
    with pytest.raises(ValidationError, match="unique"):
        _run_detector(factory, ecg, dup, fs)


def test_correction_rejects_duplicate_index_and_bad_results(extracted):
    ecg, rpeaks, fs = extracted
    dup = rpeaks.copy()
    dup.index = [0, *dup.index[1:-1], 0]
    with pytest.raises(ValidationError, match="unique"):
        _run_correction(ecg, dup, fs)
    mask = pd.DataFrame({"is_outlier": False}, index=rpeaks.index)
    for bad in ([], "x", [mask.iloc[:-1]], [mask.to_numpy()], mask.reset_index(drop=True).set_axis(rpeaks.index + 1)):
        with pytest.raises(ValidationError):
            RPeakOutlierCorrection().correct_outlier(ecg=ecg, rpeaks=rpeaks, outlier_detection_results=bad)
    with pytest.raises(ValidationError):
        RPeakOutlierCorrection().correct_outlier(ecg=None, rpeaks=rpeaks, outlier_detection_results=mask)


def test_correlation_validates_ecg(extracted):
    _, rpeaks, fs = extracted
    for bad in (None, np.zeros(10), pd.DataFrame({"x": [1.0]})):
        with pytest.raises(ValidationError):
            RPeakOutlierDetectionCorrelation().detect_outlier(ecg=bad, rpeaks=rpeaks, sampling_rate_hz=fs)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: RPeakOutlierDetectionCorrelation(correlation_threshold=2),
        lambda: RPeakOutlierDetectionQuality(quality_threshold=-1),
        lambda: RPeakOutlierDetectionPhysiological(hr_thresholds=(200, 45)),
        lambda: RPeakOutlierDetectionRRIntervalStatistics(rr_statistics_threshold=-1),
        lambda: RPeakOutlierDetectionRRDiffIntervalStatistics(rr_diff_statistics_threshold=-1),
        lambda: RPeakOutlierDetectionChain(detectors=[("p", RPeakOutlierDetectionPhysiological(hr_thresholds=(1, 0)))]),
    ],
)
def test_detectors_invalid_parameter_raises_value_error_before_processing(factory, extracted):
    ecg, rpeaks, fs = extracted
    with pytest.raises(ValueError, match="must|threshold"):
        factory().detect_outlier(ecg=ecg, rpeaks=rpeaks, sampling_rate_hz=fs)
    # checked before anything else, also for otherwise invalid input
    with pytest.raises(ValueError, match="must|threshold"):
        factory().detect_outlier(ecg=ecg, rpeaks=rpeaks.iloc[:0], sampling_rate_hz=fs)


def test_correction_invalid_imputation_type_raises_value_error(extracted):
    ecg, rpeaks, fs = extracted
    with pytest.raises(ValueError, match="imputation type"):
        _run_correction(ecg, rpeaks, fs, imputation_type="foo")


@pytest.mark.parametrize("hrv_types", ["foo", "hrv_foo", ["time", "foo"], 42, None, [], [1], ["time", None]])
def test_hrv_extraction_invalid_hrv_types_raise_value_error(hrv_types, extracted):
    _, rpeaks, fs = extracted
    with pytest.raises(ValueError, match="hrv_type"):
        _run_hrv(None, rpeaks, fs, hrv_types=hrv_types)


# --- standalone steps: too few R-peaks / missing values ---------------------------------------------------------------


@pytest.mark.parametrize(("name", "run", "takes_fs"), CONSUMERS, ids=CONSUMER_IDS)
def test_consumers_raise_insufficient_rpeaks_for_empty_input(name, run, takes_fs, extracted):
    ecg, rpeaks, fs = extracted
    with pytest.raises(InsufficientRPeaksError) as err:
        run(ecg, rpeaks.iloc[:0], fs) if name != "chain" else _run_detector(_detector_chain, ecg, rpeaks.iloc[:0], fs)
    assert isinstance(err.value, EcgProcessingError)
    assert isinstance(err.value, ValueError)


def test_quality_detector_does_not_flag_nan_quality_and_warns_once_with_count(extracted):
    ecg, rpeaks, fs = extracted
    rp = rpeaks.copy()
    rp["r_peak_quality"] = 1.0
    rp.iloc[[0, 3, 5], rp.columns.get_loc("r_peak_quality")] = np.nan
    rp.iloc[2, rp.columns.get_loc("r_peak_quality")] = 0.0  # a real outlier
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mask = RPeakOutlierDetectionQuality().detect_outlier(ecg=ecg, rpeaks=rp, sampling_rate_hz=fs).points_
    assert len(caught) == 1
    assert f"3 of {len(rp)} beats" in str(caught[0].message)
    assert mask["is_outlier"].dtype == bool
    assert mask["is_outlier"].iloc[[0, 3, 5]].eq(False).all()
    assert mask["is_outlier"].iloc[2]
    assert mask["is_outlier"].sum() == 1
    # nullable dtype (pipeline output after correction) gives the same boolean mask
    mask_nullable = (
        RPeakOutlierDetectionQuality()
        .detect_outlier(ecg=ecg, rpeaks=rp.astype({"r_peak_quality": "Float64"}), sampling_rate_hz=fs)
        .points_
    )
    pd.testing.assert_frame_equal(mask, mask_nullable)


def test_quality_detector_does_not_warn_without_missing_quality(extracted):
    ecg, rpeaks, fs = extracted
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        RPeakOutlierDetectionQuality().detect_outlier(ecg=ecg, rpeaks=rpeaks, sampling_rate_hz=fs)


@pytest.mark.parametrize("hrv_types", ["time", "default"])
def test_hrv_extraction_nan_rpeaks_give_nan_row_with_exactly_the_columns_of_a_normal_result(hrv_types, extracted):
    _, rpeaks, fs = extracted
    normal = HrvExtraction(hrv_types=hrv_types).extract(rpeaks=rpeaks, sampling_rate_hz=fs).hrv_extracted_
    nan_peaks = rpeaks.astype({"r_peak_sample": float})
    nan_peaks.iloc[5, nan_peaks.columns.get_loc("r_peak_sample")] = np.nan
    result = HrvExtraction(hrv_types=hrv_types).extract(rpeaks=nan_peaks, sampling_rate_hz=fs).hrv_extracted_
    assert len(result) == 1
    assert result.isna().all(axis=None)
    assert list(result.columns) == list(normal.columns)
    assert normal.notna().any(axis=None)


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_hrv_extraction_infinite_rpeaks_raise_value_error(bad, extracted):
    _, rpeaks, fs = extracted
    inf_peaks = rpeaks.astype({"r_peak_sample": float})
    inf_peaks.iloc[5, inf_peaks.columns.get_loc("r_peak_sample")] = bad
    with pytest.raises(ValueError, match="infinite"):
        HrvExtraction().extract(rpeaks=inf_peaks, sampling_rate_hz=fs)
    with pytest.raises(ValueError, match="increasing"):
        HrvExtraction().extract(rpeaks=rpeaks.iloc[::-1], sampling_rate_hz=fs)


# --- EcgProcessingPipeline ---------------------------------------------------------------------------------------

from types import SimpleNamespace  # noqa: E402

from biopsykit.signals.ecg import EcgProcessingPipeline  # noqa: E402
from biopsykit.signals.ecg.preprocessing import BaseEcgPreprocessing  # noqa: E402

RESULT_ATTRS = EcgProcessingPipeline._RESULT_ATTRS  # noqa: SLF001


class _IdentityPreprocessing(BaseEcgPreprocessing):
    """Stub that passes the signal through (the real cleaning has its own error contract, see PR #127)."""

    def clean(self, *, ecg, sampling_rate_hz):  # noqa: ARG002
        self.ecg_clean_ = ecg.copy()
        return self


def _pipeline(mode, compute_hrv=True, identity_preprocessing=False):
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(compute_hrv=compute_hrv, handle_missing_events=mode)
    if identity_preprocessing:
        pipeline.set_params(preprocessing_algo=_IdentityPreprocessing())
    return pipeline


def _run(pipeline, ecg, fs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline.run(SimpleNamespace(ecg=ecg, sampling_rate_hz=fs))
    return caught


def _assert_empty_pipeline_results(pipeline, ecg, compute_hrv):
    assert pipeline.rpeaks_.empty
    assert list(pipeline.rpeaks_.columns) == [
        "r_peak_time",
        "r_peak_sample",
        "rr_interval_ms",
        "heart_rate_bpm",
        "r_peak_quality",
        "r_peak_outlier",
    ]
    assert pipeline.rpeaks_.index.name == "heartbeat_id"
    assert str(pipeline.rpeaks_["r_peak_sample"].dtype) == "Int64"
    assert pipeline.rpeaks_raw_.empty
    assert pipeline.outlier_mask_["is_outlier"].dtype == bool
    assert not pipeline.outlier_mask_["is_outlier"].any()
    assert len(pipeline.ecg_processed_) == len(ecg)
    assert pipeline.ecg_processed_["r_peak_indicator"].eq(0).all()
    assert pipeline.ecg_processed_["heart_rate_bpm"].isna().all()
    if compute_hrv:
        assert pipeline.rpeaks_hrv_.empty
        assert len(pipeline.hrv_extracted_) == 1
        assert pipeline.hrv_extracted_.isna().all(axis=None)
    else:
        assert pipeline.rpeaks_hrv_ is None
        assert pipeline.hrv_extracted_ is None


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", ["ndarray", "series", "list", "none"])
def test_pipeline_non_dataframe_ecg_raises_validation_error(mode, kind, example_ecg):
    ecg, fs = example_ecg
    bad = {"ndarray": ecg["ecg"].to_numpy(), "series": ecg["ecg"], "list": [1.0, 2.0], "none": None}[kind]
    pipeline = _pipeline(mode)
    with pytest.raises(ValidationError) as err:
        pipeline.run(SimpleNamespace(ecg=bad, sampling_rate_hz=fs))
    assert isinstance(err.value, ValueError)
    assert not any(hasattr(pipeline, name) for name in RESULT_ATTRS)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fs", [np.nan, 0, -1, True, "256"])
def test_pipeline_invalid_sampling_rate_raises_in_every_mode(mode, fs, example_ecg):
    ecg, _ = example_ecg
    with pytest.raises(EcgProcessingError):
        _pipeline(mode).run(SimpleNamespace(ecg=_crop(ecg, 20, 256), sampling_rate_hz=fs))


def test_pipeline_invalid_handle_missing_events_raises_value_error(example_ecg):
    ecg, fs = example_ecg
    with pytest.raises(ValueError, match="handle_missing_events"):
        _pipeline("foo").run(SimpleNamespace(ecg=ecg, sampling_rate_hz=fs))


@pytest.mark.parametrize("compute_hrv", [True, False])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("case", ["empty", "too_short", "flat", "all_nan_stub", "too_few_peaks"], ids=lambda c: c)
def test_pipeline_unavailable_rpeaks_follow_handle_missing_events(case, mode, compute_hrv, example_ecg):
    ecg, fs = example_ecg
    ecg = {
        "empty": _crop(ecg, 0, fs),
        "too_short": _crop(ecg, 0.5, fs),
        "flat": _crop(ecg, 20, fs).assign(ecg=0.0),
        "all_nan_stub": _crop(ecg, 20, fs).assign(ecg=np.nan),
        "too_few_peaks": _crop(ecg, 2, fs),
    }[case]
    expected_error = InsufficientSignalDurationError if case in ("empty", "too_short") else InsufficientRPeaksError
    pipeline = _pipeline(mode, compute_hrv, identity_preprocessing=case == "all_nan_stub")
    if mode == "raise":
        with pytest.raises(expected_error) as err:
            _run(pipeline, ecg, fs)
        assert isinstance(err.value, ValueError)
        assert not any(hasattr(pipeline, name) for name in RESULT_ATTRS)
        return
    caught = _run(pipeline, ecg, fs)
    assert (len(caught) > 0) == (mode == "warn")
    _assert_empty_pipeline_results(pipeline, ecg, compute_hrv)


class _FlagEverything(RPeakOutlierDetectionBerntson1990):
    def detect_outlier(self, *, ecg, rpeaks, sampling_rate_hz):  # noqa: ARG002
        self.points_ = pd.DataFrame({"is_outlier": True}, index=rpeaks.index)
        return self


@pytest.mark.parametrize("mode", MODES)
def test_pipeline_too_few_valid_peaks_after_outlier_removal(mode, example_ecg):
    ecg, fs = example_ecg
    ecg = _crop(ecg, 20, fs)
    pipeline = _pipeline(mode)
    pipeline.set_params(outlier_detection_algo=_FlagEverything())
    if mode == "raise":
        with pytest.raises(InsufficientRPeaksError, match="after outlier removal"):
            _run(pipeline, ecg, fs)
        return
    caught = _run(pipeline, ecg, fs)
    assert (len(caught) > 0) == (mode == "warn")
    assert pipeline.rpeaks_.empty
    assert len(pipeline.rpeaks_raw_) > 3  # the extracted peaks stay available
    assert pipeline.hrv_extracted_.isna().all(axis=None)


@pytest.mark.parametrize("mode", MODES)
def test_pipeline_valid_ecg_shorter_than_correlation_minimum_raises_duration_error(mode, example_ecg):
    # 3.5 s: the extractor finds 4 peaks, but the correlation detector (heartbeat segmentation) needs 4 s
    ecg, fs = example_ecg
    with pytest.raises(InsufficientSignalDurationError) as err:
        _run(_pipeline(mode), _crop(ecg, 3.5, fs), fs)
    assert isinstance(err.value, ValueError)


@pytest.mark.parametrize("mode", MODES)
def test_pipeline_normal_recording_is_unaffected_by_mode(mode, example_ecg):
    ecg, fs = example_ecg
    caught = _run(pipeline := _pipeline(mode), ecg, fs)
    assert not [w for w in caught if "R-peak" in str(w.message) or "R peak" in str(w.message)]
    assert len(pipeline.rpeaks_) > 100
    assert pipeline.hrv_extracted_[["HRV_MeanNN", "HRV_SDNN"]].notna().all(axis=None)


# --- Protocol.compute_hrv_results ---------------------------------------------------------------------------------

from biopsykit.example_data import (  # noqa: E402
    get_ecg_processing_results_path_example,
    get_hr_subject_data_dict_example,
)
from biopsykit.protocols import BaseProtocol  # noqa: E402
from biopsykit.signals.ecg._hrv import compute_hrv_from_rpeaks, resolve_hrv_algos  # noqa: E402

PROTOCOL_FS = 256.0


@pytest.fixture(scope="module")
def protocol_rpeaks():
    """R-peaks of the example protocol data (subjects Vp01/Vp02, phases Baseline/Stress/Recovery...)."""
    path = get_ecg_processing_results_path_example()
    out = {}
    for subject in ["Vp01", "Vp02"]:
        phases = pd.read_excel(path / f"rpeaks_result_{subject}.xlsx", sheet_name=None, index_col=0)
        out[subject] = {
            phase: pd.DataFrame(
                {
                    "r_peak_time": df.index.to_numpy(),
                    "r_peak_sample": df["R_Peak_Idx"].round().astype(int).to_numpy(),
                    "rr_interval_ms": df["RR_Interval"].to_numpy() * 1000,
                }
            ).rename_axis("heartbeat_id")
            for phase, df in phases.items()
        }
    return out


def _protocol(data):
    protocol = BaseProtocol(name="test")
    protocol.add_hr_data(get_hr_subject_data_dict_example(), rpeak_data=data)
    return protocol


def _compute(data, **kwargs):
    protocol = _protocol(data)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        protocol.compute_hrv_results("x", sampling_rate_hz=PROTOCOL_FS, **kwargs)
    return protocol.hrv_results["x"], [w for w in caught if "HRV is NaN" in str(w.message)]


@pytest.mark.parametrize("n_peaks", [1, 2, 3])
@pytest.mark.parametrize("correction", ["default", None])
@pytest.mark.parametrize("hrv_types", ["default", "all", "time"])
def test_compute_hrv_results_too_few_rpeaks_give_nan_row_and_warning(n_peaks, correction, hrv_types, protocol_rpeaks):
    kwargs = {"hrv_r_peak_correction_algo": correction, "hrv_extraction_algo": HrvExtraction(hrv_types=hrv_types)}
    reference, ref_warnings = _compute(protocol_rpeaks, **kwargs)
    assert not ref_warnings
    data = {s: dict(phases) for s, phases in protocol_rpeaks.items()}
    phase = next(iter(data["Vp01"]))
    data["Vp01"][phase] = data["Vp01"][phase].iloc[:n_peaks]
    result, caught = _compute(data, **kwargs)
    minimum = HrvExtraction(hrv_types=hrv_types)._required_rpeaks()  # noqa: SLF001
    if correction is not None:
        minimum = max(minimum, RPeakOutlierCorrectionHrvLipponen2019._MIN_RPEAKS)  # noqa: SLF001
    if n_peaks >= minimum:
        assert not caught
        assert result.loc[("Vp01", phase)].notna().any()
    else:
        assert len(caught) == 1
        assert f"subject 'Vp01', phase '{phase}'" in str(caught[0].message)
        assert "R-peaks" in str(caught[0].message)
        assert result.loc[("Vp01", phase)].isna().all()
        # all other phases are unchanged (the NaN row can add length-dependent columns that other phases do not have)
        others = result.drop(index=("Vp01", phase))
        assert set(reference.columns) <= set(others.columns)
        pd.testing.assert_frame_equal(others[reference.columns], reference.drop(index=("Vp01", phase)))
        assert others.drop(columns=reference.columns).isna().all(axis=None)
        pd.testing.assert_index_equal(result.index, reference.index)


def test_compute_hrv_results_warns_once_per_affected_phase_and_names_all_of_them(protocol_rpeaks):
    data = {s: {p: df.iloc[:1] for p, df in phases.items()} for s, phases in protocol_rpeaks.items()}
    result, caught = _compute(data)
    n_phases = sum(len(phases) for phases in data.values())
    assert len(caught) == n_phases
    assert result.isna().all(axis=None)
    assert len(result) == n_phases
    names = " ".join(str(w.message) for w in caught)
    for subject, phases in data.items():
        for phase in phases:
            assert f"subject '{subject}', phase '{phase}'" in names


def test_compute_hrv_results_subphase_with_too_few_rpeaks_names_subphase(protocol_rpeaks):
    # one second subphase gets (almost) no R-peaks: the whole subphase B of Vp01 Baseline lies outside of the data
    base = protocol_rpeaks["Vp01"]["Baseline"]
    start = base["r_peak_time"].iloc[0]
    short = base[base["r_peak_time"] < start + pd.Timedelta(seconds=61)]
    data = {"Vp01": {"Baseline": short}, "Vp02": {"Baseline": protocol_rpeaks["Vp02"]["Baseline"]}}
    kwargs = {"split_into_subphases": True, "params": {"split_into_subphases": {"A": 60, "B": 60}}}
    reference, _ = _compute({"Vp01": {"Baseline": base}, "Vp02": data["Vp02"]}, **kwargs)
    result, caught = _compute(data, **kwargs)
    vp01 = [w for w in caught if "subject 'Vp01'" in str(w.message)]
    assert len(vp01) == 1
    assert "subject 'Vp01', phase 'Baseline', subphase 'B'" in str(vp01[0].message)
    assert "R-peaks" in str(vp01[0].message)
    # a subphase without any R-peak (Vp02 Baseline is shorter than 120 s) is NaN with a named warning as well
    empty = [w for w in caught if "no R-peaks" in str(w.message)]
    assert empty
    assert all("subject 'Vp02', phase 'Baseline'" in str(w.message) for w in empty)
    assert result.loc[("Vp01", "Baseline", "B")].isna().all()
    assert result.loc[("Vp01", "Baseline", "A")].notna().any()
    # the other subject is unchanged
    pd.testing.assert_frame_equal(result.loc[["Vp02"]], reference.loc[["Vp02"]])
    assert reference.loc[("Vp01", "Baseline", "B")].notna().any()


def test_compute_hrv_from_rpeaks_too_few_rpeaks_is_nan_with_label(protocol_rpeaks):
    correction, extraction = resolve_hrv_algos("default", None)
    rpeaks = protocol_rpeaks["Vp01"]["Baseline"].iloc[:2]
    with pytest.warns(UserWarning, match="for my label"):
        result = compute_hrv_from_rpeaks(rpeaks, PROTOCOL_FS, correction, extraction, label="my label")
    assert len(result) == 1
    assert result.isna().all(axis=None)


@pytest.mark.parametrize("fs", [np.nan, 0, True, None])
def test_compute_hrv_results_invalid_sampling_rate_still_raises(fs, protocol_rpeaks):
    with pytest.raises(EcgProcessingError):
        _protocol(protocol_rpeaks).compute_hrv_results("x", sampling_rate_hz=fs)


def test_compute_hrv_results_invalid_rpeaks_still_abort(protocol_rpeaks):
    data = {s: dict(phases) for s, phases in protocol_rpeaks.items()}
    data["Vp01"]["Baseline"] = data["Vp01"]["Baseline"].drop(columns=["r_peak_sample"])
    with pytest.raises(ValidationError):
        _protocol(data).compute_hrv_results("x", sampling_rate_hz=PROTOCOL_FS)
    data["Vp01"]["Baseline"] = protocol_rpeaks["Vp01"]["Baseline"].iloc[::-1]
    with pytest.raises(ValueError, match="increasing"):
        _protocol(data).compute_hrv_results("x", sampling_rate_hz=PROTOCOL_FS)


def test_compute_hrv_results_invalid_hrv_types_raise_value_error(protocol_rpeaks):
    with pytest.raises(ValueError, match="hrv_type"):
        _protocol(protocol_rpeaks).compute_hrv_results(
            "x", sampling_rate_hz=PROTOCOL_FS, hrv_extraction_algo=HrvExtraction(hrv_types="foo")
        )
