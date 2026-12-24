"""Error contract, part 2: parameters, data schema, backend wrapping, detector durations, and pipeline results."""

import warnings
from types import SimpleNamespace

import neurokit2 as nk
import numpy as np
import pandas as pd
import pytest

from biopsykit.example_data import get_ecg_example, get_ecg_example_02
from biopsykit.signals.ecg import EcgProcessingPipeline
from biopsykit.signals.ecg._hrv import resolve_hrv_algos
from biopsykit.signals.ecg.event_extraction import RPeakExtractionNeurokit
from biopsykit.signals.ecg.hrv_extraction import HrvExtraction
from biopsykit.signals.ecg.outlier_correction import (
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
from biopsykit.signals.ecg.preprocessing import EcgPreprocessingNeurokit
from biopsykit.utils.exceptions import (
    EcgProcessingError,
    InsufficientRPeaksError,
    InsufficientSignalDurationError,
    ValidationError,
)

MODES = ["raise", "warn", "ignore"]
FS = 256.0


@pytest.fixture(scope="module")
def example_ecg():
    ecg, fs = get_ecg_example()
    return ecg[["ecg"]], fs


@pytest.fixture(scope="module")
def example_clean(example_ecg):
    ecg, fs = example_ecg
    return EcgPreprocessingNeurokit(method="neurokit").clean(ecg=ecg, sampling_rate_hz=fs).ecg_clean_, fs


@pytest.fixture(scope="module")
def extracted(example_clean):
    ecg, fs = example_clean
    algo = RPeakExtractionNeurokit(handle_missing_events="raise").extract(
        ecg=ecg.iloc[: int(60 * fs)], sampling_rate_hz=fs
    )
    return algo.ecg_processed_, algo.points_, fs


def _extract(mode, ecg, fs, **kwargs):
    algo = RPeakExtractionNeurokit(handle_missing_events=mode, **kwargs)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        algo.extract(ecg=ecg, sampling_rate_hz=fs)
    return algo, caught


def _run(pipeline, ecg, fs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline.run(SimpleNamespace(ecg=ecg, sampling_rate_hz=fs))
    return caught


# --- pinned reference values of the unchanged normal-length recordings ------------------------------------------------

HRV_COLUMNS = (
    "HRV_MeanHR HRV_MeanNN HRV_SDNN HRV_SDANN1 HRV_SDNNI1 HRV_SDANN2 HRV_SDNNI2 HRV_SDANN5 HRV_SDNNI5 HRV_RMSSD "
    "HRV_SDSD HRV_CVNN HRV_CVSD HRV_MedianNN HRV_MadNN HRV_MCVNN HRV_IQRNN HRV_SDRMSSD HRV_Prc20NN HRV_Prc80NN "
    "HRV_pNN50 HRV_pNN20 HRV_MinNN HRV_MaxNN HRV_HTI HRV_TINN HRV_ULF HRV_VLF HRV_LF HRV_HF HRV_VHF HRV_TP HRV_LFHF "
    "HRV_LFn HRV_HFn HRV_LnHF"
).split()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("getter", "n_raw", "n_corrected", "n_outliers", "n_samples", "mean_hr", "mean_nn", "sdnn"),
    [
        (get_ecg_example, 876, 874, 54, 157790, 85.39310959689232, 702.6328035509737, 59.688522415568976),
        (get_ecg_example_02, 758, 756, 56, 120626, 96.95672530265534, 618.8327814569536, 65.12213342700748),
    ],
    ids=["example_01", "example_02"],
)
def test_example_recordings_keep_their_reference_results(
    mode, getter, n_raw, n_corrected, n_outliers, n_samples, mean_hr, mean_nn, sdnn
):
    """Values of the default pipeline (``get_default_biopsykit_pipeline``) on the two example ECGs (origin/main)."""
    ecg, fs = getter()
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(handle_missing_events=mode)
    caught = _run(pipeline, ecg[["ecg"]], fs)
    assert not [w for w in caught if "R-peak" in str(w.message) or "R peak" in str(w.message)]
    assert len(pipeline.rpeaks_raw_) == n_raw
    assert len(pipeline.rpeaks_) == n_corrected
    assert len(pipeline.rpeaks_hrv_) == n_corrected
    assert int(pipeline.outlier_mask_["is_outlier"].sum()) == n_outliers
    assert len(pipeline.ecg_processed_) == n_samples
    assert list(pipeline.hrv_extracted_.columns) == HRV_COLUMNS
    hrv = pipeline.hrv_extracted_.iloc[0]
    np.testing.assert_allclose(hrv[["HRV_MeanHR", "HRV_MeanNN", "HRV_SDNN"]].to_numpy(float), [mean_hr, mean_nn, sdnn])


# --- B1: pipeline keeps valid data when only the HRV steps lack R-peaks ----------------------------------------------


@pytest.mark.parametrize("mode", ["warn", "ignore"])
def test_pipeline_keeps_detected_and_corrected_peaks_when_too_few_remain_for_hrv(mode, example_ecg):
    # first 1024 samples (4 s) of get_ecg_example(): 5 detected peaks, 3 after the correction (2 outliers), HRV needs 4
    ecg, fs = example_ecg
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(handle_missing_events=mode)
    caught = _run(pipeline, ecg.iloc[:1024], fs)
    assert len(pipeline.rpeaks_raw_) == 5
    assert int(pipeline.outlier_mask_["is_outlier"].sum()) == 2
    assert len(pipeline.rpeaks_) == 3
    assert len(pipeline.rpeaks_hrv_) == 3
    assert pipeline.ecg_processed_["r_peak_indicator"].sum() == 5
    assert len(pipeline.hrv_extracted_) == 1
    assert pipeline.hrv_extracted_.isna().all(axis=None)
    assert list(pipeline.hrv_extracted_.columns) == HRV_COLUMNS
    hrv_warnings = [str(w.message) for w in caught if "hrv_extracted_ is NaN" in str(w.message)]
    assert len(hrv_warnings) == (1 if mode == "warn" else 0)
    if hrv_warnings:
        assert "kept" in hrv_warnings[0]
        assert "empty" not in hrv_warnings[0]


def test_pipeline_raises_when_too_few_peaks_remain_for_hrv(example_ecg):
    ecg, fs = example_ecg
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(handle_missing_events="raise")
    with pytest.raises(InsufficientRPeaksError):
        _run(pipeline, ecg.iloc[:1024], fs)


# --- B2: invalid parameters are errors in every mode, also if no R-peaks are available ---------------------------------


def _pipeline(mode, **kwargs):
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(handle_missing_events=mode)
    return pipeline.set_params(**kwargs)


INVALID_PIPELINE_PARAMS = [
    {"outlier_detection_algo__detectors__quality__quality_threshold": 2},
    {"outlier_detection_algo__detectors__quality__quality_threshold": None},
    {"outlier_detection_algo__detectors__physiological__hr_thresholds": None},
    {"outlier_detection_algo__detectors__correlation__correlation_threshold": "a"},
    {"outlier_detection_algo__detectors__rr_statistics__rr_statistics_threshold": "a"},
    {"outlier_detection_algo__detectors__rr_diff_statistics__rr_diff_statistics_threshold": np.nan},
    {"outlier_correction_algo__imputation_type": "bad"},
    {"outlier_correction_algo__imputation_params": 42},
    {"outlier_correction_algo__imputation_params": {"window_size": 0}},
    {"hrv_extraction_algo__hrv_types": "foo"},
    {"r_peak_algo__method": "foo"},
    {"outlier_detection_algo": [RPeakOutlierDetectionBerntson1990()]},
]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("params", INVALID_PIPELINE_PARAMS, ids=lambda p: next(iter(p)).split("__")[-1])
@pytest.mark.parametrize("data", ["flat", "valid"])
def test_pipeline_invalid_parameters_raise_value_error_in_every_mode(mode, params, data, example_ecg):
    ecg, fs = example_ecg
    ecg = ecg.iloc[: int(20 * fs)]
    if data == "flat":
        ecg = ecg.assign(ecg=0.0)  # no R-peaks: used to hide invalid parameters under warn/ignore
    with pytest.raises(ValueError, match="threshold|imputation|hr_thresholds|hrv_type|method|window_size|detector"):
        _run(_pipeline(mode, **params), ecg, fs)


# --- B3: no raw TypeError/AttributeError for invalid parameters or inputs -----------------------------------------------


def _detect(detector, extracted, **overrides):
    ecg, rpeaks, fs = extracted
    kwargs = {"ecg": ecg, "rpeaks": rpeaks, "sampling_rate_hz": fs, **overrides}
    return detector.detect_outlier(**kwargs)


@pytest.mark.parametrize(
    "detector",
    [
        lambda: RPeakOutlierDetectionQuality(quality_threshold=None),
        lambda: RPeakOutlierDetectionQuality(quality_threshold=True),
        lambda: RPeakOutlierDetectionQuality(quality_threshold=np.nan),
        lambda: RPeakOutlierDetectionCorrelation(correlation_threshold="a"),
        lambda: RPeakOutlierDetectionPhysiological(hr_thresholds=None),
        lambda: RPeakOutlierDetectionPhysiological(hr_thresholds=(45,)),
        lambda: RPeakOutlierDetectionPhysiological(hr_thresholds=("a", "b")),
        lambda: RPeakOutlierDetectionPhysiological(hr_thresholds=(np.nan, 200)),
        lambda: RPeakOutlierDetectionRRIntervalStatistics(rr_statistics_threshold="a"),
        lambda: RPeakOutlierDetectionRRIntervalStatistics(rr_statistics_threshold=np.inf),
        lambda: RPeakOutlierDetectionRRDiffIntervalStatistics(rr_diff_statistics_threshold=np.nan),
        lambda: RPeakOutlierDetectionRRDiffIntervalStatistics(rr_diff_statistics_threshold=None),
        lambda: RPeakOutlierDetectionChain(detectors=[("x", 1)]),
        lambda: RPeakOutlierDetectionChain(detectors=[("x", RPeakOutlierDetectionBerntson1990(), 3)]),
        lambda: RPeakOutlierDetectionChain(detectors=5),
        lambda: RPeakOutlierDetectionChain(detectors=[1]),
    ],
)
def test_detectors_raise_value_error_for_every_invalid_parameter(detector, extracted):
    with pytest.raises(ValueError, match="must|threshold|detector"):
        _detect(detector(), extracted)


def test_chain_validates_ecg_type(extracted):
    chain = RPeakOutlierDetectionChain(detectors=[("b", RPeakOutlierDetectionBerntson1990())])
    for bad in (None, np.zeros(3)):
        with pytest.raises(ValidationError):
            _detect(chain, extracted, ecg=bad)


def test_chain_validates_columns_of_children_before_counting_peaks(extracted):
    chain = RPeakOutlierDetectionChain(detectors=[("q", RPeakOutlierDetectionQuality())])
    with pytest.raises(ValidationError, match="r_peak_quality"):
        _detect(chain, extracted, rpeaks=pd.DataFrame())


@pytest.mark.parametrize(
    "params",
    [42, "x", [1], {"window_size": 0}, {"window_size": -3}, {"window_size": 2.5}, {"window_size": True}],
)
def test_correction_invalid_imputation_params_raise_value_error(params, extracted):
    ecg, rpeaks, _ = extracted
    mask = pd.DataFrame({"is_outlier": False}, index=rpeaks.index)
    for imputation_type in ("linear_interpolation", "moving_average"):
        with pytest.raises(ValueError, match="imputation_params"):
            RPeakOutlierCorrection(imputation_type=imputation_type, imputation_params=params).correct_outlier(
                ecg=ecg, rpeaks=rpeaks, outlier_detection_results=mask
            )


def test_correction_invalid_imputation_type_values(extracted):
    ecg, rpeaks, _ = extracted
    mask = pd.DataFrame({"is_outlier": False}, index=rpeaks.index)
    for bad in ("bad", None, 3):
        with pytest.raises(ValueError, match="imputation type"):
            RPeakOutlierCorrection(imputation_type=bad).correct_outlier(
                ecg=ecg, rpeaks=rpeaks, outlier_detection_results=mask
            )


@pytest.mark.parametrize("bad", ["foo", 3, [1]])
def test_resolve_hrv_algos_invalid_values_raise_value_error(bad):
    with pytest.raises(ValueError, match="hrv_r_peak_correction_algo"):
        resolve_hrv_algos(bad, None)
    with pytest.raises(ValueError, match="hrv_extraction_algo"):
        resolve_hrv_algos("default", bad)


def test_multiindex_columns_raise_validation_error(extracted):
    ecg, rpeaks, fs = extracted
    multi = rpeaks.copy()
    multi.columns = pd.MultiIndex.from_tuples([("a", c) for c in multi.columns])
    for run in (
        lambda: RPeakOutlierDetectionBerntson1990().detect_outlier(ecg=ecg, rpeaks=multi, sampling_rate_hz=fs),
        lambda: RPeakOutlierCorrectionHrvLipponen2019().correct_outlier(rpeaks=multi, sampling_rate_hz=fs),
        lambda: HrvExtraction("time").extract(rpeaks=multi, sampling_rate_hz=fs),
    ):
        with pytest.raises(ValidationError):
            run()


# --- B4: data schema ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("n", [2, 300])
@pytest.mark.parametrize("values", ["strings", "dicts", "bool"])
def test_extractor_non_numeric_ecg_raises_validation_error(mode, n, values, example_clean):
    ecg, fs = example_clean
    column = {"strings": ["a"] * n, "dicts": [{"x": 1}] * n, "bool": [True] * n}[values]
    with pytest.raises(ValidationError):
        _extract(mode, pd.DataFrame({"ecg": column}), fs)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("bad", [np.inf, -np.inf])
@pytest.mark.parametrize("n", [2, 1000])
def test_extractor_infinite_ecg_raises_value_error(mode, bad, n, example_clean):
    ecg, fs = example_clean
    data = ecg.iloc[:n].copy()
    data.iloc[0, 0] = bad
    with pytest.raises(ValueError, match="infinite") as err:
        _extract(mode, data, fs)
    assert not isinstance(err.value, (EcgProcessingError, InsufficientSignalDurationError))


@pytest.mark.parametrize("kind", ["strings", "bool_flags", "nan_flags", "na_all", "no_columns"])
def test_correction_rejects_invalid_outlier_masks(kind, extracted):
    ecg, rpeaks, _ = extracted
    n = len(rpeaks)
    mask = {
        "strings": pd.DataFrame({"is_outlier": ["False"] * n}, index=rpeaks.index),
        "bool_flags": pd.DataFrame({"is_outlier": [0, 1] * (n // 2) + [0] * (n % 2)}, index=rpeaks.index),
        "nan_flags": pd.DataFrame({"is_outlier": [np.nan] * n}, index=rpeaks.index),
        "na_all": pd.DataFrame({"is_outlier": pd.array([pd.NA] * n, dtype="boolean")}, index=rpeaks.index),
        "no_columns": pd.DataFrame(index=rpeaks.index),
    }[kind]
    with pytest.raises(ValidationError):
        RPeakOutlierCorrection().correct_outlier(ecg=ecg, rpeaks=rpeaks, outlier_detection_results=mask)


def test_correction_accepts_nullable_boolean_mask_without_missing_values(extracted):
    ecg, rpeaks, _ = extracted
    plain = pd.DataFrame({"is_outlier": False}, index=rpeaks.index)
    nullable = plain.astype("boolean")
    expected = RPeakOutlierCorrection().correct_outlier(ecg=ecg, rpeaks=rpeaks, outlier_detection_results=plain).points_
    result = (
        RPeakOutlierCorrection().correct_outlier(ecg=ecg, rpeaks=rpeaks, outlier_detection_results=nullable).points_
    )
    pd.testing.assert_frame_equal(result, expected)


def test_correction_outlier_time_missing_from_ecg_index_raises_validation_error(extracted):
    ecg, rpeaks, _ = extracted
    mask = pd.DataFrame({"is_outlier": False}, index=rpeaks.index)
    mask.iloc[3] = True
    shifted = ecg.copy()
    shifted.index = shifted.index + pd.Timedelta(milliseconds=1)
    with pytest.raises(ValidationError, match="r_peak_time"):
        RPeakOutlierCorrection().correct_outlier(ecg=shifted, rpeaks=rpeaks, outlier_detection_results=mask)


# --- B5: detector specific minimum durations --------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("method", "seconds"),
    [("manikandan2012", 2.5), ("Manikandan", 1.5), ("khamis2016", 3.0), ("unsw", 1.0)],
)
def test_detector_specific_minimum_duration_follows_the_duration_policy(mode, method, seconds, example_clean):
    ecg, fs = example_clean
    short = ecg.iloc[: int(seconds * fs)]
    if mode == "raise":
        with pytest.raises(InsufficientSignalDurationError, match=method):
            _extract(mode, short, fs, method=method)
        return
    algo, caught = _extract(mode, short, fs, method=method)
    assert (len(caught) > 0) == (mode == "warn")
    assert algo.points_.empty


@pytest.mark.parametrize("method", ["manikandan2012", "khamis2016"])
def test_detector_specific_minimum_duration_is_inclusive_and_matches_measurements(method, example_clean):
    ecg, fs = example_clean
    minimum = RPeakExtractionNeurokit(method=method)._min_duration_s()  # noqa: SLF001
    assert minimum == RPeakExtractionNeurokit.METHOD_MIN_DURATION_S[method] > RPeakExtractionNeurokit.MIN_DURATION_S
    # exactly at the limit the duration check passes; a short excerpt may still hold too few peaks, never a backend error
    try:
        _extract("raise", ecg.iloc[: int(minimum * fs)], fs, method=method)
    except InsufficientRPeaksError:
        pass


def test_default_method_minimum_is_the_global_minimum():
    assert RPeakExtractionNeurokit()._min_duration_s() == RPeakExtractionNeurokit.MIN_DURATION_S  # noqa: SLF001


@pytest.mark.parametrize("mode", MODES)
def test_backend_failure_that_is_not_a_duration_problem_raises_processing_error(mode, example_clean):
    # gamboa2008 fails inside NeuroKit (IndexError: no beat found) for the example ECG of any duration
    ecg, fs = example_clean
    with pytest.raises(EcgProcessingError) as err:
        _extract(mode, ecg.iloc[: int(20 * fs)], fs, method="gamboa2008")
    assert isinstance(err.value.__cause__, IndexError)
    assert not isinstance(err.value, InsufficientRPeaksError)


# --- B6: backend wrapping ----------------------------------------------------------------------------------------------


def _boom(*args, **kwargs):
    raise RuntimeError("injected")


@pytest.mark.parametrize(
    ("attribute", "run"),
    [
        (
            "ecg_segment",
            lambda e, r, fs: RPeakOutlierDetectionCorrelation().detect_outlier(ecg=e, rpeaks=r, sampling_rate_hz=fs),
        ),
        (
            "signal_fixpeaks",
            lambda e, r, fs: RPeakOutlierCorrectionHrvLipponen2019().correct_outlier(rpeaks=r, sampling_rate_hz=fs),
        ),
        (
            "signal_interpolate",
            lambda e, r, fs: RPeakOutlierCorrection().correct_outlier(
                ecg=e, rpeaks=r, outlier_detection_results=pd.DataFrame({"is_outlier": False}, index=r.index)
            ),
        ),
        ("hrv_time", lambda e, r, fs: HrvExtraction("time").extract(rpeaks=r, sampling_rate_hz=fs)),
        ("hrv_frequency", lambda e, r, fs: HrvExtraction("frequency").extract(rpeaks=r, sampling_rate_hz=fs)),
        ("hrv_nonlinear", lambda e, r, fs: HrvExtraction("nonlinear").extract(rpeaks=r, sampling_rate_hz=fs)),
    ],
)
def test_injected_backend_failures_raise_processing_error_from_the_cause(attribute, run, extracted, monkeypatch):
    ecg, rpeaks, fs = extracted
    if attribute.startswith("hrv_"):
        monkeypatch.setitem(HrvExtraction.HRV_METHODS, attribute, _boom)
    else:
        monkeypatch.setattr(nk, attribute, _boom)
    with pytest.raises(EcgProcessingError, match="injected") as err:
        run(ecg, rpeaks, fs)
    assert isinstance(err.value.__cause__, RuntimeError)
    assert isinstance(err.value, ValueError)


@pytest.mark.parametrize("mode", MODES)
def test_extractor_heart_rate_interpolation_failure_raises_processing_error(mode, example_clean, monkeypatch):
    ecg, fs = example_clean
    monkeypatch.setattr(nk, "signal_interpolate", _boom)
    with pytest.raises(EcgProcessingError, match="injected") as err:
        _extract(mode, ecg.iloc[: int(20 * fs)], fs)
    assert isinstance(err.value.__cause__, RuntimeError)


def test_nonlinear_hrv_without_any_variability_is_a_backend_failure_not_too_few_rpeaks():
    # Valid R-peaks, but all RR intervals are identical: NeuroKit divides by the zero standard deviation. The error does
    # not depend on the number of R-peaks (4 and 12 peaks fail alike), so it is no InsufficientRPeaksError.
    for n_peaks in (4, 12):
        peaks = pd.DataFrame({"r_peak_sample": 100 + 200 * np.arange(n_peaks)})
        with pytest.raises(EcgProcessingError, match="division by zero") as err:
            HrvExtraction("nonlinear").extract(rpeaks=peaks, sampling_rate_hz=FS)
        assert isinstance(err.value.__cause__, ZeroDivisionError)
        assert not isinstance(err.value, InsufficientRPeaksError)
        # the other HRV types work for the same peaks
        assert not HrvExtraction("time").extract(rpeaks=peaks, sampling_rate_hz=FS).hrv_extracted_.empty


# --- B7: distinct R-peak positions -------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_extractor_counts_distinct_positions_for_flat_signal_with_rodrigues(mode, example_clean):
    ecg, fs = example_clean
    flat = ecg.iloc[: int(10 * fs)].assign(ecg=0.0)
    # rodrigues2021 returns many duplicate positions (sample 0) for a flat signal
    _, peaks = nk.ecg_peaks(flat["ecg"], sampling_rate=int(fs), method="rodrigues")
    assert len(peaks["ECG_R_Peaks"]) > 3
    assert len(np.unique(peaks["ECG_R_Peaks"])) <= 3
    if mode == "raise":
        with pytest.raises(InsufficientRPeaksError):
            _extract(mode, flat, fs, method="rodrigues")
        return
    algo, caught = _extract(mode, flat, fs, method="rodrigues")
    assert (len(caught) > 0) == (mode == "warn")
    assert algo.points_.empty


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", ["duplicates", "decreasing", "out_of_range", "float", "negative"])
def test_extractor_malformed_backend_positions_raise_processing_error(mode, kind, example_clean, monkeypatch):
    ecg, fs = example_clean
    data = ecg.iloc[: int(10 * fs)]
    n = len(data)
    positions = {
        "duplicates": np.array([100, 300, 300, 500, 700]),
        "decreasing": np.array([100, 500, 300, 700, 900]),
        "out_of_range": np.array([100, 300, 500, 700, n]),
        "float": np.array([100.5, 300.0, 500.0, 700.0, 900.0]),
        "negative": np.array([-1, 300, 500, 700, 900]),
    }[kind]
    indicator = pd.DataFrame({"ECG_R_Peaks": np.zeros(n, dtype=int)})
    monkeypatch.setattr(nk, "ecg_peaks", lambda *a, **k: (indicator, {"ECG_R_Peaks": positions}))
    with pytest.raises(EcgProcessingError) as err:
        _extract(mode, data, fs)
    assert not isinstance(err.value, InsufficientRPeaksError)


# --- nits ----------------------------------------------------------------------------------------------------------------


def test_correlation_minimum_duration_uses_the_exact_sampling_rate(extracted):
    ecg, rpeaks, _ = extracted
    fs = 256.5
    detector = RPeakOutlierDetectionCorrelation()
    # ceil(4 * 256.5) = 1026 samples are needed; 1024 (= int(fs) * 4) used to pass
    with pytest.raises(InsufficientSignalDurationError):
        detector.detect_outlier(ecg=ecg.iloc[:1025], rpeaks=rpeaks.iloc[:4], sampling_rate_hz=fs)
    with pytest.raises(InsufficientSignalDurationError):
        detector.detect_outlier(ecg=ecg.iloc[:1024], rpeaks=rpeaks.iloc[:4], sampling_rate_hz=fs)
    detector.detect_outlier(ecg=ecg.iloc[:1026], rpeaks=rpeaks.iloc[:4], sampling_rate_hz=fs)
