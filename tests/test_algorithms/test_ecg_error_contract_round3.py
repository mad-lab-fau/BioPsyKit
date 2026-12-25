"""Error contract, part 3: shared validators for pipeline steps, parameters, ECG input, and backend consistency.

Every invalid parameter is a ``ValueError``; ECG data of a wrong type or schema is a ``ValidationError`` (a
``ValueError``), infinite ECG values are a plain ``ValueError``. The tests pin the exact classes.
"""

import warnings
from types import SimpleNamespace

import neurokit2 as nk
import numpy as np
import pandas as pd
import pytest

from biopsykit.example_data import get_ecg_example
from biopsykit.protocols import BaseProtocol
from biopsykit.signals.ecg import EcgProcessingPipeline
from biopsykit.signals.ecg._hrv import compute_hrv_from_rpeaks, resolve_hrv_algos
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
from biopsykit.utils.exceptions import EcgProcessingError, ValidationError

MODES = ["raise", "warn", "ignore"]
N_SAMPLES = 2560  # 10 s at 256 Hz


@pytest.fixture(scope="module")
def example():
    ecg, fs = get_ecg_example()
    return ecg[["ecg"]].iloc[:N_SAMPLES].copy(), fs


@pytest.fixture(scope="module")
def flat(example):
    ecg, fs = example
    return pd.DataFrame({"ecg": np.zeros(len(ecg))}, index=ecg.index), fs


@pytest.fixture(scope="module")
def peaks(example):
    ecg, fs = example
    clean = EcgPreprocessingNeurokit(method="neurokit").clean(ecg=ecg, sampling_rate_hz=fs).ecg_clean_
    algo = RPeakExtractionNeurokit(handle_missing_events="raise").extract(ecg=clean, sampling_rate_hz=fs)
    assert len(algo.points_) >= 4
    return algo.ecg_processed_, algo.points_, fs


def _pipeline(mode, **params):
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(handle_missing_events=mode)
    return pipeline.set_params(**params)


def _run(pipeline, ecg, fs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pipeline.run(SimpleNamespace(ecg=ecg, sampling_rate_hz=fs))


def _raises_exactly(exc_class, func, *args, **kwargs):
    """Assert ``func`` raises exactly ``exc_class`` (not a subclass), which must be a ValueError."""
    assert issubclass(exc_class, ValueError)
    with pytest.raises(ValueError) as info:  # noqa: PT011
        func(*args, **kwargs)
    assert type(info.value) is exc_class, repr(info.value)
    return info.value


# --- pipeline steps: missing steps, wrong classes, wrong actions, nested configuration ----------------------------------

STEP_CASES = {
    "hrv_extraction_algo-str": ("hrv_extraction_algo", "bad"),
    "hrv_correction-bool": ("hrv_r_peak_correction_algo", True),
    "r_peak_algo-None": ("r_peak_algo", None),
    "outlier_correction_algo-None": ("outlier_correction_algo", None),
    "preprocessing_algo-None": ("preprocessing_algo", None),
    "preprocessing_algo-int": ("preprocessing_algo", 5),
    "hrv_extraction-wrong-action": ("hrv_extraction_algo", RPeakOutlierCorrection()),
    "hrv_correction-wrong-action": ("hrv_r_peak_correction_algo", HrvExtraction()),
    "hrv_correction-extraction-class": ("hrv_r_peak_correction_algo", RPeakOutlierCorrection()),
    "correction-lipponen": ("outlier_correction_algo", RPeakOutlierCorrectionHrvLipponen2019()),
    "r_peak_algo-hrv": ("r_peak_algo", HrvExtraction()),
    "detection-chain-int": ("outlier_detection_algo", RPeakOutlierDetectionChain(detectors=5)),
    "detection-chain-str-entry": ("outlier_detection_algo", RPeakOutlierDetectionChain(detectors=[("a", "x")])),
    "detection-chain-nested-bad": (
        "outlier_detection_algo",
        RPeakOutlierDetectionChain(detectors=[("c", RPeakOutlierDetectionChain(detectors=5))]),
    ),
    "detection-list": ("outlier_detection_algo", [RPeakOutlierDetectionBerntson1990()]),
    "detection-str": ("outlier_detection_algo", "berntson"),
    "policy-NA": ("handle_missing_events", pd.NA),
    "policy-None": ("handle_missing_events", None),
    "policy-list": ("handle_missing_events", ["raise"]),
    "policy-array": ("handle_missing_events", np.array([1, 2])),
    "policy-bad-str": ("handle_missing_events", "bad"),
    "policy-int": ("handle_missing_events", 1),
}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("data", ["flat", "example"])
@pytest.mark.parametrize("case", list(STEP_CASES))
def test_pipeline_invalid_step_configuration_is_value_error(case, data, mode, flat, example):
    ecg, fs = flat if data == "flat" else example
    name, value = STEP_CASES[case]
    pipeline = _pipeline(mode, **{name: value})
    _raises_exactly(ValueError, pipeline.run, SimpleNamespace(ecg=ecg, sampling_rate_hz=fs))


def test_flat_ecg_with_wrong_algorithm_combination_no_longer_succeeds_silently(flat):
    ecg, fs = flat
    pipeline = _pipeline("ignore", outlier_correction_algo=None, hrv_extraction_algo=RPeakOutlierCorrection())
    _raises_exactly(ValueError, pipeline.run, SimpleNamespace(ecg=ecg, sampling_rate_hz=fs))


# --- numeric parameters: one validator for all thresholds -------------------------------------------------------------

BAD_NUMBERS = [
    np.timedelta64(1, "s"),
    np.datetime64("2024-01-01"),
    pd.Timedelta(seconds=1),
    10**400,
    -(10**400),
    pd.NA,
    None,
    True,
    np.bool_(True),
    "0.5",
    [0.5],
    np.nan,
    np.inf,
    complex(0.5, 0),
]
BAD_IDS = [repr(v)[:30] for v in BAD_NUMBERS]

THRESHOLD_DETECTORS = {
    "quality": lambda v: RPeakOutlierDetectionQuality(quality_threshold=v),
    "correlation": lambda v: RPeakOutlierDetectionCorrelation(correlation_threshold=v),
    "rr_statistics": lambda v: RPeakOutlierDetectionRRIntervalStatistics(rr_statistics_threshold=v),
    "rr_diff_statistics": lambda v: RPeakOutlierDetectionRRDiffIntervalStatistics(rr_diff_statistics_threshold=v),
    "physiological_low": lambda v: RPeakOutlierDetectionPhysiological(hr_thresholds=(v, 200)),
    "physiological_high": lambda v: RPeakOutlierDetectionPhysiological(hr_thresholds=(45, v)),
}


@pytest.mark.parametrize("value", BAD_NUMBERS, ids=BAD_IDS)
@pytest.mark.parametrize("detector", list(THRESHOLD_DETECTORS))
def test_standalone_threshold_validation(detector, value, peaks):
    ecg, rpeaks, fs = peaks
    algo = THRESHOLD_DETECTORS[detector](value)
    _raises_exactly(ValueError, algo.detect_outlier, ecg=ecg, rpeaks=rpeaks, sampling_rate_hz=fs)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("value", BAD_NUMBERS, ids=BAD_IDS)
@pytest.mark.parametrize("detector", list(THRESHOLD_DETECTORS))
def test_pipeline_threshold_validation_in_every_mode(detector, value, mode, flat):
    ecg, fs = flat
    chain = RPeakOutlierDetectionChain(detectors=[("d", THRESHOLD_DETECTORS[detector](value))])
    pipeline = _pipeline(mode, outlier_detection_algo=chain)
    _raises_exactly(ValueError, pipeline.run, SimpleNamespace(ecg=ecg, sampling_rate_hz=fs))


@pytest.mark.parametrize("value", [pd.NA, None, ["warn"], np.array([1]), 3, "bad"])
def test_standalone_handle_missing_events_validation(value, example):
    ecg, fs = example
    _raises_exactly(
        ValueError, RPeakExtractionNeurokit(handle_missing_events=value).extract, ecg=ecg, sampling_rate_hz=fs
    )
    quality = RPeakOutlierDetectionQuality(handle_missing_events=value)
    rpeaks = pd.DataFrame({"r_peak_quality": [0.9, 0.9]})
    _raises_exactly(ValueError, quality.detect_outlier, ecg=ecg, rpeaks=rpeaks, sampling_rate_hz=fs)


@pytest.mark.parametrize("value", [(1, 2), {"window_size": 0}, {"window_size": True}, {"window_size": 10**400}])
def test_imputation_params_validation(value, peaks):
    ecg, rpeaks, fs = peaks
    mask = pd.DataFrame({"is_outlier": False}, index=rpeaks.index)
    algo = RPeakOutlierCorrection(imputation_params=value)
    _raises_exactly(ValueError, algo.correct_outlier, ecg=ecg, rpeaks=rpeaks, outlier_detection_results=mask)


# --- HRV: validate configuration before running any correction ------------------------------------------------------


@pytest.fixture
def fixpeaks_spy(monkeypatch):
    calls = []
    original = nk.signal_fixpeaks

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(nk, "signal_fixpeaks", spy)
    return calls


def _rpeaks(n=40, fs=250):
    samples = np.arange(n) * fs
    return pd.DataFrame({"r_peak_sample": samples, "rr_interval_ms": np.full(n, 1000.0)}).rename_axis("heartbeat_id")


HRV_BAD = {
    "types-wrong-str": dict(extraction=HrvExtraction("wrong")),
    "types-wrong-list": dict(extraction=HrvExtraction(["time", 5])),
    "types-empty": dict(extraction=HrvExtraction([])),
    "extraction-str": dict(extraction="bad"),
    "extraction-None": dict(extraction=None),
    "extraction-wrong-class": dict(extraction=RPeakOutlierCorrection()),
    "correction-bool": dict(correction=True),
    "correction-str": dict(correction="bad"),
    "correction-wrong-class": dict(correction=HrvExtraction()),
}


@pytest.mark.parametrize("case", list(HRV_BAD))
def test_compute_hrv_from_rpeaks_validates_before_correction(case, fixpeaks_spy):
    kwargs = {"correction": RPeakOutlierCorrectionHrvLipponen2019(), "extraction": HrvExtraction()} | HRV_BAD[case]
    _raises_exactly(ValueError, compute_hrv_from_rpeaks, _rpeaks(), 250, kwargs["correction"], kwargs["extraction"])
    assert fixpeaks_spy == []


@pytest.mark.parametrize(
    ("correction", "extraction"),
    [
        (RPeakOutlierCorrectionHrvLipponen2019(), HrvExtraction("wrong")),
        (True, HrvExtraction()),
        ("bad", HrvExtraction()),
        (RPeakOutlierCorrectionHrvLipponen2019(), "bad"),
        (RPeakOutlierCorrectionHrvLipponen2019(), RPeakOutlierCorrection()),
    ],
)
def test_compute_hrv_results_validates_before_correction(correction, extraction, fixpeaks_spy):
    protocol = BaseProtocol(name="x")
    protocol.rpeak_data["Study"] = {"S1": {"P": _rpeaks()}, "S2": {"P": _rpeaks()}}
    _raises_exactly(
        ValueError,
        protocol.compute_hrv_results,
        "r",
        sampling_rate_hz=250,
        hrv_r_peak_correction_algo=correction,
        hrv_extraction_algo=extraction,
    )
    assert fixpeaks_spy == []
    assert "r" not in protocol.hrv_results


def test_resolve_hrv_algos_validates_hrv_types():
    _raises_exactly(ValueError, resolve_hrv_algos, "default", HrvExtraction("wrong"))


@pytest.mark.parametrize("mode", MODES)
def test_pipeline_validates_hrv_configuration_before_any_correction(mode, example, fixpeaks_spy):
    ecg, fs = example
    pipeline = _pipeline(mode, hrv_extraction_algo=HrvExtraction("wrong"))
    _raises_exactly(ValueError, pipeline.run, SimpleNamespace(ecg=ecg, sampling_rate_hz=fs))
    assert fixpeaks_spy == []


# --- ECG input: one shared validator at every entry point -----------------------------------------------------------


def _ecg_variants(ecg):
    n = len(ecg)
    inf = ecg.copy()
    inf.iloc[100, 0] = np.inf
    ninf = ecg.copy()
    ninf.iloc[100, 0] = -np.inf
    multi = ecg.copy()
    multi.columns = pd.MultiIndex.from_tuples([("ecg", "ecg")])
    return {
        "strings": (ecg.astype(str), ValidationError),
        "dicts": (pd.DataFrame({"ecg": [{"a": 1}] * n}, index=ecg.index), ValidationError),
        "bools": (ecg > ecg.median(), ValidationError),
        "complex": (ecg.astype(complex), ValidationError),
        "inf": (inf, ValueError),
        "-inf": (ninf, ValueError),
        "multiindex": (multi, ValidationError),
        "wrong-name": (ecg.rename(columns={"ecg": "signal"}), ValidationError),
        "duplicate-column": (pd.concat([ecg, ecg], axis=1), ValidationError),
        "extra-column": (ecg.assign(other=0.0), ValidationError),
    }


VARIANTS = list(_ecg_variants(pd.DataFrame({"ecg": [0.0] * 200})))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("variant", VARIANTS)
def test_pipeline_validates_ecg_schema_before_preprocessing(variant, mode, example, monkeypatch):
    ecg, fs = example
    data, exc_class = _ecg_variants(ecg)[variant]

    def fail(*args, **kwargs):
        raise AssertionError("preprocessing must not run on invalid ECG input")

    monkeypatch.setattr(EcgPreprocessingNeurokit, "clean", fail)
    _raises_exactly(exc_class, _pipeline(mode).run, SimpleNamespace(ecg=data, sampling_rate_hz=fs))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("variant", VARIANTS)
def test_extractor_validates_ecg_schema(variant, mode, example):
    ecg, fs = example
    data, exc_class = _ecg_variants(ecg)[variant]
    _raises_exactly(
        exc_class, RPeakExtractionNeurokit(handle_missing_events=mode).extract, ecg=data, sampling_rate_hz=fs
    )


# the processed ECG given to detectors and the correction can have more columns than ``ecg``
STEP_VARIANTS = [v for v in VARIANTS if v != "extra-column"]


@pytest.mark.parametrize("variant", STEP_VARIANTS)
def test_detection_and_correction_steps_validate_ecg_schema(variant, peaks):
    ecg, rpeaks, fs = peaks
    data, exc_class = _ecg_variants(ecg[["ecg"]].astype(float))[variant]
    mask = pd.DataFrame({"is_outlier": False}, index=rpeaks.index)
    correlation = RPeakOutlierDetectionCorrelation()
    chain = RPeakOutlierDetectionChain(detectors=[("berntson", RPeakOutlierDetectionBerntson1990())])
    for step in (correlation, chain):
        _raises_exactly(exc_class, step.detect_outlier, ecg=data, rpeaks=rpeaks, sampling_rate_hz=fs)
    _raises_exactly(
        exc_class,
        RPeakOutlierCorrection().correct_outlier,
        ecg=data,
        rpeaks=rpeaks,
        outlier_detection_results=mask,
    )


def test_nan_ecg_is_valid_input_for_steps(peaks):
    ecg, rpeaks, fs = peaks
    data = ecg.copy()
    data.loc[data.index[:5], "ecg"] = np.nan
    RPeakOutlierDetectionChain(detectors=[("b", RPeakOutlierDetectionBerntson1990())]).detect_outlier(
        ecg=data, rpeaks=rpeaks, sampling_rate_hz=fs
    )


def test_duplicate_r_peak_time_column_is_validation_error(peaks):
    ecg, rpeaks, fs = peaks
    duplicated = pd.concat([rpeaks, rpeaks[["r_peak_time"]]], axis=1)
    mask = pd.DataFrame({"is_outlier": False}, index=rpeaks.index)
    _raises_exactly(
        ValidationError,
        RPeakOutlierCorrection().correct_outlier,
        ecg=ecg,
        rpeaks=duplicated,
        outlier_detection_results=mask,
    )


# --- backend consistency: positions vs. indicators ------------------------------------------------------------------

POSITIONS = np.array([100, 300, 500, 700])


def _fake_ecg_peaks(indicator_positions):
    def fake(ecg, sampling_rate, method):
        indicator = np.zeros(len(ecg), dtype=int)
        indicator[indicator_positions] = 1
        return pd.DataFrame({"ECG_R_Peaks": indicator}), {"ECG_R_Peaks": POSITIONS.copy()}

    return fake


@pytest.fixture
def timed_ecg(example):
    ecg, fs = example
    index = pd.date_range("2024-01-01 10:00:00", periods=len(ecg), freq=pd.Timedelta(seconds=1 / fs))
    return ecg.set_axis(index), fs


def test_consistent_backend_output_derives_times_from_positions(timed_ecg, monkeypatch):
    ecg, fs = timed_ecg
    monkeypatch.setattr(nk, "ecg_peaks", _fake_ecg_peaks(POSITIONS))
    algo = RPeakExtractionNeurokit(handle_missing_events="ignore").extract(ecg=ecg, sampling_rate_hz=fs)
    assert list(algo.points_["r_peak_sample"]) == list(POSITIONS)
    assert list(algo.points_["r_peak_time"]) == list(ecg.index[POSITIONS])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "indicator_positions",
    [POSITIONS + 1, POSITIONS - 1, np.array([], dtype=int), POSITIONS[:3], np.append(POSITIONS, 900)],
    ids=["shifted+1", "shifted-1", "all-zero", "missing-peak", "extra-peak"],
)
def test_inconsistent_backend_indicators_are_processing_errors(indicator_positions, mode, timed_ecg, monkeypatch):
    ecg, fs = timed_ecg
    monkeypatch.setattr(nk, "ecg_peaks", _fake_ecg_peaks(indicator_positions))
    _raises_exactly(
        EcgProcessingError,
        RPeakExtractionNeurokit(handle_missing_events=mode).extract,
        ecg=ecg,
        sampling_rate_hz=fs,
    )


@pytest.mark.parametrize("mode", MODES)
def test_inconsistent_backend_indicators_in_pipeline(mode, example, monkeypatch):
    ecg, fs = example
    monkeypatch.setattr(nk, "ecg_peaks", _fake_ecg_peaks(POSITIONS + 1))
    pipeline = _pipeline(mode)
    _raises_exactly(EcgProcessingError, pipeline.run, SimpleNamespace(ecg=ecg, sampling_rate_hz=fs))


@pytest.mark.parametrize("bad", ["non-binary", "wrong-length", "no-column"])
def test_malformed_indicator_array(bad, timed_ecg, monkeypatch):
    ecg, fs = timed_ecg

    def fake(ecg, sampling_rate, method):
        indicator = np.zeros(len(ecg), dtype=int)
        indicator[POSITIONS] = 1
        if bad == "non-binary":
            indicator[POSITIONS] = 2
        if bad == "wrong-length":
            indicator = indicator[:-1]
        frame = pd.DataFrame({"other" if bad == "no-column" else "ECG_R_Peaks": indicator})
        return frame, {"ECG_R_Peaks": POSITIONS.copy()}

    monkeypatch.setattr(nk, "ecg_peaks", fake)
    _raises_exactly(
        EcgProcessingError,
        RPeakExtractionNeurokit(handle_missing_events="raise").extract,
        ecg=ecg,
        sampling_rate_hz=fs,
    )


# --- ignore is silent (also in the outlier detector) -----------------------------------------------------------------


@pytest.mark.parametrize(("mode", "expect_warning"), [("raise", True), ("warn", True), ("ignore", False)])
def test_missing_quality_warning_follows_handle_missing_events(mode, expect_warning):
    rpeaks = pd.DataFrame({"r_peak_quality": [0.9, np.nan, 0.8, 0.9]})
    algo = RPeakOutlierDetectionQuality(handle_missing_events=mode)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        algo.detect_outlier(ecg=pd.DataFrame({"ecg": [0.0]}), rpeaks=rpeaks, sampling_rate_hz=100)
    assert any("missing 'r_peak_quality'" in str(w.message) for w in caught) is expect_warning
    assert list(algo.points_["is_outlier"]) == [False] * 4


@pytest.mark.parametrize(("mode", "expect_warning"), [("raise", True), ("warn", True), ("ignore", False)])
def test_pipeline_forwards_policy_to_quality_detector(mode, expect_warning, example, monkeypatch):
    ecg, fs = example

    def fail(*args, **kwargs):
        raise ValueError("quality estimation not available")

    monkeypatch.setattr(nk, "ecg_quality", fail)
    pipeline = _pipeline(mode, hrv_extraction_algo=None, hrv_r_peak_correction_algo=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline.run(SimpleNamespace(ecg=ecg, sampling_rate_hz=fs))
    messages = [str(w.message) for w in caught]
    assert any("missing 'r_peak_quality'" in m for m in messages) is expect_warning
    if mode == "ignore":
        assert messages == []
    quality = dict(pipeline.outlier_detection_algo_.detectors_)["quality"]
    assert quality.handle_missing_events == mode
