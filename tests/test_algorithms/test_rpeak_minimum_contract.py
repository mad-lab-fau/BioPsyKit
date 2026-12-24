"""Too few R-peaks are invalid input and raise one uniform error in every R-peak consumer."""

import warnings
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from biopsykit.signals.ecg import EcgProcessingPipeline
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
from biopsykit.utils.exceptions import EcgProcessingError, InsufficientRPeaksError

FS = 1000
RESULT_ATTRS = EcgProcessingPipeline._RESULT_ATTRS  # noqa: SLF001


@pytest.fixture(scope="module")
def raw_ecg():
    path = Path(__file__).parent.parent / "test_data" / "pep" / "pep_test_ecg.csv"
    return pd.read_csv(path, index_col=0, parse_dates=True)


@pytest.fixture(scope="module")
def extracted(raw_ecg):
    ecg = EcgPreprocessingNeurokit(method="neurokit").clean(ecg=raw_ecg, sampling_rate_hz=FS).ecg_clean_
    result = RPeakExtractionNeurokit().extract(ecg=ecg, sampling_rate_hz=FS)
    return result.ecg_processed_, result.points_


def assert_uniform_error(err, name, minimum, got):
    assert isinstance(err.value, InsufficientRPeaksError)
    assert isinstance(err.value, EcgProcessingError)
    assert isinstance(err.value, ValueError)
    assert str(err.value) == f"{name} requires at least {minimum} R-peaks, got {got}."


DETECTORS = [
    (RPeakOutlierDetectionBerntson1990, 2),
    (RPeakOutlierDetectionPhysiological, 2),
    (RPeakOutlierDetectionQuality, 2),
    (RPeakOutlierDetectionRRIntervalStatistics, 2),
    (RPeakOutlierDetectionRRDiffIntervalStatistics, 2),
    (RPeakOutlierDetectionCorrelation, 4),
]


@pytest.mark.parametrize(("detector_type", "minimum"), DETECTORS)
def test_detectors_raise_below_minimum_and_run_at_minimum(detector_type, minimum, extracted):
    ecg, peaks = extracted
    for n_peaks in range(minimum):
        with pytest.raises(InsufficientRPeaksError) as err:
            detector_type().detect_outlier(ecg=ecg, rpeaks=peaks.iloc[:n_peaks], sampling_rate_hz=FS)
        assert_uniform_error(err, detector_type.__name__, minimum, n_peaks)
    detector = detector_type().detect_outlier(ecg=ecg, rpeaks=peaks.iloc[:minimum], sampling_rate_hz=FS)
    assert len(detector.points_) == minimum


def test_chain_requires_most_demanding_detector(extracted):
    ecg, peaks = extracted
    chain = RPeakOutlierDetectionChain(
        detectors=[
            ("berntson", RPeakOutlierDetectionBerntson1990()),
            ("nested", RPeakOutlierDetectionChain(detectors=[("corr", RPeakOutlierDetectionCorrelation())])),
        ]
    )
    for n_peaks in range(4):
        with pytest.raises(InsufficientRPeaksError) as err:
            chain.detect_outlier(ecg=ecg, rpeaks=peaks.iloc[:n_peaks], sampling_rate_hz=FS)
        assert_uniform_error(err, "RPeakOutlierDetectionChain", 4, n_peaks)
        assert not hasattr(chain, "points_")
    assert len(chain.detect_outlier(ecg=ecg, rpeaks=peaks.iloc[:4], sampling_rate_hz=FS).points_) == 4


def test_empty_chain_accepts_any_number_of_peaks(extracted):
    ecg, peaks = extracted
    chain = RPeakOutlierDetectionChain().detect_outlier(ecg=ecg, rpeaks=peaks.iloc[:0], sampling_rate_hz=FS)
    assert chain.points_.empty


@pytest.mark.parametrize("imputation_type", ["linear_interpolation", "moving_average"])
def test_outlier_correction_raises_below_minimum(imputation_type, extracted):
    ecg, peaks = extracted
    for n_peaks in range(3):
        p = peaks.iloc[:n_peaks]
        mask = pd.DataFrame({"is_outlier": False}, index=p.index)
        with pytest.raises(InsufficientRPeaksError) as err:
            RPeakOutlierCorrection(imputation_type=imputation_type).correct_outlier(
                ecg=ecg, rpeaks=p, outlier_detection_results=mask
            )
        assert_uniform_error(err, "RPeakOutlierCorrection", 3, n_peaks)
    p = peaks.iloc[:3]
    mask = pd.DataFrame({"is_outlier": False}, index=p.index)
    result = RPeakOutlierCorrection(imputation_type=imputation_type).correct_outlier(
        ecg=ecg, rpeaks=p, outlier_detection_results=mask
    )
    assert len(result.points_) == 3


def test_outlier_correction_checks_before_validating_inputs(extracted):
    ecg, peaks = extracted
    with pytest.raises(InsufficientRPeaksError):
        RPeakOutlierCorrection().correct_outlier(ecg=ecg, rpeaks=peaks.iloc[:0], outlier_detection_results=[])


def test_lipponen_raises_below_minimum(extracted):
    _, peaks = extracted
    for n_peaks in range(2):
        with pytest.raises(InsufficientRPeaksError) as err:
            RPeakOutlierCorrectionHrvLipponen2019().correct_outlier(rpeaks=peaks.iloc[:n_peaks], sampling_rate_hz=FS)
        assert_uniform_error(err, "RPeakOutlierCorrectionHrvLipponen2019", 2, n_peaks)
    result = RPeakOutlierCorrectionHrvLipponen2019().correct_outlier(rpeaks=peaks.iloc[:2], sampling_rate_hz=FS)
    assert len(result.points_) >= 1


@pytest.mark.parametrize(
    ("hrv_types", "minimum"),
    [
        ("time", 2),
        ("hrv_time", 2),
        ("frequency", 4),
        ("nonlinear", 4),
        ("default", 4),
        ("all", 4),
        (["time", "nonlinear"], 4),
    ],
)
def test_hrv_extraction_raises_below_minimum(hrv_types, minimum, extracted):
    _, peaks = extracted
    for n_peaks in range(minimum):
        with pytest.raises(InsufficientRPeaksError) as err:
            HrvExtraction(hrv_types=hrv_types).extract(rpeaks=peaks.iloc[:n_peaks], sampling_rate_hz=FS)
        assert_uniform_error(err, "HrvExtraction", minimum, n_peaks)
    result = HrvExtraction(hrv_types=hrv_types).extract(rpeaks=peaks.iloc[:minimum], sampling_rate_hz=FS)
    assert not result.hrv_extracted_.empty


def test_hrv_extraction_keeps_type_validation_first(extracted):
    _, peaks = extracted
    # re-pinned: TypeError -> ValueError
    with pytest.raises(ValueError, match="Invalid hrv_type"):
        HrvExtraction(hrv_types="bogus").extract(rpeaks=peaks.iloc[:0], sampling_rate_hz=FS)


class TruncatedExtractor(RPeakExtractionNeurokit):
    """NeuroKit extractor that only reports the first ``n_peaks`` peaks (annotations stay complete)."""

    def __init__(self, n_peaks=None, handle_missing_events="raise", method="neurokit"):
        self.n_peaks = n_peaks
        super().__init__(handle_missing_events=handle_missing_events, method=method)

    def extract(self, *, ecg, sampling_rate_hz):
        super().extract(ecg=ecg, sampling_rate_hz=sampling_rate_hz)
        self.points_ = self.points_.iloc[: self.n_peaks]
        return self


def build_pipeline(n_peaks, *, compute_hrv=True, detector="default", hrv_types="default"):
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(compute_hrv=compute_hrv)
    pipeline = pipeline.clone().set_params(r_peak_algo=TruncatedExtractor(n_peaks))
    if detector is None:
        pipeline = pipeline.set_params(outlier_detection_algo=None)
    elif detector == "physiological":
        pipeline = pipeline.set_params(outlier_detection_algo=RPeakOutlierDetectionPhysiological())
    if compute_hrv:
        pipeline = pipeline.set_params(hrv_extraction_algo=HrvExtraction(hrv_types=hrv_types))
    return pipeline


@pytest.fixture
def datapoint(raw_ecg):
    return SimpleNamespace(ecg=raw_ecg, sampling_rate_hz=FS)


@pytest.mark.parametrize(
    ("kwargs", "minimum"),
    [
        ({"compute_hrv": True}, 4),
        ({"compute_hrv": False}, 4),
        ({"compute_hrv": False, "detector": None}, 3),
        ({"compute_hrv": False, "detector": "physiological"}, 3),
        ({"compute_hrv": True, "detector": "physiological", "hrv_types": "time"}, 3),
        ({"compute_hrv": True, "detector": None, "hrv_types": "nonlinear"}, 4),
    ],
)
def test_pipeline_raises_before_any_step_below_minimum(kwargs, minimum, datapoint):
    for n_peaks in range(minimum):
        pipeline = build_pipeline(n_peaks, **kwargs)
        with pytest.raises(InsufficientRPeaksError) as err:
            pipeline.run(datapoint)
        assert_uniform_error(err, "EcgProcessingPipeline", minimum, n_peaks)
        assert not any(hasattr(pipeline, name) for name in RESULT_ATTRS)
    assert hasattr(build_pipeline(minimum, **kwargs).run(datapoint), "rpeaks_")


def test_pipeline_failure_clears_previous_results(datapoint):
    pipeline = build_pipeline(None)
    pipeline.run(datapoint)
    assert hasattr(pipeline, "rpeaks_")
    pipeline.set_params(r_peak_algo=TruncatedExtractor(1))
    with pytest.raises(InsufficientRPeaksError):
        pipeline.run(datapoint)
    assert not any(hasattr(pipeline, name) for name in RESULT_ATTRS)


@pytest.mark.parametrize("compute_hrv", [True, False])
@pytest.mark.parametrize("policy", ["warn", "ignore"])
def test_pipeline_with_no_detectable_peaks_returns_empty_results(compute_hrv, policy, datapoint):
    # re-pinned: warn/ignore used to raise InsufficientRPeaksError("EcgProcessingPipeline requires at least ...");
    # they now return empty typed R-peaks (see test_ecg_error_contract.py for the full contract)
    flat = SimpleNamespace(ecg=datapoint.ecg.iloc[:1000].assign(ecg=0.0), sampling_rate_hz=FS)
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(
        compute_hrv=compute_hrv, handle_missing_events=policy
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline.run(flat)
    assert (len(caught) >= 1) == (policy == "warn")
    assert pipeline.rpeaks_.empty
    assert pipeline.rpeaks_raw_.empty


def test_pipeline_with_raise_policy_raises_uniform_error_from_extractor(datapoint):
    # re-pinned: plain EcgProcessingError -> InsufficientRPeaksError (the same class as with warn/ignore)
    flat = SimpleNamespace(ecg=datapoint.ecg.iloc[:1000].assign(ecg=0.0), sampling_rate_hz=FS)
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline()
    with pytest.raises(InsufficientRPeaksError, match="Too few R peaks"):
        pipeline.run(flat)


@pytest.mark.parametrize("imputation_type", ["linear_interpolation", "moving_average"])
@pytest.mark.parametrize("n_valid", [0, 1, 2])
def test_outlier_correction_requires_valid_peaks_after_outlier_removal(imputation_type, n_valid, extracted):
    ecg, peaks = extracted
    p = peaks.iloc[:6]
    mask = pd.DataFrame({"is_outlier": [False] * n_valid + [True] * (len(p) - n_valid)}, index=p.index)
    with pytest.raises(InsufficientRPeaksError) as err:
        RPeakOutlierCorrection(imputation_type=imputation_type).correct_outlier(
            ecg=ecg, rpeaks=p, outlier_detection_results=mask
        )
    assert_uniform_error(err, "RPeakOutlierCorrection", 3, f"{n_valid} (after outlier removal)")
    assert str(err.value).startswith("RPeakOutlierCorrection requires at least 3 R-peaks, got ")


@pytest.mark.parametrize("compute_hrv", [True, False])
def test_pipeline_with_detector_flagging_everything_raises_uniform_error(compute_hrv, datapoint):
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(compute_hrv=compute_hrv)
    pipeline.set_params(outlier_detection_algo=RPeakOutlierDetectionPhysiological(hr_thresholds=(10, 20)))
    with pytest.raises(InsufficientRPeaksError) as err:
        pipeline.run(datapoint)
    assert str(err.value).startswith("RPeakOutlierCorrection requires at least 3 R-peaks, got ")
    assert str(err.value).endswith("(after outlier removal).")
    assert not any(hasattr(pipeline, name) for name in RESULT_ATTRS)


def test_invalid_detector_in_chain_raises_value_error_in_detector_and_pipeline(extracted, datapoint):
    ecg, peaks = extracted
    chain = RPeakOutlierDetectionChain(detectors=[("a", object())])
    # re-pinned: TypeError -> ValueError
    with pytest.raises(ValueError, match="must inherit BaseRPeakOutlierDetection"):
        chain.detect_outlier(ecg=ecg, rpeaks=peaks, sampling_rate_hz=FS)
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline().set_params(outlier_detection_algo=chain)
    with pytest.raises(ValueError, match="must inherit BaseRPeakOutlierDetection"):
        pipeline.run(datapoint)
