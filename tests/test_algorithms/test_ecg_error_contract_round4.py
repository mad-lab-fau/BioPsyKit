"""Error contract, part 4: algorithms are checked against the signature the pipeline calls; window size validation."""

import warnings
from types import SimpleNamespace

import neurokit2 as nk
import numpy as np
import pandas as pd
import pytest

from biopsykit.example_data import get_ecg_example
from biopsykit.signals.ecg import EcgProcessingPipeline
from biopsykit.signals.ecg._hrv import compute_hrv_from_rpeaks, correct_rpeaks_for_hrv, resolve_hrv_algos
from biopsykit.signals.ecg.event_extraction import (
    BaseEcgExtraction,
    QPeakExtractionVanLien2013,
    RPeakExtractionNeurokit,
)
from biopsykit.signals.ecg.hrv_extraction import HrvExtraction
from biopsykit.signals.ecg.outlier_correction import (
    BaseRPeakOutlierDetection,
    RPeakOutlierCorrection,
    RPeakOutlierCorrectionHrvLipponen2019,
    RPeakOutlierDetectionBerntson1990,
    RPeakOutlierDetectionChain,
)
from biopsykit.signals.ecg.preprocessing import EcgPreprocessingNeurokit

MODES = ["raise", "warn", "ignore"]


@pytest.fixture(scope="module")
def example():
    ecg, fs = get_ecg_example()
    return ecg[["ecg"]].iloc[:2560].copy(), fs


@pytest.fixture(scope="module")
def flat(example):
    ecg, fs = example
    return pd.DataFrame({"ecg": np.zeros(len(ecg))}, index=ecg.index), fs


@pytest.fixture
def guards(monkeypatch):
    """Record calls of preprocessing and ``nk.signal_fixpeaks``: invalid configuration must run neither."""
    calls = []
    original_fix = nk.signal_fixpeaks
    original_clean = EcgPreprocessingNeurokit.clean

    def fix(*args, **kwargs):
        calls.append("signal_fixpeaks")
        return original_fix(*args, **kwargs)

    def clean(self, *args, **kwargs):
        calls.append("clean")
        return original_clean(self, *args, **kwargs)

    monkeypatch.setattr(nk, "signal_fixpeaks", fix)
    monkeypatch.setattr(EcgPreprocessingNeurokit, "clean", clean)
    return calls


def _raises_value_error(func, *args, **kwargs):
    with pytest.raises(ValueError) as info:  # noqa: PT011
        func(*args, **kwargs)
    assert type(info.value) is ValueError, repr(info.value)
    return info.value


def _rpeaks(n=40, fs=250):
    return pd.DataFrame({"r_peak_sample": np.arange(n) * fs, "rr_interval_ms": np.full(n, 1000.0)}).rename_axis(
        "heartbeat_id"
    )


INCOMPATIBLE = {
    "r_peak_algo-vanlien": ("r_peak_algo", QPeakExtractionVanLien2013()),
    "r_peak_algo-hrv": ("r_peak_algo", HrvExtraction()),
    "hrv_extraction-vanlien": ("hrv_extraction_algo", QPeakExtractionVanLien2013()),
    "hrv_extraction-rpeak-extractor": ("hrv_extraction_algo", RPeakExtractionNeurokit()),
    "hrv_correction-correction": ("hrv_r_peak_correction_algo", RPeakOutlierCorrection()),
    "correction-lipponen": ("outlier_correction_algo", RPeakOutlierCorrectionHrvLipponen2019()),
    "detection-extractor": ("outlier_detection_algo", RPeakExtractionNeurokit()),
    "preprocessing-extractor": ("preprocessing_algo", RPeakExtractionNeurokit()),
}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("data", ["flat", "example"])
@pytest.mark.parametrize("case", list(INCOMPATIBLE))
def test_pipeline_rejects_incompatible_algorithms_before_processing(case, data, mode, flat, example, guards):
    ecg, fs = flat if data == "flat" else example
    name, value = INCOMPATIBLE[case]
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(handle_missing_events=mode)
    pipeline.set_params(**{name: value})
    error = _raises_value_error(pipeline.run, SimpleNamespace(ecg=ecg, sampling_rate_hz=fs))
    assert name in str(error)
    assert guards == []


def test_pipeline_rejects_vanlien_as_hrv_extraction_on_flat_ecg_in_ignore_mode(flat, guards):
    # before: silently accepted, because no R-peaks were found and the extraction never ran
    ecg, fs = flat
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(handle_missing_events="ignore")
    pipeline.set_params(hrv_extraction_algo=QPeakExtractionVanLien2013())
    _raises_value_error(pipeline.run, SimpleNamespace(ecg=ecg, sampling_rate_hz=fs))
    assert guards == []


@pytest.mark.parametrize(
    "extraction", [RPeakExtractionNeurokit(), QPeakExtractionVanLien2013(), RPeakOutlierCorrection()]
)
def test_compute_hrv_from_rpeaks_rejects_incompatible_extraction(extraction, guards):
    _raises_value_error(compute_hrv_from_rpeaks, _rpeaks(), 250, RPeakOutlierCorrectionHrvLipponen2019(), extraction)
    assert guards == []


@pytest.mark.parametrize("correction", [RPeakOutlierCorrection(), HrvExtraction(), RPeakExtractionNeurokit()])
def test_hrv_helpers_reject_incompatible_correction(correction, guards):
    _raises_value_error(correct_rpeaks_for_hrv, _rpeaks(), 250, correction)
    _raises_value_error(compute_hrv_from_rpeaks, _rpeaks(), 250, correction, HrvExtraction())
    _raises_value_error(resolve_hrv_algos, correction, HrvExtraction())
    assert guards == []


@pytest.mark.parametrize("extraction", [RPeakExtractionNeurokit(), QPeakExtractionVanLien2013()])
def test_resolve_hrv_algos_rejects_incompatible_extraction(extraction):
    _raises_value_error(resolve_hrv_algos, "default", extraction)


# --- signature check: compatible custom algorithms keep working ------------------------------------------------------


class _PointsOnlyExtractor(BaseEcgExtraction):
    def extract(self, *, ecg, sampling_rate_hz):
        self.points_ = RPeakExtractionNeurokit().extract(ecg=ecg, sampling_rate_hz=sampling_rate_hz).points_
        return self


class _OptionalExtraExtractor(_PointsOnlyExtractor):
    def extract(self, *, ecg, sampling_rate_hz, verbose=False):  # noqa: ARG002
        return super().extract(ecg=ecg, sampling_rate_hz=sampling_rate_hz)


class _KwargsExtractor(_PointsOnlyExtractor):
    def extract(self, **kwargs):
        return super().extract(**kwargs)


class _RequiredExtraExtractor(_PointsOnlyExtractor):
    def extract(self, *, ecg, sampling_rate_hz, heartbeats):  # noqa: ARG002
        return self


class _MissingRateExtractor(_PointsOnlyExtractor):
    def extract(self, *, ecg):  # noqa: ARG002
        return self


class _PositionalOnlyExtractor(_PointsOnlyExtractor):
    def extract(self, ecg, sampling_rate_hz, /):  # noqa: ARG002
        return self


@pytest.mark.parametrize("extractor", [_PointsOnlyExtractor, _OptionalExtraExtractor, _KwargsExtractor])
def test_compatible_custom_extractors_are_accepted(extractor, example):
    ecg, fs = example
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(handle_missing_events="ignore")
    pipeline.set_params(r_peak_algo=extractor())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipeline.run(SimpleNamespace(ecg=ecg, sampling_rate_hz=fs))
    assert len(pipeline.rpeaks_raw_) >= 4


@pytest.mark.parametrize("extractor", [_RequiredExtraExtractor, _MissingRateExtractor, _PositionalOnlyExtractor])
@pytest.mark.parametrize("mode", MODES)
def test_incompatible_custom_extractor_signatures_are_rejected(extractor, mode, flat, guards):
    ecg, fs = flat
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(handle_missing_events=mode)
    pipeline.set_params(r_peak_algo=extractor())
    error = _raises_value_error(pipeline.run, SimpleNamespace(ecg=ecg, sampling_rate_hz=fs))
    assert "extract(ecg, sampling_rate_hz)" in str(error)
    assert guards == []


def test_custom_detector_with_wrong_signature_is_rejected_by_the_pipeline(flat, guards):
    class Detector(BaseRPeakOutlierDetection):
        def detect_outlier(self, *, rpeaks):  # noqa: ARG002
            return self

    ecg, fs = flat
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(handle_missing_events="warn")
    pipeline.set_params(outlier_detection_algo=Detector())
    _raises_value_error(pipeline.run, SimpleNamespace(ecg=ecg, sampling_rate_hz=fs))
    assert guards == []


# --- imputation window size -------------------------------------------------------------------------------------------

BAD_WINDOWS = [
    np.timedelta64(1, "s"),
    np.timedelta64(3, "D"),
    np.datetime64("2024-01-01"),
    pd.Timedelta(seconds=1),
    True,
    np.bool_(True),
    1.5,
    3.0,
    "3",
    None,
    0,
    -1,
    10**400,
    2**31,
]


@pytest.mark.parametrize("window", BAD_WINDOWS, ids=[repr(w)[:25] for w in BAD_WINDOWS])
def test_invalid_window_size_is_rejected_before_any_processing(window, example, guards):
    ecg, fs = example
    correction = RPeakOutlierCorrection(imputation_type="moving_average", imputation_params={"window_size": window})
    for mode in MODES:
        pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(handle_missing_events=mode)
        pipeline.set_params(outlier_correction_algo=correction)
        _raises_value_error(pipeline.run, SimpleNamespace(ecg=ecg, sampling_rate_hz=fs))
    assert guards == []
    _raises_value_error(correction._assert_params)


@pytest.mark.parametrize("window", [1, 21, np.int64(5), np.int32(7), 2**31 - 1])
def test_valid_window_sizes_are_accepted(window):
    RPeakOutlierCorrection(imputation_type="moving_average", imputation_params={"window_size": window})._assert_params()


# --- positional-only parameters and detectors inside chains -----------------------------------------------------------


class _PosOnlyBeforeKeywords(_PointsOnlyExtractor):
    def extract(self, beats, /, *, ecg, sampling_rate_hz):  # noqa: ARG002
        return self


class _PosOnlyWithKwargs(HrvExtraction):
    def extract(self, rpeaks, /, **kwargs):  # noqa: ARG002
        return self


class _PosOnlyCorrection(RPeakOutlierCorrectionHrvLipponen2019):
    def correct_outlier(self, rpeaks, /, **kwargs):  # noqa: ARG002
        return self


class _BadDetector(BaseRPeakOutlierDetection):
    def detect_outlier(self, *, rpeaks):  # noqa: ARG002
        return self


class _PosOnlyDetector(BaseRPeakOutlierDetection):
    def detect_outlier(self, ecg, /, **kwargs):  # noqa: ARG002
        return self


def _chains(detector):
    return {
        "chain": RPeakOutlierDetectionChain(detectors=[("bad", detector)]),
        "nested": RPeakOutlierDetectionChain(
            detectors=[("inner", RPeakOutlierDetectionChain(detectors=[("bad", detector)]))]
        ),
        "mixed": RPeakOutlierDetectionChain(detectors=[("ok", RPeakOutlierDetectionBerntson1990()), ("bad", detector)]),
    }


POSITIONAL_SLOTS = {
    "r_peak_algo": _PosOnlyBeforeKeywords(),
    "hrv_extraction_algo": _PosOnlyWithKwargs(),
    "hrv_r_peak_correction_algo": _PosOnlyCorrection(),
    "outlier_detection_algo": _PosOnlyDetector(),
}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("data", ["flat", "example"])
@pytest.mark.parametrize("slot", list(POSITIONAL_SLOTS))
def test_pipeline_rejects_positional_only_parameters(slot, data, mode, flat, example, guards):
    ecg, fs = flat if data == "flat" else example
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(handle_missing_events=mode)
    pipeline.set_params(**{slot: POSITIONAL_SLOTS[slot]})
    error = _raises_value_error(pipeline.run, SimpleNamespace(ecg=ecg, sampling_rate_hz=fs))
    assert slot in str(error)
    assert guards == []


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("data", ["flat", "example"])
@pytest.mark.parametrize("detector", [_BadDetector, _PosOnlyDetector], ids=["wrong-keywords", "positional-only"])
@pytest.mark.parametrize("shape", ["chain", "nested", "mixed"])
def test_pipeline_validates_detectors_inside_chains(shape, detector, data, mode, flat, example, guards):
    ecg, fs = flat if data == "flat" else example
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(handle_missing_events=mode)
    pipeline.set_params(outlier_detection_algo=_chains(detector())[shape])
    _raises_value_error(pipeline.run, SimpleNamespace(ecg=ecg, sampling_rate_hz=fs))
    assert guards == []


@pytest.mark.parametrize("detector", [_BadDetector, _PosOnlyDetector], ids=["wrong-keywords", "positional-only"])
@pytest.mark.parametrize("shape", ["chain", "nested", "mixed"])
def test_chain_validates_children_in_its_own_assert_params(shape, detector, example, guards):
    ecg, fs = example
    chain = _chains(detector())[shape]
    _raises_value_error(chain._assert_params)
    rpeaks = _rpeaks(fs=int(fs))
    _raises_value_error(chain.detect_outlier, ecg=ecg, rpeaks=rpeaks, sampling_rate_hz=fs)
    assert guards == []


def test_hrv_helpers_reject_positional_only_algorithms(guards):
    _raises_value_error(
        compute_hrv_from_rpeaks, _rpeaks(), 250, RPeakOutlierCorrectionHrvLipponen2019(), _PosOnlyWithKwargs()
    )
    _raises_value_error(compute_hrv_from_rpeaks, _rpeaks(), 250, _PosOnlyCorrection(), HrvExtraction())
    _raises_value_error(correct_rpeaks_for_hrv, _rpeaks(), 250, _PosOnlyCorrection())
    _raises_value_error(resolve_hrv_algos, _PosOnlyCorrection(), HrvExtraction())
    _raises_value_error(resolve_hrv_algos, "default", _PosOnlyWithKwargs())
    assert guards == []


def test_compatible_detector_in_chain_still_works(example):
    class Compatible(BaseRPeakOutlierDetection):
        def detect_outlier(self, **kwargs):
            self.points_ = pd.DataFrame({"is_outlier": False}, index=kwargs["rpeaks"].index)
            return self

    ecg, fs = example
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(handle_missing_events="ignore")
    pipeline.set_params(outlier_detection_algo=RPeakOutlierDetectionChain(detectors=[("c", Compatible())]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipeline.run(SimpleNamespace(ecg=ecg, sampling_rate_hz=fs))
    assert not pipeline.outlier_mask_["is_outlier"].any()
