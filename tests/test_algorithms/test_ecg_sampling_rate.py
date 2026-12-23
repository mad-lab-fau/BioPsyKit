"""Datapoint metadata must resolve unambiguously before processing starts."""

from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import get_type_hints

import numpy as np
import pandas as pd
import pytest

from biopsykit.io.biopac import BiopacDataset
from biopsykit.signals.ecg import EcgDatapoint, EcgProcessingPipeline
from biopsykit.signals.ecg.event_extraction import RPeakExtractionNeurokit
from biopsykit.utils.exceptions import EcgProcessingError

ALIASES = ["sampling_rate_hz", "sampling_rate_hz_ecg", "sampling_rate_ecg", "fs", "sampling_rate"]


def test_public_datapoint_contract():
    """Expose the structural recording contract on the public pipeline API."""
    for name, value_type in (("ecg", pd.DataFrame), ("sampling_rate_hz", float)):
        member = getattr(EcgDatapoint, name)
        assert isinstance(member, property)
        assert member.fset is None
        assert get_type_hints(member.fget)["return"] is value_type
    assert get_type_hints(EcgProcessingPipeline.run)["datapoint"] is EcgDatapoint


@pytest.mark.parametrize("alias", ALIASES)
def test_each_supported_alias_reaches_preprocessor(alias, monkeypatch):
    """Forward each accepted alias as the ECG sampling rate."""
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(compute_hrv=False)
    calls = []

    def stop_after_rate_check(_self, *, ecg, sampling_rate_hz):
        assert len(ecg) == 2
        calls.append(sampling_rate_hz)
        raise RuntimeError("reached preprocessing")

    monkeypatch.setattr(type(pipeline.preprocessing_algo), "clean", stop_after_rate_check)
    datapoint = SimpleNamespace(ecg=pd.DataFrame({"ecg": [1.0, 2.0]}), **{alias: 1000})
    with pytest.raises(RuntimeError, match="reached preprocessing"):
        pipeline.run(datapoint)
    assert calls == [1000]


@pytest.mark.parametrize(
    "attributes",
    [
        {"fs": None, "sampling_rate_hz": 1000},
        {"sampling_rate_hz": None, "fs": 1000},
        {"fs": 1000, "sampling_rate_hz": 1000.0},
        {"sampling_rate_hz": np.int64(1000)},
        {"sampling_rate_hz_ecg": np.float64(1000), "sampling_rate_hz_acc": 100},
    ],
)
def test_unset_aliases_and_other_stream_rates_do_not_mask_ecg(attributes):
    """Ignore unset aliases and unrelated stream rates."""
    assert EcgProcessingPipeline._get_sampling_rate(SimpleNamespace(**attributes)) == 1000


@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        np.nan,
        np.inf,
        True,
        np.bool_(True),
        "1000",
        [1000],
        np.timedelta64(1000, "ns"),
        np.timedelta64(1000, "ms"),
        np.timedelta64("NaT"),
        np.datetime64("2026-01-01"),
        np.datetime64("NaT"),
        10**400,
        Fraction(1, 10**400),
    ],
)
@pytest.mark.parametrize("alias", ["sampling_rate_hz", "fs"])
def test_invalid_rates_are_rejected(value, alias):
    """Raise an attribute-specific ECG error for invalid rate metadata."""
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(compute_hrv=False)
    datapoint = SimpleNamespace(ecg=pd.DataFrame({"ecg": [1.0, 2.0]}), **{alias: value})
    with pytest.raises(EcgProcessingError, match=f"Invalid ECG sampling rate in '{alias}'"):
        pipeline.run(datapoint)


@pytest.mark.parametrize(
    "attributes",
    [
        {},
        {"fs": None},
        {"fs": 500, "sampling_rate_hz": 1000},
        {"sampling_rate_hz_ecg": 500, "sampling_rate_hz": 1000},
        {"fs": 0, "sampling_rate_hz": 1000},
        {"fs": 2**53 + 1, "sampling_rate_hz": 2**53},
    ],
)
def test_missing_or_conflicting_rates_are_rejected(attributes):
    """Reject missing, conflicting or invalid secondary aliases."""
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(compute_hrv=False)
    datapoint = SimpleNamespace(ecg=pd.DataFrame({"ecg": [1.0, 2.0]}), **attributes)
    with pytest.raises(EcgProcessingError, match="sampling rate"):
        pipeline.run(datapoint)


def test_ecg_processing_error_is_value_error():
    """Allow callers to catch invalid ECG input via ``except ValueError``."""
    assert issubclass(EcgProcessingError, ValueError)
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(compute_hrv=False)
    datapoint = SimpleNamespace(ecg=pd.DataFrame({"ecg": [1.0, 2.0]}), fs=0)
    with pytest.raises(ValueError, match="sampling rate"):
        pipeline.run(datapoint)


def test_metadata_failure_clears_previous_results():
    """Clear previously published results when rate validation fails."""
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(compute_hrv=False)
    pipeline.rpeaks_ = pd.DataFrame({"old": [1]})
    with pytest.raises(EcgProcessingError, match="sampling rate"):
        pipeline.run(SimpleNamespace(ecg=pd.DataFrame({"ecg": [1.0]}), fs=0))
    assert not hasattr(pipeline, "rpeaks_")


def test_real_biopac_datapoint_runs_with_ecg_stream_rate():
    """Process a real ECG recording with separate ECG and accelerometer rates."""
    path = Path(__file__).parent.parent / "test_data" / "pep" / "pep_test_ecg.csv"
    ecg = pd.read_csv(path, index_col=0, parse_dates=True)
    original = ecg.copy(deep=True)
    datapoint = BiopacDataset({"ecg": ecg, "acc": pd.DataFrame({"acc_x": [0.0]})}, {"ecg": 1000, "acc": 100})
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(compute_hrv=False)
    assert pipeline.safe_run(datapoint) is pipeline
    assert len(pipeline.rpeaks_) > 3
    assert not hasattr(pipeline.r_peak_algo, "points_")
    pd.testing.assert_frame_equal(datapoint.ecg, original, check_exact=True)

    canonical = EcgProcessingPipeline.get_default_biopsykit_pipeline(compute_hrv=False)
    canonical.safe_run(SimpleNamespace(ecg=original.copy(deep=True), sampling_rate_hz=1000))
    pd.testing.assert_frame_equal(pipeline.rpeaks_, canonical.rpeaks_, check_exact=True)


def test_too_few_r_peaks_error_is_not_rewrapped():
    """Propagate the original EcgProcessingError instead of re-wrapping it as a generic ValueError."""
    ecg = pd.DataFrame({"ecg": np.zeros(2000)}, index=pd.RangeIndex(2000))
    extractor = RPeakExtractionNeurokit(handle_missing_events="raise")
    with pytest.raises(EcgProcessingError) as exc_info:
        extractor.extract(ecg=ecg, sampling_rate_hz=1000)
    assert str(exc_info.value) == "Too few R peaks detected. Please check your ECG signal."
    assert exc_info.value.__cause__ is None
