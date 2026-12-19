"""Datapoint metadata must resolve unambiguously before processing starts."""

from pathlib import Path
from types import SimpleNamespace
from typing import get_type_hints

import numpy as np
import pandas as pd
import pytest

from biopsykit.io.biopac import BiopacDataset
from biopsykit.signals.ecg import EcgDatapoint, EcgProcessingPipeline
from biopsykit.utils.exceptions import EcgProcessingError

ALIASES = ["sampling_rate_hz", "sampling_rate_hz_ecg", "sampling_rate_ecg", "fs", "sampling_rate"]


def test_public_datapoint_contract():
    """Expose the structural recording contract on the public pipeline API."""
    assert get_type_hints(EcgDatapoint) == {"ecg": pd.DataFrame, "sampling_rate_hz": float}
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
        {"sampling_rate_hz_ecg": np.float64(1000), "sampling_rate_hz_acc": 100},
    ],
)
def test_unset_aliases_and_other_stream_rates_do_not_mask_ecg(attributes):
    """Ignore unset aliases and unrelated stream rates."""
    assert EcgProcessingPipeline._get_sampling_rate(SimpleNamespace(**attributes)) == 1000


@pytest.mark.parametrize(
    "attributes",
    [
        {},
        {"fs": None},
        {"fs": 0},
        {"sampling_rate_hz": -1},
        {"fs": np.nan},
        {"fs": np.inf},
        {"fs": True},
        {"fs": np.bool_(True)},
        {"fs": "1000"},
        {"fs": [1000]},
        {"fs": 500, "sampling_rate_hz": 1000},
        {"sampling_rate_hz_ecg": 500, "sampling_rate_hz": 1000},
        {"fs": 0, "sampling_rate_hz": 1000},
    ],
)
def test_invalid_or_conflicting_rates_are_rejected(attributes):
    """Reject ambiguous or invalid rates before any algorithm is executed."""
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(compute_hrv=False)
    datapoint = SimpleNamespace(ecg=pd.DataFrame({"ecg": [1.0, 2.0]}), **attributes)
    with pytest.raises(EcgProcessingError, match="sampling rate"):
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
    datapoint = BiopacDataset({"ecg": ecg, "acc": pd.DataFrame({"acc_x": [0.0]})}, {"ecg": 1000, "acc": 100})
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(compute_hrv=False)
    assert pipeline.safe_run(datapoint) is pipeline
    assert len(pipeline.rpeaks_) > 3
    assert not hasattr(pipeline.r_peak_algo, "points_")
    pd.testing.assert_frame_equal(datapoint.ecg, ecg)
