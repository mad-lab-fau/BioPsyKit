"""R-peak extraction failures must respect policy and replace stale results."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tpcp import make_action_safe

from biopsykit.signals.ecg.event_extraction import RPeakExtractionNeurokit
from biopsykit.utils.exceptions import EcgProcessingError


def ecg_data(length=100):
    return pd.DataFrame(
        {"ecg": np.zeros(length)}, index=pd.timedelta_range("0s", periods=length, freq="10ms", name="time")
    )


@pytest.mark.parametrize("policy", ["warn", "ignore"])
@pytest.mark.parametrize("length", [0, 1, 100])
def test_backend_failure_returns_typed_empty_results(policy, length, monkeypatch):
    data = ecg_data(length)
    original = data.copy(deep=True)
    algo = RPeakExtractionNeurokit(handle_missing_events=policy)

    def fail(self, ecg, sampling_rate_hz):
        assert isinstance(ecg, pd.Series)
        raise ValueError("backend failure")

    monkeypatch.setattr(RPeakExtractionNeurokit, "_process_ecg", fail)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert make_action_safe(RPeakExtractionNeurokit.extract)(algo, ecg=data, sampling_rate_hz=100) is algo
    assert len(caught) == (1 if policy == "warn" else 0)
    assert algo.points_.empty
    assert algo.points_.index.name == "heartbeat_id"
    assert algo.points_.columns.tolist() == [
        "r_peak_time",
        "r_peak_sample",
        "rr_interval_ms",
        "r_peak_quality",
        "heart_rate_bpm",
    ]
    assert algo.points_.dtypes.astype(str).to_dict() == {
        "r_peak_time": str(data.index.dtype),
        "r_peak_sample": "int64",
        "rr_interval_ms": "float64",
        "r_peak_quality": "float64",
        "heart_rate_bpm": "float64",
    }
    assert algo.points_["r_peak_time"].dtype == data.index.dtype
    pd.testing.assert_index_equal(algo.ecg_processed_.index, data.index)
    assert algo.ecg_processed_.dtypes.astype(str).to_dict() == {
        "ecg": "Float64",
        "r_peak_indicator": "Int64",
        "ecg_quality": "Float64",
        "r_peak_outlier": "Int64",
        "heart_rate_bpm": "float64",
    }
    pd.testing.assert_series_equal(algo.ecg_processed_["ecg"], data["ecg"].astype("Float64"))
    np.testing.assert_array_equal(algo.ecg_processed_["r_peak_indicator"], np.zeros(length))
    np.testing.assert_array_equal(algo.ecg_processed_["r_peak_outlier"], np.zeros(length))
    assert algo.ecg_processed_["heart_rate_bpm"].isna().all()
    assert algo.ecg_processed_["ecg_quality"].isna().all()
    pd.testing.assert_frame_equal(data, original)


def test_raise_policy_keeps_backend_cause_and_clears_stale_results(monkeypatch):
    algo = RPeakExtractionNeurokit(handle_missing_events="raise")
    algo.points_ = pd.DataFrame({"old": [1]})
    algo.ecg_processed_ = pd.DataFrame({"old": [1]})

    def fail(*args, **kwargs):
        raise ValueError("backend failure")

    monkeypatch.setattr(RPeakExtractionNeurokit, "_process_ecg", fail)
    with pytest.raises(EcgProcessingError, match="backend failure") as error:
        algo.extract(ecg=ecg_data(), sampling_rate_hz=100)
    assert isinstance(error.value.__cause__, ValueError)
    assert not hasattr(algo, "points_")
    assert not hasattr(algo, "ecg_processed_")


@pytest.mark.parametrize("policy", ["warn", "ignore", "raise"])
@pytest.mark.parametrize("n_peaks", [0, 1, 2, 3])
def test_too_few_peaks_never_reach_quality_estimation(policy, n_peaks, monkeypatch):
    data = ecg_data()
    indicator = pd.DataFrame({"ECG_R_Peaks": np.zeros(len(data), dtype=int)})
    peaks = np.arange(n_peaks) * 10 + 5
    indicator.iloc[peaks, 0] = 1
    monkeypatch.setattr(
        "biopsykit.signals.ecg.event_extraction._r_peak_neurokit.nk.ecg_peaks",
        lambda *args, **kwargs: (indicator, {"ECG_R_Peaks": peaks}),
    )

    def fail_quality(*args, **kwargs):
        pytest.fail("Quality estimation requires enough R-peaks")

    monkeypatch.setattr("biopsykit.signals.ecg.event_extraction._r_peak_neurokit.nk.ecg_quality", fail_quality)
    algo = RPeakExtractionNeurokit(handle_missing_events=policy)
    if policy == "raise":
        with pytest.raises(EcgProcessingError, match="Too few R peaks"):
            algo.extract(ecg=data, sampling_rate_hz=100)
    elif policy == "warn":
        with pytest.warns(UserWarning, match="Too few R peaks"):
            algo.extract(ecg=data, sampling_rate_hz=100)
        assert algo.points_.empty
    else:
        with warnings.catch_warnings(record=True) as caught:
            algo.extract(ecg=data, sampling_rate_hz=100)
        assert not caught
        assert algo.points_.empty


@pytest.mark.parametrize(
    "index", [pd.RangeIndex(100), pd.date_range("2026-01-01", periods=100, freq="10ms", tz="Europe/Berlin")]
)
def test_failure_retains_input_time_coordinate_type(index, monkeypatch):
    data = ecg_data().set_axis(index)

    def fail(*args, **kwargs):
        raise ValueError("backend failure")

    monkeypatch.setattr(RPeakExtractionNeurokit, "_process_ecg", fail)
    algo = RPeakExtractionNeurokit(handle_missing_events="ignore").extract(ecg=data, sampling_rate_hz=100)
    assert algo.points_["r_peak_time"].dtype == index.dtype


def test_unexpected_backend_errors_are_not_suppressed(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("programming error")

    monkeypatch.setattr(RPeakExtractionNeurokit, "_process_ecg", fail)
    with pytest.raises(RuntimeError, match="programming error"):
        RPeakExtractionNeurokit(handle_missing_events="ignore").extract(ecg=ecg_data(), sampling_rate_hz=100)


def test_real_success_no_event_success_rerun():
    path = Path(__file__).parent.parent / "test_data" / "pep" / "pep_test_ecg.csv"
    data = pd.read_csv(path, index_col=0, parse_dates=True)
    algo = RPeakExtractionNeurokit(handle_missing_events="ignore")
    action = make_action_safe(RPeakExtractionNeurokit.extract)
    action(algo, ecg=data, sampling_rate_hz=1000)
    first = algo.points_.copy(deep=True)
    assert len(first) > 3
    action(algo, ecg=ecg_data(1000), sampling_rate_hz=1000)
    assert algo.points_.empty
    assert algo.ecg_processed_["heart_rate_bpm"].isna().all()
    action(algo, ecg=data, sampling_rate_hz=1000)
    pd.testing.assert_frame_equal(algo.points_, first)
