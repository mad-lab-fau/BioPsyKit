"""R-peak extraction failures must respect policy and replace stale results."""

import warnings
from pathlib import Path

import neurokit2 as nk
import numpy as np
import pandas as pd
import pytest
from tpcp import make_action_safe

from biopsykit.signals.ecg.event_extraction import RPeakExtractionNeurokit
from biopsykit.utils.exceptions import EcgProcessingError, InsufficientRPeaksError, InsufficientSignalDurationError


def ecg_data(length=100):
    return pd.DataFrame(
        {"ecg": np.zeros(length)}, index=pd.timedelta_range("0s", periods=length, freq="10ms", name="time")
    )


def mock_successful_backend(monkeypatch, data):
    peaks = np.array([5, 25, 55, 85])
    indicator = pd.DataFrame({"ECG_R_Peaks": np.zeros(len(data), dtype=int)})
    indicator.iloc[peaks, 0] = 1
    monkeypatch.setattr(nk, "ecg_peaks", lambda *args, **kwargs: (indicator, {"ECG_R_Peaks": peaks}))
    monkeypatch.setattr(nk, "ecg_quality", lambda *args, **kwargs: np.ones(len(data)))
    return RPeakExtractionNeurokit(handle_missing_events="raise").extract(ecg=data, sampling_rate_hz=100)


def assert_empty_results(algo, data, successful):
    pd.testing.assert_frame_equal(algo.points_, successful.points_.iloc[:0])
    pd.testing.assert_index_equal(algo.ecg_processed_.columns, successful.ecg_processed_.columns)
    pd.testing.assert_series_equal(algo.ecg_processed_.dtypes, successful.ecg_processed_.dtypes)
    pd.testing.assert_index_equal(algo.ecg_processed_.index, data.index)
    pd.testing.assert_series_equal(algo.ecg_processed_["ecg"], data["ecg"].astype("Float64"))
    np.testing.assert_array_equal(algo.ecg_processed_["r_peak_indicator"], np.zeros(len(data)))
    np.testing.assert_array_equal(algo.ecg_processed_["r_peak_outlier"], np.zeros(len(data)))
    assert algo.ecg_processed_["heart_rate_bpm"].isna().all()
    assert algo.ecg_processed_["ecg_quality"].isna().all()


@pytest.mark.parametrize("policy", ["warn", "ignore", "raise"])
def test_peak_detection_failure_raises_processing_error_in_every_mode(policy, monkeypatch):
    # re-pinned: warn/ignore used to swallow backend failures and return empty results
    data = ecg_data()
    original = data.copy(deep=True)
    mock_successful_backend(monkeypatch, data)
    algo = RPeakExtractionNeurokit(handle_missing_events=policy)

    def fail(ecg, *args, **kwargs):
        assert isinstance(ecg, pd.Series)
        raise ValueError("backend failure")

    monkeypatch.setattr(nk, "ecg_peaks", fail)
    with pytest.raises(EcgProcessingError, match="backend failure") as error:
        make_action_safe(RPeakExtractionNeurokit.extract)(algo, ecg=data, sampling_rate_hz=100)
    assert isinstance(error.value.__cause__, ValueError)
    assert not isinstance(error.value, InsufficientRPeaksError)
    assert not hasattr(algo, "points_")
    pd.testing.assert_frame_equal(data, original)


@pytest.mark.parametrize("policy", ["warn", "ignore", "raise"])
def test_quality_failure_keeps_peaks_with_nan_quality(policy, monkeypatch):
    # re-pinned: a failing quality estimation used to discard the detected peaks (empty result / error)
    data = ecg_data()
    successful = mock_successful_backend(monkeypatch, data)

    def fail(ecg, *args, **kwargs):
        assert isinstance(ecg, pd.Series)
        raise ValueError("quality failure")

    monkeypatch.setattr(nk, "ecg_quality", fail)
    algo = RPeakExtractionNeurokit(handle_missing_events=policy)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert make_action_safe(RPeakExtractionNeurokit.extract)(algo, ecg=data, sampling_rate_hz=100) is algo
    assert len(caught) == (0 if policy == "ignore" else 1)
    if caught:
        assert "quality failure" in str(caught[0].message)
    assert len(algo.points_) == 4
    np.testing.assert_array_equal(algo.points_["r_peak_sample"], successful.points_["r_peak_sample"])
    assert algo.points_["r_peak_quality"].isna().all()
    assert algo.ecg_processed_["ecg_quality"].isna().all()
    np.testing.assert_array_equal(
        algo.ecg_processed_["r_peak_indicator"], successful.ecg_processed_["r_peak_indicator"]
    )


@pytest.mark.parametrize("policy", ["warn", "ignore", "raise"])
@pytest.mark.parametrize("length", [0, 1, 99])
def test_short_signal_respects_policy(policy, length, monkeypatch):
    data = ecg_data(length)
    successful = mock_successful_backend(monkeypatch, ecg_data())

    def fail(*args, **kwargs):
        pytest.fail("Short ECG must be rejected before peak detection")

    monkeypatch.setattr(nk, "ecg_peaks", fail)
    algo = RPeakExtractionNeurokit(handle_missing_events=policy)
    if policy == "raise":
        # re-pinned: EcgProcessingError("at least two samples") -> InsufficientSignalDurationError
        with pytest.raises(InsufficientSignalDurationError, match="at least 1 s") as error:
            algo.extract(ecg=data, sampling_rate_hz=100)
        assert not isinstance(error.value, EcgProcessingError)
    else:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            algo.extract(ecg=data, sampling_rate_hz=100)
        assert len(caught) == (1 if policy == "warn" else 0)
        assert_empty_results(algo, data, successful)


def test_raise_policy_keeps_backend_cause_and_clears_stale_results(monkeypatch):
    algo = mock_successful_backend(monkeypatch, ecg_data())

    def fail(*args, **kwargs):
        raise ValueError("backend failure")

    monkeypatch.setattr(nk, "ecg_peaks", fail)
    with pytest.raises(EcgProcessingError, match="backend failure") as error:
        algo.extract(ecg=ecg_data(), sampling_rate_hz=100)
    assert isinstance(error.value.__cause__, ValueError)
    assert not hasattr(algo, "points_")
    assert not hasattr(algo, "ecg_processed_")


@pytest.mark.parametrize("policy", ["warn", "ignore", "raise"])
@pytest.mark.parametrize("n_peaks", [0, 1, 2, 3])
def test_too_few_peaks_never_reach_quality_estimation(policy, n_peaks, monkeypatch):
    data = ecg_data()
    successful = mock_successful_backend(monkeypatch, data)
    indicator = pd.DataFrame({"ECG_R_Peaks": np.zeros(len(data), dtype=int)})
    peaks = np.arange(n_peaks) * 10 + 5
    indicator.iloc[peaks, 0] = 1
    monkeypatch.setattr(nk, "ecg_peaks", lambda *args, **kwargs: (indicator, {"ECG_R_Peaks": peaks}))

    def fail_quality(*args, **kwargs):
        pytest.fail("Quality estimation requires enough R-peaks")

    monkeypatch.setattr(nk, "ecg_quality", fail_quality)
    algo = RPeakExtractionNeurokit(handle_missing_events=policy)
    if policy == "raise":
        # re-pinned: plain EcgProcessingError (cause ValueError) -> InsufficientRPeaksError (an EcgProcessingError)
        with pytest.raises(InsufficientRPeaksError, match="Too few R peaks"):
            algo.extract(ecg=data, sampling_rate_hz=100)
    else:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            algo.extract(ecg=data, sampling_rate_hz=100)
        assert len(caught) == (1 if policy == "warn" else 0)
        if caught:
            assert "Too few R peaks" in str(caught[0].message)
        assert_empty_results(algo, data, successful)


@pytest.mark.parametrize(
    "index", [pd.RangeIndex(100), pd.date_range("2026-01-01", periods=100, freq="10ms", tz="Europe/Berlin")]
)
def test_failure_retains_input_time_coordinate_type(index, monkeypatch):
    successful = mock_successful_backend(monkeypatch, ecg_data().set_axis(index))
    data = ecg_data(50).set_axis(index[:50])
    algo = RPeakExtractionNeurokit(handle_missing_events="ignore").extract(ecg=data, sampling_rate_hz=100)
    assert_empty_results(algo, data, successful)


def test_short_signal_with_multiindex_returns_empty_results():
    index = pd.MultiIndex.from_tuples([("recording", pd.Timedelta(0))], names=["recording_id", "time"])
    data = ecg_data(1).set_axis(index)
    algo = RPeakExtractionNeurokit(handle_missing_events="ignore").extract(ecg=data, sampling_rate_hz=100)
    assert algo.points_.empty
    assert algo.points_.index.name == "heartbeat_id"
    assert algo.points_["r_peak_time"].dtype == index.dtype
    pd.testing.assert_index_equal(algo.ecg_processed_.index, data.index)
    assert algo.ecg_processed_["r_peak_indicator"].eq(0).all()
    assert algo.ecg_processed_["heart_rate_bpm"].isna().all()


@pytest.mark.parametrize("policy", ["warn", "ignore", "raise"])
def test_multicolumn_input_preserves_value_error(policy):
    data = ecg_data().assign(other=0.0)
    with pytest.raises(ValueError, match="Dataframe must have only one column"):
        RPeakExtractionNeurokit(handle_missing_events=policy).extract(ecg=data, sampling_rate_hz=100)


def test_unexpected_backend_errors_are_not_suppressed(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("programming error")

    monkeypatch.setattr(nk, "ecg_peaks", fail)
    # re-pinned: raw RuntimeError -> EcgProcessingError raised from it
    with pytest.raises(EcgProcessingError, match="programming error") as error:
        RPeakExtractionNeurokit(handle_missing_events="ignore").extract(ecg=ecg_data(), sampling_rate_hz=100)
    assert isinstance(error.value.__cause__, RuntimeError)


def test_real_success_no_event_success_rerun():
    path = Path(__file__).parent.parent / "test_data" / "pep" / "pep_test_ecg.csv"
    data = pd.read_csv(path, index_col=0, parse_dates=True)
    algo = RPeakExtractionNeurokit(handle_missing_events="ignore")
    action = make_action_safe(RPeakExtractionNeurokit.extract)
    action(algo, ecg=data, sampling_rate_hz=1000)
    first = algo.points_.copy(deep=True)
    first_ecg = algo.ecg_processed_.copy(deep=True)
    np.testing.assert_array_equal(
        first["r_peak_sample"],
        [479, 1063, 1679, 2351, 3052, 3741, 4406, 5075, 5763, 6480, 7193, 7881, 8489, 9069, 9620],
    )
    np.testing.assert_allclose(
        first["heart_rate_bpm"].iloc[[0, 5, 10, 14]], [102.739726, 90.225564, 87.209302, 91.893666]
    )
    np.testing.assert_allclose(
        first_ecg["heart_rate_bpm"].iloc[[0, 1000, 2500, 5000, -1]],
        [102.739726, 98.142492, 85.526802, 87.575157, 91.893666],
    )
    flat = data.iloc[:1000].assign(ecg=0.0)
    action(algo, ecg=flat, sampling_rate_hz=1000)
    pd.testing.assert_frame_equal(algo.points_, first.iloc[:0])
    pd.testing.assert_series_equal(algo.ecg_processed_.dtypes, first_ecg.dtypes)
    assert algo.ecg_processed_["heart_rate_bpm"].isna().all()
    action(algo, ecg=data, sampling_rate_hz=1000)
    pd.testing.assert_frame_equal(algo.points_, first)
    pd.testing.assert_frame_equal(algo.ecg_processed_, first_ecg)
