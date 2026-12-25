"""Tests of the CFT protocol methods: same input format, intervals, and features as ``CftFeatureExtraction``."""

import warnings

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import biopsykit as bp  # noqa: E402
from biopsykit.protocols import CFT, CftFeatureExtraction  # noqa: E402
from biopsykit.protocols.cft import heart_rate_to_heartbeats  # noqa: E402
from biopsykit.utils.exceptions import FeatureComputationError  # noqa: E402

STRUCTURE = {"Baseline": 2, "CFT": 4, "Recovery": 2}
# Baseline: [0, 2) s -> 100, 100. CFT: [2, 6) s -> 90, 80, 70, 60. t = 6 and 7 s are recovery.
RATES = [100.0, 100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 40.0]
ORIGINS = [
    pytest.param(pd.Timestamp("2026-01-01 12:00:00"), id="datetime"),
    pytest.param(pd.Timestamp("2026-01-01 12:00:00", tz="Europe/Berlin"), id="datetime_tz"),
    pytest.param(pd.Timestamp("2026-01-01 23:59:58"), id="cross_midnight"),
    pytest.param(pd.Timedelta(seconds=5), id="timedelta"),
]
ALG_KEYS = {"onset_time": "onset", "peak_brady_time": "peak_brady"}


def _protocol():
    return CFT(structure=dict(STRUCTURE))


def _heartbeats(rates=RATES, times=None, origin=pd.Timestamp("2026-01-01 12:00:00")):
    times = range(len(rates)) if times is None else times
    return pd.DataFrame({"r_peak_time": origin + pd.to_timedelta(times, unit="s"), "heart_rate_bpm": rates})


def _series(heartbeats):
    return heartbeats.set_index("r_peak_time")[["heart_rate_bpm"]]


def _algorithm_features(heartbeats):
    algorithm = CftFeatureExtraction(
        group_level="recording", duration_baseline_sec=2, duration_cft_sec=4, error_handling="raise"
    )
    out = algorithm.extract(heartbeats.assign(recording="a")).output_.iloc[0]
    return out.rename(index=ALG_KEYS)


@pytest.mark.parametrize("origin", ORIGINS)
def test_protocol_and_algorithm_give_identical_features_for_the_same_data(origin):
    """Same recording, same phases: every feature of both APIs is identical (heartbeat schema and indexed HR)."""
    heartbeats = _heartbeats(origin=origin)
    expected = _algorithm_features(heartbeats)

    for data in (heartbeats, _series(heartbeats)):
        result = pd.Series(_protocol().compute_cft_parameter(data, return_dict=True))
        assert list(result.index) == list(expected.index)
        pd.testing.assert_series_equal(result, expected, check_names=False, check_dtype=False)

    assert result["baseline_hr"] == pytest.approx(100.0)
    assert result["mean_hr_bpm"] == pytest.approx(75.0)
    assert result["peak_brady_bpm"] == pytest.approx(-40.0)
    assert result["peak_brady_latency"] == pytest.approx(3.0)
    assert result["onset_latency"] == pytest.approx(2.0)


def test_protocol_returns_dataframe_with_index():
    result = _protocol().compute_cft_parameter(_heartbeats(), index="S1")
    assert result.index.tolist() == ["S1"]
    assert result.loc["S1", "baseline_hr"] == pytest.approx(100.0)


def test_individual_methods_match_compute_cft_parameter():
    data = _heartbeats()
    cft = _protocol()
    full = cft.compute_cft_parameter(data, return_dict=True)
    for method in (cft.onset, cft.peak_bradycardia, cft.mean_bradycardia, cft.poly_fit):
        for key, value in method(data).items():
            assert value == pytest.approx(full[key]) or value == full[key], key
    # pre-cut data with explicit baseline gives the same values if the interval starts at the first beat
    interval = cft.extract_cft_interval(data)
    brady = cft.mean_bradycardia(interval, is_cft_interval=True, compute_baseline=False, hr_baseline=100.0)
    assert brady["mean_hr_bpm"] == pytest.approx(75.0)


def test_baseline_and_cft_interval_are_half_open_at_exact_boundaries():
    """A beat exactly at cft_start belongs to the CFT interval, a beat exactly at the CFT end is excluded."""
    # t = 2 s (baseline end / CFT start) has a very low rate, t = 6 s (CFT end) a very high one.
    rates = [100.0, 100.0, 10.0, 80.0, 70.0, 60.0, 1000.0, 40.0]
    data = _heartbeats(rates)
    cft = _protocol()

    assert cft.baseline_hr(data) == pytest.approx(100.0)  # base: 70.0 (mean of 100, 100, 10)
    interval = cft.extract_cft_interval(data)
    assert interval["heart_rate_bpm"].tolist() == [10.0, 80.0, 70.0, 60.0]  # base: ends with 1000.0
    assert cft.mean_bradycardia(data)["mean_hr_bpm"] == pytest.approx(55.0)
    assert cft.peak_bradycardia(data)["peak_brady_latency"] == pytest.approx(0.0)
    assert np.isnan(cft.peak_bradycardia(data)["peak_brady_slope"])


def test_beats_between_samples_use_configured_start_as_time_zero():
    """Latency and polynomial time zero are relative to cft_start, as in the algorithm (not to the first beat)."""
    times = [0, 1, 2.5, 3.5, 4.5, 5.5, 6.5]
    heartbeats = _heartbeats([100.0, 100.0, 90.0, 80.0, 70.0, 60.0, 50.0], times=times)
    result = _protocol().compute_cft_parameter(heartbeats, return_dict=True)
    expected = _algorithm_features(heartbeats)

    assert result["peak_brady_latency"] == pytest.approx(3.5)  # base: 3.0 (relative to the first CFT beat)
    for key in ("poly_fit_a0", "poly_fit_a1", "poly_fit_a2"):
        assert result[key] == pytest.approx(expected[key])


def test_cross_midnight_and_multi_day_recordings_select_by_absolute_time():
    cft = _protocol()
    # cross midnight (23:59:58 -> 00:00:05): CFT interval = 00:00:00 .. 00:00:03
    data = _heartbeats(origin=pd.Timestamp("2026-01-01 23:59:58"))
    interval = cft.extract_cft_interval(data)
    assert interval["r_peak_time"].dt.strftime("%d %H:%M:%S").tolist() == [
        "02 00:00:00",
        "02 00:00:01",
        "02 00:00:02",
        "02 00:00:03",
    ]
    assert cft.baseline_hr(data) == pytest.approx(100.0)

    # two days: the same time of day on the next day must not be selected (base selected 8 instead of 4 rows)
    times = [0, 1, 2, 3, 4, 5, 86400 + 2, 86400 + 3, 86400 + 4, 86400 + 5]
    rates = [100.0, 100.0, 90.0, 80.0, 70.0, 60.0, 1.0, 1.0, 1.0, 1.0]
    data = _heartbeats(rates, times=times)
    assert cft.extract_cft_interval(data)["heart_rate_bpm"].tolist() == [90.0, 80.0, 70.0, 60.0]
    assert cft.baseline_hr(data) == pytest.approx(100.0)
    assert cft.mean_bradycardia(data)["mean_hr_bpm"] == pytest.approx(75.0)


def test_numeric_seconds_index_is_supported_by_all_methods():
    cft = _protocol()
    heartbeats = _heartbeats(origin=pd.Timedelta(0))
    numeric = pd.DataFrame({"heart_rate_bpm": RATES}, index=pd.Index(np.arange(8.0), name="time"))

    result = cft.compute_cft_parameter(numeric, return_dict=True)
    expected = _algorithm_features(heartbeats)
    assert result["onset"] == pytest.approx(4.0)  # seconds in the time domain of the input
    assert result["peak_brady"] == pytest.approx(5.0)
    for key in expected.index:
        if key in ("onset", "peak_brady"):
            continue
        assert result[key] == pytest.approx(expected[key]), key
    assert cft.extract_cft_interval(numeric).index.tolist() == [2.0, 3.0, 4.0, 5.0]
    assert cft.baseline_hr(numeric) == pytest.approx(100.0)
    assert cft.poly_fit(numeric)["poly_fit_a0"] == pytest.approx(expected["poly_fit_a0"])


def test_heart_rate_to_heartbeats_conversion():
    index = pd.date_range("2026-01-01 12:00", periods=3, freq="1s", tz="Europe/Berlin", name="time")
    series = pd.DataFrame({"heart_rate_bpm": [60.0, 62.0, 61.0]}, index=index)
    out = heart_rate_to_heartbeats(series)
    assert out.index.name == "heartbeat_id"
    assert out.columns.tolist() == ["r_peak_time", "heart_rate_bpm"]
    assert out["r_peak_time"].tolist() == list(index)
    assert out["r_peak_time"].dt.tz == index.tz

    seconds = heart_rate_to_heartbeats(pd.DataFrame({"heart_rate_bpm": [60.0, 62.0]}, index=[0.5, 1.5]))
    assert seconds["r_peak_time"].tolist() == [pd.Timedelta(seconds=0.5), pd.Timedelta(seconds=1.5)]

    # a single column with a different name is the heart rate; heartbeat data are returned validated
    renamed = heart_rate_to_heartbeats(series.rename(columns={"heart_rate_bpm": "hr"}))
    assert renamed["heart_rate_bpm"].tolist() == [60.0, 62.0, 61.0]
    assert heart_rate_to_heartbeats(out).equals(out)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (pd.DataFrame({"heart_rate_bpm": [60.0, 61.0]}, index=pd.to_datetime(["2026-01-01", "NaT"])), "missing"),
        (pd.DataFrame({"heart_rate_bpm": [60.0, 61.0]}, index=[0.0, np.nan]), "finite"),
        (pd.DataFrame({"heart_rate_bpm": [60.0, 61.0]}, index=[0.0, np.inf]), "finite"),
        (pd.DataFrame({"heart_rate_bpm": [60.0, 61.0, 62.0]}, index=[0.0, 2.0, 1.0]), "strictly increasing"),
        (pd.DataFrame({"heart_rate_bpm": [60.0, 61.0]}, index=[1.0, 1.0]), "strictly increasing"),
        (pd.DataFrame({"heart_rate_bpm": [60.0, 61.0]}, index=["a", "b"]), "index of a heart rate series"),
        (pd.DataFrame({"a": [60.0], "b": [1.0]}, index=[0.0]), "heart_rate_bpm"),
        (pd.DataFrame({"r_peak_time": [0.0, 1.0], "heart_rate_bpm": [60.0, 61.0]}), "datetimes or timedeltas"),
        (pd.DataFrame({"r_peak_time": pd.to_datetime(["2026-01-01"])}), "heart_rate_bpm"),
    ],
)
def test_invalid_input_raises_value_error(data, message):
    with pytest.raises(ValueError, match=message):
        _protocol().baseline_hr(data)


def test_short_or_empty_data_raise_feature_computation_errors():
    cft = _protocol()
    with pytest.raises(FeatureComputationError, match="shorter than"):
        cft.baseline_hr(_heartbeats(RATES[:1], times=[0]))
    with pytest.raises(FeatureComputationError, match="No heartbeat data"):
        cft.baseline_hr(_heartbeats([], times=[]))


def test_no_onset_gives_nan_onset_features_like_the_algorithm():
    data = _heartbeats([100.0, 100.0, 120.0, 110.0, 130.0, 120.0, 100.0, 100.0])
    result = _protocol().compute_cft_parameter(data, return_dict=True)
    expected = _algorithm_features(data)
    assert np.isnan(result["onset_latency"])
    assert np.isnan(result["onset"])
    assert result["peak_brady_bpm"] == pytest.approx(expected["peak_brady_bpm"])


def test_zero_baseline_warns_and_uses_first_beat():
    cft = CFT(structure={"Baseline": 0, "CFT": 4})
    with pytest.warns(UserWarning, match="Baseline is 0"):
        assert cft.baseline_hr(_heartbeats()) == pytest.approx(100.0)


def test_compute_cft_parameter_on_example_data_matches_algorithm():
    hr = bp.example_data.get_mist_hr_example()["MIST3"]
    assert hr.index.is_monotonic_increasing
    structure = {"Baseline": 60, "CFT": 120, "Recovery": 60}
    result = pd.Series(CFT(structure=structure).compute_cft_parameter(hr, return_dict=True))
    algorithm = CftFeatureExtraction(
        group_level="recording", duration_baseline_sec=60, duration_cft_sec=120, error_handling="raise"
    )
    expected = algorithm.extract(heart_rate_to_heartbeats(hr).assign(recording="a")).output_.iloc[0]
    expected = expected.rename(index=ALG_KEYS)
    pd.testing.assert_series_equal(result, expected, check_names=False, check_dtype=False)


@pytest.mark.parametrize("plot_datetime_index", [False, True])
@pytest.mark.parametrize("kind", ["datetime", "heartbeats", "seconds"])
def test_cft_plot_accepts_all_input_formats(kind, plot_datetime_index):
    heartbeats = _heartbeats([100.0, 100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 40.0])
    data = {
        "datetime": _series(heartbeats),
        "heartbeats": heartbeats,
        "seconds": pd.DataFrame({"heart_rate_bpm": RATES}, index=np.arange(8.0)),
    }[kind]
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        fig, ax = _protocol().cft_plot(data, plot_datetime_index=plot_datetime_index)
    assert ax.lines
    plt.close(fig)
