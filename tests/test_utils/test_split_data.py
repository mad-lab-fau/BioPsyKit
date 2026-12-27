import numpy as np
import pandas as pd
import pytest

from biopsykit.utils.data_processing import split_data


@pytest.mark.parametrize(
    "time_intervals",
    [
        pd.Series(["09:10", "09:20", "09:30"], index=["A", "B", "End"]),
        pd.DataFrame([["09:10", "09:20", "09:30"]], columns=["A", "B", "End"]),
        # format of load_time_log(continuous_time=False)
        pd.Series(
            ["09:10", "09:20", "09:20", "09:30"],
            index=pd.MultiIndex(levels=[["A", "B"], ["start", "end"]], codes=[[0, 0, 1, 1], [0, 1, 0, 1]]),
        ),
        {"A": ("09:10", "09:20"), "B": ("09:20", "09:30")},
    ],
    ids=["series", "dataframe", "series_start_end", "dict"],
)
def test_split_data_include_start(time_intervals):
    index = pd.date_range("2020-01-01 09:00", periods=61, freq="1min", tz="Europe/Berlin")
    data = pd.DataFrame({"value": np.arange(61)}, index=index)
    original = time_intervals.copy()

    result = split_data(data, time_intervals, include_start=True)

    assert list(result) == ["Start", "A", "B"]
    for name, (first, last) in {"Start": (0, 10), "A": (10, 20), "B": (20, 30)}.items():
        pd.testing.assert_frame_equal(result[name], data.iloc[first : last + 1])
    assert list(time_intervals.keys()) == list(original.keys())


PHASES = {"A": ("09:10", "09:20"), "B": ("09:25", "09:35")}


@pytest.mark.parametrize("phases", [PHASES, dict(reversed(PHASES.items()))], ids=["ordered", "reversed"])
@pytest.mark.parametrize(
    ("first", "last", "expected"),
    [
        ("09:00", "10:00", {"Start": ("09:00", "09:10"), **PHASES}),
        ("09:10", "10:00", PHASES),
        ("09:15", "10:00", {**PHASES, "A": ("09:15", "09:20")}),
        ("09:22", "10:00", {"Start": ("09:22", "09:25"), "B": PHASES["B"]}),
        ("08:00", "09:00", {"Start": ("08:00", "09:00")}),
        ("09:21", "09:24", {}),
        ("10:00", "11:00", {}),
    ],
    ids=["before", "at_start", "within_phase", "between_phases", "only_before", "only_between", "only_after"],
)
def test_split_data_include_start_recording_time(phases, first, last, expected):
    index = pd.date_range(f"2020-01-01 {first}", f"2020-01-01 {last}", freq="1min")
    data = pd.DataFrame({"value": np.arange(len(index))}, index=index)

    result = split_data(data, phases, include_start=True)

    assert list(result) == [name for name in ("Start", *phases) if name in expected]
    for name, start_end in expected.items():
        pd.testing.assert_frame_equal(result[name], data.between_time(*start_end))


@pytest.mark.parametrize("recording_end", ["2020-01-02 00:05", "2020-01-02 01:00", "2020-01-03 01:00"])
def test_split_data_include_start_over_midnight(recording_end):
    index = pd.date_range("2020-01-01 23:00", recording_end, freq="1min")
    data = pd.DataFrame({"value": np.arange(len(index))}, index=index)

    result = split_data(data, {"A": ("00:10", "00:20"), "B": ("00:20", "00:30")}, include_start=True)

    pd.testing.assert_frame_equal(result["Start"], data[:"2020-01-02 00:10"])


def test_split_data_include_start_between_samples():
    index = pd.date_range("2020-01-01 09:00", periods=61, freq="1min")
    data = pd.DataFrame({"value": np.arange(61)}, index=index)

    result = split_data(data, {"A": ("09:10:30", "09:20")}, include_start=True)

    pd.testing.assert_frame_equal(result["Start"], data[:"2020-01-01 09:10"])
    pd.testing.assert_frame_equal(result["A"], data["2020-01-01 09:11":"2020-01-01 09:20"])
