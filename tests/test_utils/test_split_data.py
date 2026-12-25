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


@pytest.mark.parametrize(
    ("recording_start", "expected"),
    [
        ("09:15", {"A": ("09:15", "09:20"), "B": ("09:25", "09:35")}),
        ("09:22", {"Start": ("09:22", "09:25"), "B": ("09:25", "09:35")}),
    ],
    ids=["within_phase", "between_phases"],
)
def test_split_data_include_start_late_recording(recording_start, expected):
    index = pd.date_range(f"2020-01-01 {recording_start}", "2020-01-01 10:00", freq="1min")
    data = pd.DataFrame({"value": np.arange(len(index))}, index=index)

    result = split_data(data, {"A": ("09:10", "09:20"), "B": ("09:25", "09:35")}, include_start=True)

    assert list(result) == list(expected)
    for name, (first, last) in expected.items():
        pd.testing.assert_frame_equal(result[name], data.between_time(first, last))
