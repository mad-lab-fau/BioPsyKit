"""Tests for the time-based splitting of data into subphases (GitHub issue #129)."""

import numpy as np
import pandas as pd
import pytest

from biopsykit.utils.data_processing import (
    get_subphase_durations,
    resample_sec,
    split_dataframe_into_subphases,
    split_dict_into_subphases,
)

START = pd.Timestamp("2020-01-01 10:00:00")


def _datetime_df(offsets_sec, values=None):
    index = pd.DatetimeIndex([START + pd.Timedelta(seconds=float(s)) for s in offsets_sec], name="time")
    values = np.arange(len(index), dtype=float) if values is None else values
    return pd.DataFrame({"heart_rate_bpm": values}, index=index)


def _offsets(df):
    return list(((df.index - START).total_seconds()).astype(float))


def test_per_beat_open_ended_keeps_all_trailing_beats():
    # 100 beats 1.2 s apart (118.8 s): the old row count (100) cut the last subphase at 100 s
    df = _datetime_df(np.arange(100) * 1.2)
    split = split_dict_into_subphases({"S": df}, {"A": 60, "B": 0})["S"]
    assert len(split["B"]) == int((df.index >= START + pd.Timedelta(seconds=60)).sum()) == 50
    assert split["B"].index[-1] == df.index[-1]
    assert split["B"].index[0] == START + pd.Timedelta(seconds=60)  # boundary beat only in B
    assert len(split["A"]) + len(split["B"]) == 100


def test_one_hz_datetime_unchanged():
    df = _datetime_df(np.arange(100))
    split = split_dict_into_subphases({"S": df}, {"A": 20, "B": 30, "C": 0})["S"]
    # boundary samples (20 s, 50 s) belong only to the later subphase
    assert _offsets(split["A"]) == list(np.arange(0, 20))
    assert _offsets(split["B"]) == list(np.arange(20, 50))
    assert _offsets(split["C"]) == list(np.arange(50, 100))


def test_high_rate_data():
    df = _datetime_df(np.arange(0, 100, 0.01))  # 100 Hz, 10000 rows
    split = split_dict_into_subphases({"S": df}, {"A": 30, "B": 0})["S"]
    assert len(split["A"]) == 3000
    assert len(split["B"]) == 10000 - 3000
    assert split["B"].index[-1] == df.index[-1]


def test_tuple_subphases_by_time_not_rows():
    df = _datetime_df(np.arange(0, 100, 2.0))  # 0.5 Hz
    split = split_dict_into_subphases({"S": df}, {"A": (0, 10), "B": (20, 40)})["S"]
    assert _offsets(split["A"]) == [0, 2, 4, 6, 8]  # [0, 10)
    assert _offsets(split["B"]) == [20, 22, 24, 26, 28, 30, 32, 34, 36, 38]  # [20, 40)


def test_resample_sec_starts_at_zero_and_does_not_extrapolate():
    df = _datetime_df(
        np.arange(0, 100, 1.2), values=np.arange(0, 100, 1.2) * 2
    )  # value = 2 * seconds, last beat 99.6 s
    resampled = resample_sec(df)
    assert resampled.index.name == "time"
    assert list(resampled.index) == list(np.arange(0.0, 100.0))  # 0 ... ceil(99.6) - 1 = 99 s
    assert resampled["heart_rate_bpm"].iloc[0] == df["heart_rate_bpm"].iloc[0]  # the first value of the data
    np.testing.assert_allclose(resampled["heart_rate_bpm"].to_numpy(), 2 * resampled.index.to_numpy())
    # the last sample (99 s) lies inside the data (99.6 s): no extrapolation
    assert resampled.index[-1] < (df.index[-1] - df.index[0]).total_seconds()


def test_resampled_numeric_seconds_index_is_half_open():
    df = resample_sec(_datetime_df(np.arange(0, 100, 1.2)))  # float index 0..99 seconds since phase start
    assert df.index[0] == 0
    split = split_dict_into_subphases({"S": df}, {"A": 20, "B": 30, "C": 0})["S"]
    # a subphase of d seconds has d samples
    assert list(split["A"].index) == list(np.arange(0, 20))
    assert list(split["B"].index) == list(np.arange(20, 50))  # boundary 20 s only in B
    assert list(split["C"].index) == list(np.arange(50, df.index[-1] + 1))  # open end includes the last sample
    pd.testing.assert_frame_equal(split["A"], df.iloc[0:20])
    pd.testing.assert_frame_equal(split["B"], df.iloc[20:50])
    pd.testing.assert_frame_equal(split["C"], df.iloc[50:])


def test_durations_and_tuples_give_the_same_result_including_the_end():
    """The same intervals are the same subphases in both notations; the sample exactly at the end is excluded."""
    df = pd.DataFrame({"x": np.arange(61.0)}, index=pd.Index(np.arange(61.0), name="time"))
    durations = split_dict_into_subphases({"S": df}, {"A": 20, "B": 40})["S"]
    tuples = split_dict_into_subphases({"S": df}, {"A": (0, 20), "B": (20, 60)})["S"]
    for name in ("A", "B"):
        pd.testing.assert_frame_equal(durations[name], tuples[name])
    assert list(durations["B"].index) == list(np.arange(20.0, 60))  # 60 s is not part of B
    # open-ended last subphase keeps everything until the end of the data
    assert split_dict_into_subphases({"S": df}, {"A": 20, "B": 0})["S"]["B"].index[-1] == 60


def test_numeric_index_starting_at_zero_keeps_time_zero():
    df = pd.DataFrame({"x": range(100)}, index=pd.Index(np.arange(100.0), name="time"))
    split = split_dict_into_subphases({"S": df}, {"A": 20, "B": 0})["S"]
    assert list(split["A"].index) == list(np.arange(0, 20))  # [0, 20): time 0 is included, 20 s is in B
    assert list(split["B"].index) == list(np.arange(20, 100))
    # 0-based 1 Hz data are split like iloc[start:end]
    pd.testing.assert_frame_equal(split["A"], df.iloc[0:20])


def test_numeric_non_1hz_index():
    df = pd.DataFrame({"x": range(100)}, index=pd.Index(np.arange(100) * 0.5, name="time"))  # 2 Hz
    split = split_dict_into_subphases({"S": df}, {"A": 10, "B": 0})["S"]
    assert len(split["A"]) == 20
    assert split["B"].index[0] == 10.0
    assert split["B"].index[-1] == 49.5


@pytest.mark.parametrize(
    "index",
    [
        pd.RangeIndex(10),
        pd.Index(list("abcdefghij")),
        pd.Index(["x"] * 10),
        pd.Index(range(10, 20)),
        pd.Index(np.arange(10, dtype="int64")),
    ],
)
def test_no_time_index_raises(index):
    df = pd.DataFrame({"x": range(10)}, index=index)
    with pytest.raises(ValueError, match="time information"):
        split_dict_into_subphases({"S": df}, {"A": 5, "B": 0})
    with pytest.raises(ValueError, match="time information"):
        get_subphase_durations(df, {"A": 5, "B": 0})


def test_get_subphase_durations_no_row_counts():
    df = _datetime_df(np.arange(100) * 1.2)  # 100 rows, 118.8 s
    assert get_subphase_durations(df, {"A": 60, "B": 0}) == [(0, 60), (60, pytest.approx(118.8))]
    assert get_subphase_durations(df, {"A": 60, "B": 30}) == [(0, 60), (60, 90)]
    assert get_subphase_durations(df, {"A": (0, 10), "B": (20, 30)}) == [(0, 10), (20, 30)]
    numeric = pd.DataFrame({"x": range(5)}, index=pd.Index([1.0, 2.0, 3.0, 4.0, 200.0], name="time"))
    assert get_subphase_durations(numeric, {"A": 60, "B": 0}) == [(0, 60), (60, 200.0)]
    # a fixed-duration call does not need time information
    no_time = pd.DataFrame({"x": range(5)})
    assert get_subphase_durations(no_time, {"A": 60, "B": 30}) == [(0, 60), (60, 90)]


def test_nan_values_stay_in_subphase():
    df = _datetime_df(np.arange(100), values=np.full(100, np.nan))
    split = split_dict_into_subphases({"S": df}, {"A": 50, "B": 0})["S"]
    assert len(split["A"]) == 50
    assert len(split["B"]) == 50
    assert split["A"]["heart_rate_bpm"].isna().all()


def test_nat_interior_neighbouring_subphases_empty():
    df = _datetime_df(np.arange(0, 100, 5.0))
    idx = df.index.to_series().reset_index(drop=True)
    idx.iloc[4] = pd.NaT  # 20 s, inside subphase A (0-30); B = 30-60, C = 60-end unaffected
    df.index = pd.DatetimeIndex(idx, name="time")
    split = split_dict_into_subphases({"S": df}, {"A": 30, "B": 30, "C": 0})["S"]
    assert len(split["A"]) == 0
    assert _offsets(split["B"]) == list(np.arange(30, 60, 5.0))
    assert _offsets(split["C"]) == list(np.arange(60, 100, 5.0))


def test_nat_on_boundary_affects_both_adjacent_subphases():
    # a missing time cannot be assigned with certainty: both neighbours (here A and B) are NaN
    df = _datetime_df(np.arange(0, 100, 5.0))
    idx = df.index.to_series().reset_index(drop=True)
    idx.iloc[6] = pd.NaT  # 30 s: exactly between A and B
    df.index = pd.DatetimeIndex(idx, name="time")
    split = split_dict_into_subphases({"S": df}, {"A": 30, "B": 30, "C": 0})["S"]
    assert len(split["A"]) == 0
    assert len(split["B"]) == 0
    assert len(split["C"]) > 0


def test_nat_first_sample_all_subphases_empty_and_others_unaffected():
    df = _datetime_df(np.arange(0, 100, 5.0))
    idx = df.index.to_series().reset_index(drop=True)
    idx.iloc[0] = pd.NaT
    broken = pd.DataFrame({"x": range(len(df))}, index=pd.DatetimeIndex(idx, name="time"))
    good = _datetime_df(np.arange(0, 100, 5.0))
    split = split_dict_into_subphases({"broken": broken, "good": good}, {"A": 30, "B": 0})
    assert all(len(v) == 0 for v in split["broken"].values())
    assert len(split["good"]["A"]) == 6
    assert len(split["good"]["B"]) == 14


def test_numeric_nan_time_neighbours_empty():
    index = pd.Index([1.0, 2.0, np.nan, 4.0, 50.0, 61.0], name="time")
    df = pd.DataFrame({"x": range(6)}, index=index)
    split = split_dict_into_subphases({"S": df}, {"A": 10, "B": 0})["S"]
    assert len(split["A"]) == 0
    assert list(split["B"].index) == [50.0, 61.0]


@pytest.mark.parametrize("offsets", [[0, 1, 1, 2], [0, 2, 1, 3]])
def test_non_increasing_times_raise(offsets):
    with pytest.raises(ValueError, match="strictly increasing"):
        split_dict_into_subphases({"S": _datetime_df(offsets)}, {"A": 5, "B": 0})
    numeric = pd.DataFrame({"x": range(4)}, index=pd.Index(offsets, dtype=float, name="time"))
    with pytest.raises(ValueError, match="strictly increasing"):
        split_dict_into_subphases({"S": numeric}, {"A": 5, "B": 0})


def test_time_column_and_empty_data():
    df = _datetime_df(np.arange(10)).reset_index().rename(columns={"time": "t"})
    split = split_dataframe_into_subphases(df, {"A": 5, "B": 0}, time_column="t")
    assert list(split["A"]["t"].dt.second) == [0, 1, 2, 3, 4]
    assert len(split["B"]) == 5
    assert split["A"].index.tolist() == [0, 1, 2, 3, 4]  # original index kept
    with pytest.raises(ValueError, match="time column"):
        split_dataframe_into_subphases(df, {"A": 5}, time_column="missing")
    empty = split_dataframe_into_subphases(df.iloc[0:0], {"A": 5, "B": 0}, time_column="t")
    assert all(len(v) == 0 for v in empty.values())


def test_nested_dict():
    df = _datetime_df(np.arange(100))
    split = split_dict_into_subphases({"Vp": {"Phase": df}}, {"A": 50, "B": 0})
    assert len(split["Vp"]["Phase"]["A"]) == 50


def test_example_data_compute_hr_results_pinned():
    """Pin ``compute_hr_results`` with subphases on example data (resampled to 1 Hz => numeric seconds index).

    ``resample_sec`` starts at 0 s and subphases are ``[start, end)`` (issue #131); before (samples at 1 ... N s,
    ``(start, end]``) the values were 82.388, 88.854, 82.598, and 91.798 bpm.
    """
    from biopsykit.example_data import get_hr_subject_data_dict_example  # noqa: PLC0415
    from biopsykit.protocols import BaseProtocol  # noqa: PLC0415

    subphases = {"Start": 20, "Middle": 30, "End": 10}
    protocol = BaseProtocol(name="b", structure=dict.fromkeys(["Preparation", "Talk", "Math"], subphases))
    protocol.add_hr_data(hr_data=get_hr_subject_data_dict_example())
    protocol.compute_hr_results("r", split_into_subphases=True, params={"split_into_subphases": subphases})
    result = protocol.hr_results["r"]["heart_rate_bpm"]
    assert result.loc[("Vp01", "Preparation", "Start")] == pytest.approx(82.297, abs=1e-3)
    assert result.loc[("Vp01", "Preparation", "Middle")] == pytest.approx(89.058, abs=1e-3)
    assert result.loc[("Vp01", "Preparation", "End")] == pytest.approx(82.215, abs=1e-3)
    assert result.loc[("Vp01", "Math", "Middle")] == pytest.approx(92.261, abs=1e-3)
    assert result.loc[("Vp02", "Math", "Middle")] == pytest.approx(108.238, abs=1e-3)
    assert result.loc[("Vp01", "Math", "Start")] == pytest.approx(96.658, abs=1e-3)


def test_plot_markers_match_splitting():
    from biopsykit.example_data import get_hr_subject_data_dict_example  # noqa: PLC0415

    df = resample_sec(get_hr_subject_data_dict_example()["Vp01"]["Talk"])
    subphases = {"Start": 20, "Middle": 30, "End": 0}
    windows = get_subphase_durations(df, subphases)
    assert [(float(s), float(e)) for s, e in windows] == [(0.0, 20.0), (20.0, 50.0), (50.0, 108.0)]
    split = split_dataframe_into_subphases(df, subphases)
    assert split["End"].index[-1] == windows[-1][1]


def _ensemble_plot(index, subphases):
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    from biopsykit.protocols.plotting import hr_ensemble_plot  # noqa: PLC0415

    df = pd.DataFrame({"S1": np.arange(len(index), dtype=float), "S2": 1.0}, index=pd.Index(index, name="time"))
    fig, ax = plt.subplots()
    hr_ensemble_plot({"Phase": df}, subphases={"Phase": subphases}, ax=ax)
    from matplotlib.collections import LineCollection  # noqa: PLC0415
    from matplotlib.patches import Rectangle  # noqa: PLC0415

    # axvspan rectangles have unit height in axes coordinates (the white header rectangle has height 0.1)
    spans = sorted(
        (float(p.get_x()), float(p.get_x() + p.get_width()))
        for p in ax.patches
        if isinstance(p, Rectangle) and p.get_height() == 1
    )
    vlines = [float(seg[0][0]) for c in ax.collections if isinstance(c, LineCollection) for seg in c.get_segments()]
    plt.close(fig)
    return spans, vlines


def test_plot_markers_1hz_example_data():
    index = np.arange(1.0, 110.0)
    spans, vlines = _ensemble_plot(index, {"Start": 20, "Middle": 30, "End": 0})
    assert spans == [(0.0, 20.0), (20.0, 50.0), (50.0, 109.0)]
    assert vlines == [109.0]  # end of phase == number of rows at 1 Hz (unchanged)


def test_plot_markers_use_seconds_for_non_1hz_data():
    index = np.arange(1, 11) * 0.5  # 10 samples at 2 Hz, 0.5 ... 5.0 s
    spans, vlines = _ensemble_plot(index, {"A": 1, "B": 0})
    assert [s for s in spans if s[1] > 1 or s[0] == 0][-2:] == [(0.0, 1.0), (1.0, 5.0)]
    assert vlines == [5.0]  # not the row count 10


def test_plot_markers_never_negative_width():
    index = np.arange(1, 11) * 0.5
    spans, _ = _ensemble_plot(index, {"A": 6, "B": 0})
    widths = [b - a for a, b in spans]
    assert all(w >= 0 for w in widths)
    assert (6.0, 6.0) in spans  # B has no samples: zero width at its start


def test_per_beat_numeric_float_index_open_ended_keeps_trailing_beats():
    df = pd.DataFrame({"x": range(100)}, index=pd.Index(np.arange(100) * 1.2, name="time"))
    split = split_dict_into_subphases({"S": df}, {"A": 60, "B": 0})["S"]
    assert split["B"].index[-1] == df.index[-1]
    assert len(split["A"]) + len(split["B"]) == 100


def test_integer_seconds_index_named_time_is_accepted():
    # e.g. the HR ensemble example data: int64 index 1..N named "time"
    df = pd.DataFrame({"x": range(100)}, index=pd.Index(np.arange(1, 101), name="time"))
    split = split_dict_into_subphases({"S": df}, {"A": 20, "B": 0})["S"]
    pd.testing.assert_frame_equal(split["A"], df.iloc[0:19])  # [0, 20): index 1..19
    pd.testing.assert_frame_equal(split["B"], df.iloc[19:])
    filtered = pd.DataFrame({"x": range(100)}).query("x > 10")  # unnamed integer row index
    with pytest.raises(ValueError, match="time information"):
        split_dict_into_subphases({"S": filtered}, {"A": 20, "B": 0})


@pytest.mark.parametrize("dtype", ["uint8", "uint32", "uint64"])
def test_unsigned_times_non_increasing_raise(dtype):
    index = pd.Index(np.array([1, 3, 2], dtype=dtype), name="time")
    df = pd.DataFrame({"hr": [70.0, 80.0, 90.0]}, index=index)
    with pytest.raises(ValueError, match="strictly increasing"):
        split_dict_into_subphases({"S": df}, {"A": 2, "B": 0})
    with pytest.raises(ValueError, match="strictly increasing"):
        get_subphase_durations(df, {"A": 2, "B": 0})
    column = pd.DataFrame({"t": np.array([1, 3, 2], dtype=dtype), "hr": [70.0, 80.0, 90.0]})
    with pytest.raises(ValueError, match="strictly increasing"):
        split_dataframe_into_subphases(column, {"A": 2, "B": 0}, time_column="t")
    # increasing unsigned times work
    ok = pd.DataFrame({"hr": [70.0, 80.0, 90.0]}, index=pd.Index(np.array([1, 2, 3], dtype=dtype), name="time"))
    split = split_dict_into_subphases({"S": ok}, {"A": 2, "B": 0})["S"]
    assert list(split["A"]["hr"]) == [70.0]
    assert list(split["B"]["hr"]) == [80.0, 90.0]


@pytest.mark.parametrize("times", [[1.0, 3.0, 2.0], [1.0, 1.0, 2.0], [1.0, 2.0, np.inf], [1.0, -np.inf, 2.0]])
def test_splitter_and_durations_validate_identically(times):
    df = pd.DataFrame({"hr": [1.0, 2.0, 3.0]}, index=pd.Index(times, name="time"))
    with pytest.raises(ValueError, match="strictly increasing|finite"):
        split_dict_into_subphases({"S": df}, {"A": 1, "B": 0})
    with pytest.raises(ValueError, match="strictly increasing|finite"):
        get_subphase_durations(df, {"A": 1, "B": 0})


def test_durations_all_times_missing_raise():
    df = pd.DataFrame({"hr": [1.0, 2.0, 3.0]}, index=pd.Index([np.nan] * 3, name="time"))
    with pytest.raises(ValueError, match="all times"):
        get_subphase_durations(df, {"A": 1, "B": 0})
    nat = pd.DataFrame({"hr": [1.0, 2.0]}, index=pd.DatetimeIndex([pd.NaT, START], name="time"))
    with pytest.raises(ValueError, match="first sample"):
        get_subphase_durations(nat, {"A": 1, "B": 0})
    # fixed durations do not need times
    assert get_subphase_durations(df, {"A": 1, "B": 2}) == [(0, 1), (1, 3)]


def test_durations_exact_nanosecond_endpoint():
    index = pd.DatetimeIndex([START, START + pd.Timedelta(seconds=1), START + pd.Timedelta(2000000001, unit="ns")])
    df = pd.DataFrame({"hr": [1.0, 2.0, 3.0]}, index=index)
    assert get_subphase_durations(df, {"A": 1, "B": 0})[-1] == (1, 2.000000001)


def test_durations_end_never_before_start():
    df = pd.DataFrame({"hr": [1.0, 2.0]}, index=pd.Index([0.5, 1.0], name="time"))
    assert get_subphase_durations(df, {"A": 6, "B": 0}) == [(0, 6), (6, 6)]


def test_returned_frames_are_independent():
    df = _datetime_df(np.arange(10))
    split = split_dataframe_into_subphases(df, {"A": 5, "B": 100})
    assert split["B"] is not df
    empty = split_dataframe_into_subphases(df.iloc[0:0], {"A": 5, "B": 0})
    assert empty["A"] is not empty["B"]
    mixed = split_dataframe_into_subphases(_datetime_df([0.0, 1.0]), {"A": (0, 5), "B": (50, 60)})
    assert mixed["B"] is not split["B"]


def test_mean_per_subject_does_not_mutate_returned_frames():
    from biopsykit.utils.data_processing import mean_per_subject_dict  # noqa: PLC0415

    df = _datetime_df(np.arange(30)).rename(columns={"heart_rate_bpm": "Vp01"})
    split = split_dict_into_subphases({"Vp01": {"Phase": df}}, {"A": 10, "B": 0})
    first = split["Vp01"]["Phase"]["A"]
    assert first.columns.name is None
    mean_per_subject_dict(split, ["subject", "phase", "subphase"], "heart_rate_bpm")
    assert first.columns.name is None
    assert df.columns.name is None


def _plot_ensemble(index, subphases=None):
    """Call hr_ensemble_plot with an arbitrary index and return (spans, vline x, annotation x, line x data)."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.collections import LineCollection  # noqa: PLC0415
    from matplotlib.patches import Rectangle  # noqa: PLC0415

    from biopsykit.protocols.plotting import hr_ensemble_plot  # noqa: PLC0415

    df = pd.DataFrame({"S1": np.arange(len(index), dtype=float), "S2": 1.0}, index=index)
    fig, ax = plt.subplots()
    try:
        hr_ensemble_plot({"Phase": df}, subphases=None if subphases is None else {"Phase": subphases}, ax=ax)
    except Exception:
        plt.close(fig)
        raise
    spans = sorted(
        (float(p.get_x()), float(p.get_x() + p.get_width()))
        for p in ax.patches
        if isinstance(p, Rectangle) and p.get_height() == 1
    )
    vlines = [float(seg[0][0]) for c in ax.collections if isinstance(c, LineCollection) for seg in c.get_segments()]
    annotations = [float(a.xy[0]) for a in ax.texts if hasattr(a, "xy")]
    xdata = [float(v) for v in ax.lines[0].get_xdata()]
    plt.close(fig)
    return spans, vlines, annotations, xdata


@pytest.mark.parametrize("tz", [None, "Europe/Berlin"])
@pytest.mark.parametrize("subphases", [None, {"A": 1, "B": 2}, {"A": 1, "B": 0}])
def test_datetime_ensemble_plot_uses_elapsed_seconds(tz, subphases):
    start = pd.Timestamp("2020-01-01 10:00:00", tz=tz)
    index = pd.DatetimeIndex([start + pd.Timedelta(seconds=0.5 * i) for i in range(1, 11)], name="time")
    spans, vlines, annotations, xdata = _plot_ensemble(index, subphases)
    assert xdata[0] == 0.0
    assert xdata[-1] == 4.5  # elapsed seconds relative to the first timestamp
    assert vlines == [4.5]
    assert annotations == [4.5]
    expected = {None: [], "AB": [(0.0, 1.0), (1.0, 3.0)]}
    if subphases == {"A": 1, "B": 2}:
        assert spans == expected["AB"]
    elif subphases == {"A": 1, "B": 0}:
        assert spans == [(0.0, 1.0), (1.0, 4.5)]
    else:
        assert spans == []


def test_datetime_ensemble_protocol_plot_example_data():
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    from biopsykit.example_data import get_hr_subject_data_dict_example  # noqa: PLC0415
    from biopsykit.protocols import BaseProtocol  # noqa: PLC0415

    hr = get_hr_subject_data_dict_example()
    for tz in (None, "Europe/Berlin"):
        data = {
            subject: {"Preparation": phases["Preparation"].tz_localize(tz) if tz else phases["Preparation"]}
            for subject, phases in hr.items()
        }
        protocol = BaseProtocol(name="b", structure={"Preparation": {"A": 20, "B": 0}})
        protocol.add_hr_data(hr_data=data)
        protocol.compute_hr_ensemble("raw", resample_sec=False, normalize_to=False)
        fig, ax = protocol.hr_ensemble_plot("raw")
        fig2, _ = protocol.hr_ensemble_plot("raw", subphases={"Preparation": {"A": 20, "B": 0}})
        plt.close(fig)
        plt.close(fig2)


@pytest.mark.parametrize(
    "index",
    [
        pd.Index(np.arange(0, 2500, 500), name="time_ms"),
        pd.Index(np.arange(0, 640, 128), name="sample"),
        pd.RangeIndex(100, 105, name="row"),
        pd.Index(np.arange(5), name="idx"),
    ],
)
def test_ensemble_plot_rejects_explicitly_non_second_index(index):
    with pytest.raises(ValueError, match="time in seconds"):
        _plot_ensemble(index, {"A": 1, "B": 0})
    with pytest.raises(ValueError, match="time in seconds"):
        _plot_ensemble(index, None)


@pytest.mark.parametrize(
    "index",
    [
        pd.Index(np.arange(1, 6), name=None),
        pd.RangeIndex(1, 6),
        pd.Index(np.arange(1.0, 6.0)),
        pd.Index(np.arange(1, 6), name="time"),
        pd.Index(np.arange(1.0, 6.0), name="Time_Sec"),
        pd.RangeIndex(1, 6, name="time"),
    ],
)
def test_ensemble_plot_accepts_legacy_and_time_named_index(index):
    spans, vlines, annotations, _ = _plot_ensemble(index, {"A": 2, "B": 0})
    assert spans == [(0.0, 2.0), (2.0, 5.0)]
    assert vlines == [5.0]
    assert annotations == [5.0]


@pytest.mark.parametrize("times", [[1.0, 3.0, 2.0], [1.0, 1.0, 2.0], [1.0, 2.0, np.inf]])
@pytest.mark.parametrize("subphases", [None, {"A": 1, "B": 2}, {"A": 1, "B": 0}])
def test_ensemble_plot_validates_time_axis_for_all_subphase_configs(times, subphases):
    with pytest.raises(ValueError, match="strictly increasing|finite"):
        _plot_ensemble(pd.Index(times, name="time"), subphases)
    with pytest.raises(ValueError, match="strictly increasing|finite"):
        _plot_ensemble(pd.Index(times), subphases)


def test_ensemble_plot_validates_unsigned_and_datetime_times():
    with pytest.raises(ValueError, match="strictly increasing"):
        _plot_ensemble(pd.Index(np.array([1, 3, 2], dtype="uint8"), name="time"), None)
    bad = pd.DatetimeIndex([START, START + pd.Timedelta(seconds=2), START + pd.Timedelta(seconds=1)])
    with pytest.raises(ValueError, match="strictly increasing"):
        _plot_ensemble(bad, None)
    with pytest.raises(ValueError, match="first sample"):
        _plot_ensemble(pd.DatetimeIndex([pd.NaT, START]), None)


UNITS = ["ns", "us", "ms", "s"]


def _unit_index(tz, unit, n=5, step=1.0):
    start = pd.Timestamp("2020-01-01 10:00:00", tz=tz)
    return pd.DatetimeIndex([start + pd.Timedelta(seconds=step * i) for i in range(n)], name="time").as_unit(unit)


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("tz", [None, "Europe/Berlin"])
def test_datetime_units_get_subphase_durations_and_split(tz, unit):
    index = _unit_index(tz, unit)  # 0 ... 4 s
    df = pd.DataFrame({"hr": np.arange(5.0)}, index=index)
    assert get_subphase_durations(df, {"A": 1, "B": 0})[-1] == (1, 4.0)
    split = split_dict_into_subphases({"S": df}, {"A": 1, "B": 0})["S"]
    assert list(split["A"]["hr"]) == [0.0]
    assert list(split["B"]["hr"]) == [1.0, 2.0, 3.0, 4.0]  # boundary sample (1 s) only in B


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("tz", [None, "Europe/Berlin"])
@pytest.mark.parametrize("subphases", [None, {"A": 2, "B": 0}])
def test_datetime_units_ensemble_plot(tz, unit, subphases):
    spans, vlines, annotations, xdata = _plot_ensemble(_unit_index(tz, unit), subphases)
    assert xdata == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert vlines == [4.0]
    assert annotations == [4.0]
    assert spans == ([] if subphases is None else [(0.0, 2.0), (2.0, 4.0)])


@pytest.mark.parametrize("unit", ["ns", "us", "ms"])  # example data has ms timestamps (unit "s" would collide)
@pytest.mark.parametrize("tz", [None, "Europe/Berlin"])
def test_datetime_units_ensemble_protocol_example_data(tz, unit):
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    from biopsykit.example_data import get_hr_subject_data_dict_example  # noqa: PLC0415
    from biopsykit.protocols import BaseProtocol  # noqa: PLC0415

    hr = get_hr_subject_data_dict_example()
    data = {}
    for subject, phases in hr.items():
        df = phases["Preparation"]
        df = df.tz_localize(tz) if tz else df
        data[subject] = {"Preparation": df.set_axis(df.index.as_unit(unit))}
    subphases = {"Preparation": {"A": 20, "B": 0}}
    protocol = BaseProtocol(name="b", structure=subphases)
    protocol.add_hr_data(hr_data=data)
    protocol.compute_hr_ensemble("raw", resample_sec=False, normalize_to=False)
    ensemble = protocol.hr_ensemble["raw"]["Preparation"]
    end = float((ensemble.index[-1] - ensemble.index[0]) / pd.Timedelta(1, "s"))
    assert end > 30
    fig, ax = protocol.hr_ensemble_plot("raw", subphases=subphases)
    spans = sorted((float(p.get_x()), float(p.get_x() + p.get_width())) for p in ax.patches if p.get_height() == 1)
    plt.close(fig)
    assert spans == [(0.0, 20.0), (20.0, pytest.approx(end))]


def _group_df(index_values, time_name="time"):
    subjects = ["Vp01", "Vp02"]
    index = pd.MultiIndex.from_product([subjects, ["Phase"], index_values], names=["subject", "phase", time_name])
    return pd.DataFrame({"heart_rate_bpm": np.arange(len(index), dtype=float)}, index=index)


def _plot_df(data):
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.collections import LineCollection  # noqa: PLC0415

    from biopsykit.protocols.plotting import hr_ensemble_plot_df  # noqa: PLC0415

    fig, ax = plt.subplots()
    try:
        hr_ensemble_plot_df(data, group_level="phase", ax=ax)
        vlines = [float(seg[0][0]) for c in ax.collections if isinstance(c, LineCollection) for seg in c.get_segments()]
        annotations = [float(a.xy[0]) for a in ax.texts if hasattr(a, "xy")]
        xdata = [float(v) for v in ax.lines[0].get_xdata()]
    finally:
        plt.close(fig)
    return xdata, vlines, annotations


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("tz", [None, "Europe/Berlin"])
def test_hr_ensemble_plot_df_datetime(tz, unit):
    xdata, vlines, annotations = _plot_df(_group_df(_unit_index(tz, unit)))
    assert xdata == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert vlines == [4.0]
    assert annotations == [4.0]


@pytest.mark.parametrize("name", ["time", None])
def test_hr_ensemble_plot_df_numeric_1hz_unchanged(name):
    xdata, vlines, annotations = _plot_df(_group_df(pd.Index(np.arange(1, 6), name=name), time_name=name))
    assert xdata == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert vlines == [5.0]  # number of rows == last second at 1 Hz (as before)
    assert annotations == [5.0]


def test_hr_ensemble_plot_df_rejects_non_time_index():
    with pytest.raises(ValueError, match="time in seconds"):
        _plot_df(_group_df(pd.Index(np.arange(5) * 500, name="time_ms"), time_name="time_ms"))
    # note: unstack() sorts the time axis, so unordered times cannot reach the plot through this function


# --- unified boundary convention (GitHub issue #131) ---------------------------------------------------------------


def _unit_df(tz, unit, n=101):
    start = pd.Timestamp("2020-01-01 10:00:00", tz=tz)
    index = pd.DatetimeIndex([start + pd.Timedelta(seconds=i) for i in range(n)], name="time").as_unit(unit)
    return pd.DataFrame({"hr": np.arange(float(n))}, index=index)


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("tz", [None, "Europe/Berlin"])
def test_boundary_sample_belongs_only_to_later_subphase_datetime(tz, unit):
    df = _unit_df(tz, unit)  # samples exactly on the boundaries 20 s and 50 s
    split = split_dict_into_subphases({"S": df}, {"A": 20, "B": 30, "C": 0})["S"]
    assert list(split["A"]["hr"]) == list(np.arange(0.0, 20))  # t = 0 included
    assert list(split["B"]["hr"]) == list(np.arange(20.0, 50))
    assert list(split["C"]["hr"]) == list(np.arange(50.0, 101))
    assert 20.0 not in split["A"]["hr"].to_numpy()
    assert 50.0 not in split["B"]["hr"].to_numpy()


def test_boundary_sample_belongs_only_to_later_subphase_numeric():
    df = pd.DataFrame({"hr": np.arange(101.0)}, index=pd.Index(np.arange(101.0), name="time"))
    split = split_dict_into_subphases({"S": df}, {"A": 20, "B": 30, "C": 0})["S"]
    assert list(split["A"]["hr"]) == list(np.arange(0.0, 20))
    assert list(split["B"]["hr"]) == list(np.arange(20.0, 50))
    assert list(split["C"]["hr"]) == list(np.arange(50.0, 101))


@pytest.mark.parametrize("kind", ["datetime", "numeric"])
def test_same_result_for_datetime_and_numeric_times(kind):
    offsets = np.arange(0, 100, 2.5)
    datetime_df = _datetime_df(offsets, values=offsets)
    numeric_df = pd.DataFrame({"heart_rate_bpm": offsets}, index=pd.Index(offsets, name="time"))
    df = datetime_df if kind == "datetime" else numeric_df
    for subphases in ({"A": 20, "B": 30, "C": 0}, {"A": 20, "B": 30, "C": 10}, {"A": (0, 20), "B": (20, 50)}):
        expected = split_dict_into_subphases({"S": numeric_df}, subphases)["S"]
        result = split_dict_into_subphases({"S": df}, subphases)["S"]
        for name in subphases:
            assert list(result[name]["heart_rate_bpm"]) == list(expected[name]["heart_rate_bpm"])


@pytest.mark.parametrize("kind", ["datetime", "numeric"])
def test_time_zero_belongs_to_first_subphase(kind):
    offsets = np.arange(0, 10.0)
    df = (
        _datetime_df(offsets)
        if kind == "datetime"
        else pd.DataFrame({"x": offsets}, index=pd.Index(offsets, name="time"))
    )
    split = split_dict_into_subphases({"S": df}, {"A": 3, "B": 0})["S"]
    assert len(split["A"]) == 3  # 0, 1, 2
    assert len(split["B"]) == 7
    # every tuple subphase includes its start and excludes its end
    split = split_dict_into_subphases({"S": df}, {"A": (0, 3), "B": (3, 6)})["S"]
    assert len(split["A"]) == 3
    assert len(split["B"]) == 3  # 3, 4, 5


@pytest.mark.parametrize("kind", ["datetime", "numeric"])
@pytest.mark.parametrize("step", [0.5, 1.0, 1.2, 2.0, 5.0])
@pytest.mark.parametrize("subphases", [{"A": 20, "B": 30, "C": 10}, {"A": 20, "B": 30, "C": 0}, {"A": 10, "B": 0}])
def test_consecutive_subphases_partition_the_samples(kind, step, subphases):
    """No duplicates and no losses: the subphase sample counts add up to the phase sample count."""
    offsets = np.round(np.arange(0, 60.0, step), 6)
    if kind == "datetime":
        df = _datetime_df(offsets)
    else:
        df = pd.DataFrame({"heart_rate_bpm": range(len(offsets))}, index=pd.Index(offsets, name="time"))
    split = split_dict_into_subphases({"S": df}, subphases)["S"]
    total = sum(len(v) for v in split.values())
    covered = sum(subphases.values()) if list(subphases.values())[-1] != 0 else None
    if covered is None:  # open-ended: everything is assigned
        assert total == len(df)
    else:
        expected = int((offsets <= covered).sum())
        assert total == expected
    values = np.concatenate([v["heart_rate_bpm"].to_numpy() for v in split.values()])
    assert len(np.unique(values)) == len(values)  # no sample in two subphases
    assert list(values) == sorted(values)  # complete and in order


def test_open_ended_last_subphase_includes_last_sample_and_boundary_only_once():
    df = _datetime_df(np.arange(0, 61))
    split = split_dict_into_subphases({"S": df}, {"A": 30, "B": 0})["S"]
    assert _offsets(split["A"]) == list(np.arange(0, 30))
    assert _offsets(split["B"]) == list(np.arange(30, 61))
    # a fixed last subphase excludes a sample exactly at its end
    split = split_dict_into_subphases({"S": df}, {"A": 30, "B": 30})["S"]
    assert _offsets(split["B"])[-1] == 59


def test_tuple_subphases_gaps_and_overlaps():
    df = _datetime_df(np.arange(0, 41))
    split = split_dict_into_subphases({"S": df}, {"A": (0, 10), "B": (20, 30), "C": (25, 35), "D": (10, 12)})["S"]
    assert _offsets(split["A"]) == list(np.arange(0, 10))
    assert _offsets(split["B"]) == list(np.arange(20, 30))  # gap 10-20 belongs to no subphase
    assert _offsets(split["C"]) == list(np.arange(25, 35))  # overlap 25-29 is in B and C
    assert _offsets(split["D"]) == [10, 11]  # boundary sample 10 only in the later tuple D, not in A


def test_example_data_boundary_samples_datetime_vs_numeric():
    """Datetime HR data on a 1 Hz grid and the resampled numeric data are split identically (issue #131)."""
    from biopsykit.example_data import get_hr_subject_data_dict_example  # noqa: PLC0415

    hr = get_hr_subject_data_dict_example()["Vp01"]["Preparation"]
    numeric = resample_sec(hr)
    datetime_1hz = numeric.copy()
    datetime_1hz.index = pd.DatetimeIndex(
        [hr.index[0] + pd.Timedelta(seconds=float(i)) for i in numeric.index], name="time"
    )
    subphases = {"Start": 20, "Middle": 30, "End": 10}
    result_numeric = split_dataframe_into_subphases(numeric, subphases)
    result_datetime = split_dataframe_into_subphases(datetime_1hz, subphases)
    assert [len(v) for v in result_numeric.values()] == [20, 30, 10]  # a subphase of d seconds has d samples
    assert [len(v) for v in result_datetime.values()] == [20, 30, 10]
    for name in subphases:
        np.testing.assert_array_equal(result_numeric[name]["heart_rate_bpm"], result_datetime[name]["heart_rate_bpm"])
    # no sample in two subphases
    all_index = np.concatenate([v.index.to_numpy() for v in result_datetime.values()])
    assert len(np.unique(all_index)) == len(all_index)


@pytest.mark.parametrize("kind", ["datetime", "numeric"])
def test_zero_duration_non_last_subphase_is_empty_and_does_not_duplicate_samples(kind):
    offsets = np.arange(0, 6.0)
    if kind == "datetime":
        df = _datetime_df(offsets, values=offsets)
        col = "heart_rate_bpm"
    else:
        df = pd.DataFrame({"x": offsets}, index=pd.Index(offsets, name="time"))
        col = "x"
    split = split_dict_into_subphases({"S": df}, {"A": 0, "B": 3, "C": 0})["S"]
    assert list(split["A"][col]) == []  # [0, 0) is empty
    assert list(split["B"][col]) == [0.0, 1.0, 2.0]
    assert list(split["C"][col]) == [3.0, 4.0, 5.0]
    assert sum(len(v) for v in split.values()) == len(df)
