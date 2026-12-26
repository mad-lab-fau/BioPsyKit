"""Window shapes, array inputs, and time identity of the IMU window algorithms (#101)."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from biopsykit.signals.imu import sliding_windows_imu
from biopsykit.signals.imu.rest_periods import RestPeriods
from biopsykit.signals.imu.static_moment_detection import find_first_static_window_multi_sensor, find_static_moments
from biopsykit.signals.imu.wear_detection import WearDetection
from biopsykit.utils.array_handling import _window_start_positions, sliding_window, sliding_window_view

ACC = ["acc_x", "acc_y", "acc_z"]
FS = 1.0
N_LONG = 6 * 3600


def _indexes(n):
    return {
        "range": pd.RangeIndex(n),
        "naive": pd.date_range("2024-03-01 08:00:00.123", periods=n, freq="1s"),
        "aware": pd.date_range("2024-03-01 08:00:00.123", periods=n, freq="1s", tz="Europe/Berlin"),
    }


@pytest.fixture(scope="module")
def long_acc():
    """Six hours at 1 Hz: two hours of movement followed by four hours without movement (seed 0)."""
    rng = np.random.default_rng(0)
    noise = np.r_[np.full(2 * 3600, 0.3), np.full(N_LONG - 2 * 3600, 0.002)]
    return rng.normal(size=(N_LONG, 3)) * noise[:, None] + np.array([0, 0, 1.0])


# --- sliding_window_view: dimensions are never squeezed ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "n_windows"),
    [(0, 0), (4, 0), (5, 1), (6, 1), (8, 2), (11, 3)],
)
@pytest.mark.parametrize("cols", [None, 1, 3])
def test_sliding_window_view_keeps_window_dimensions_without_padding(n, n_windows, cols):
    """Zero, one and several windows are always (n_windows, window[, axes]); windows of 5 samples with step 3."""
    shape = (n,) if cols is None else (n, cols)
    array = np.arange(np.prod(shape), dtype=float).reshape(shape)

    view = sliding_window_view(array, window_length=5, overlap=2, nan_padding=False)

    assert view.shape == (n_windows, 5, *shape[1:])
    for i in range(n_windows):
        np.testing.assert_array_equal(view[i], array[3 * i : 3 * i + 5])


@pytest.mark.parametrize(("n", "n_windows"), [(0, 0), (1, 1), (5, 1), (6, 2), (8, 2), (9, 3)])
@pytest.mark.parametrize("cols", [None, 1, 3])
def test_sliding_window_view_keeps_window_dimensions_with_padding(n, n_windows, cols):
    """With padding, any non-empty input has at least one window; the last one is padded with NaN."""
    shape = (n,) if cols is None else (n, cols)
    array = np.arange(1, np.prod(shape) + 1, dtype=float).reshape(shape)

    view = sliding_window_view(array, window_length=5, overlap=2, nan_padding=True)

    assert view.shape == (n_windows, 5, *shape[1:])
    if n_windows:
        np.testing.assert_array_equal(view[0][: min(n, 5)], array[:5])
        # every sample is part of a window
        assert np.isin(array, view).all()
        assert np.isnan(view).sum() == (view.size - np.isin(view, array).sum())


def test_sliding_window_view_values_match_documented_example():
    """The several-window result is unchanged: documented example with padding."""
    view = sliding_window_view(np.arange(0, 10), window_length=5, overlap=3, nan_padding=True)

    expected = np.array(
        [[0, 1, 2, 3, 4], [2, 3, 4, 5, 6], [4, 5, 6, 7, 8], [6, 7, 8, 9, np.nan]],
    )
    np.testing.assert_array_equal(view, expected)


def test_sliding_window_view_rejects_more_than_two_dimensions():
    """Windowing is defined for (n,) and (n, m) arrays only."""
    with pytest.raises(ValueError, match="1-D or 2-D"):
        sliding_window_view(np.zeros((10, 3, 2)), window_length=5, overlap=0)


@pytest.mark.parametrize("n", [0, 1, 5, 6, 7, 20, 21, 100])
@pytest.mark.parametrize(("window", "overlap"), [(5, 0), (5, 2), (5, 4), (2, 1), (10, 3)])
def test_window_start_positions_match_the_padded_windows(n, window, overlap):
    """The integer start positions are the first samples of the windows of ``sliding_window_view``."""
    windows = sliding_window_view(np.arange(n, dtype=float), window, overlap, nan_padding=True)

    starts = _window_start_positions(n, window, overlap)

    assert starts.dtype.kind == "i"
    assert len(starts) == len(windows)
    np.testing.assert_array_equal(starts, windows[:, 0] if len(windows) else [])


def test_sliding_window_single_window_of_a_single_column_dataframe_keeps_its_dimensions():
    """A single-column frame is (windows, samples, 1), not squeezed to a 1-D array."""
    data = pd.DataFrame({"a": np.arange(5.0)})

    windows = sliding_window(data, window_samples=5, overlap_samples=0)

    assert windows.shape == (1, 5, 1)


# --- find_static_moments / find_first_static_window_multi_sensor -----------------------------------------------------


def _static_signal():
    """Static for the first 40 and the last 20 samples, one moving block in between."""
    data = np.zeros((100, 3))
    data[40:80] = np.arange(120, dtype=float).reshape(40, 3)
    return data


@pytest.mark.parametrize("kind", ["array", "frame", "frame_datetime"])
def test_find_static_moments_accepts_arrays_and_dataframes(kind):
    """Same ``[start, end)`` sample positions for ndarray and DataFrame (any index)."""
    data = _static_signal()
    if kind == "frame":
        data = pd.DataFrame(data, columns=ACC)
    elif kind == "frame_datetime":
        data = pd.DataFrame(data, columns=ACC, index=_indexes(100)["aware"])

    result = find_static_moments(data, threshold=0.1, window_samples=10, overlap_samples=0, metric="variance")

    expected = pd.DataFrame({"start": [0, 80], "end": [40, 100]})
    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize("as_frame", [False, True])
def test_find_static_moments_one_window(as_frame):
    """A recording that is exactly one window long is one window, not a squeezed vector."""
    data = np.zeros((10, 3))
    data = pd.DataFrame(data, columns=ACC) if as_frame else data

    static = find_static_moments(data, threshold=0.1, window_samples=10, overlap_samples=0)
    active = find_static_moments(data + 5.0, threshold=0.1, window_samples=10, overlap_samples=0, metric="mean")

    pd.testing.assert_frame_equal(static, pd.DataFrame({"start": [0], "end": [10]}))
    pd.testing.assert_frame_equal(active, pd.DataFrame({"start": pd.Series(dtype=int), "end": pd.Series(dtype=int)}))


@pytest.mark.parametrize("n", [0, 9])
@pytest.mark.parametrize("as_frame", [False, True])
def test_find_static_moments_zero_windows(n, as_frame):
    """No complete window (empty signal or shorter than one window) gives an empty integer table."""
    data = np.zeros((n, 3))
    data = pd.DataFrame(data, columns=ACC) if as_frame else data

    result = find_static_moments(data, threshold=0.1, window_samples=10, overlap_samples=0)

    pd.testing.assert_frame_equal(result, pd.DataFrame({"start": pd.Series(dtype=int), "end": pd.Series(dtype=int)}))


def test_find_static_moments_reported_issue_example():
    """The ndarray call of the issue runs; ones have norm sqrt(3), so the variance is 0 and everything is static."""
    result = find_static_moments(np.ones((100, 3)), threshold=0.1, window_samples=10, overlap_samples=0)

    pd.testing.assert_frame_equal(result, pd.DataFrame({"start": [0], "end": [100]}))


def test_multi_sensor_static_window_with_a_single_window_and_without_window():
    """One window is found; fewer samples than the window length raises the documented ``ValueError``."""
    sensors = [np.zeros((10, 3)), np.zeros((10, 3))]

    assert find_first_static_window_multi_sensor(sensors, 10, 0.1, "mean") == (0, 10)
    with pytest.raises(ValueError, match="No static window was found"):
        find_first_static_window_multi_sensor([s[:9] for s in sensors], 10, 0.1, "mean")


# --- sliding_windows_imu ----------------------------------------------------------------------------------------------


def _frame(n, index=None):
    values = np.arange(n * 3, dtype=float).reshape(n, 3)
    return pd.DataFrame(values, columns=["x", "y", "z"], index=index)


def test_sliding_windows_imu_array_equals_dataframe_values():
    """An array is windowed like a DataFrame with column labels 0, 1, 2 and a RangeIndex."""
    array = np.arange(60, dtype=float).reshape(20, 3)

    from_array = sliding_windows_imu(array, window_samples=5, overlap_samples=0)
    from_frame = sliding_windows_imu(pd.DataFrame(array, columns=["x", "y", "z"]), window_samples=5, overlap_samples=0)

    assert from_array.shape == (4, 15)
    assert from_array.columns.names == ["axis", "samples"]
    assert list(from_array.columns.get_level_values("axis").unique()) == [0, 1, 2]
    np.testing.assert_array_equal(from_array.to_numpy(), from_frame.to_numpy())
    np.testing.assert_array_equal(from_array.loc[:, 1].to_numpy()[1], array[5:10, 1])
    assert list(from_array.index) == [0, 5, 10, 15]


@pytest.mark.parametrize(
    ("n", "n_windows"),
    [(0, 0), (5, 1), (10, 2), (12, 3)],
)
def test_sliding_windows_imu_zero_one_and_several_windows(n, n_windows):
    """One row per window with all columns, also for one window and for no samples."""
    result = sliding_windows_imu(_frame(n), window_samples=5, overlap_samples=0)

    assert result.shape == (n_windows, 15)
    assert result.columns.names == ["axis", "samples"]
    assert list(result.columns.get_level_values("axis").unique()) == ["x", "y", "z"]
    if n_windows:
        np.testing.assert_array_equal(result.loc[:, "y"].to_numpy()[0], np.arange(1, 15, 3, dtype=float))


def test_sliding_windows_imu_pads_the_last_window_with_nan():
    """The incomplete last window is padded; its label is the index entry of its first sample."""
    result = sliding_windows_imu(_frame(12), window_samples=5, overlap_samples=0)

    assert list(result.index) == [0, 5, 10]
    np.testing.assert_array_equal(result.loc[10, "x"].to_numpy(), [30.0, 33.0, np.nan, np.nan, np.nan])


def test_sliding_windows_imu_series_and_one_dimensional_array_have_one_axis():
    """1-D input has a single axis (the series name, else 0)."""
    series = pd.Series(np.arange(10.0), name="a")

    from_series = sliding_windows_imu(series, window_samples=5, overlap_samples=0)
    from_array = sliding_windows_imu(series.to_numpy(), window_samples=5, overlap_samples=0)

    assert list(from_series.columns.get_level_values("axis").unique()) == ["a"]
    assert list(from_array.columns.get_level_values("axis").unique()) == [0]
    np.testing.assert_array_equal(from_series.to_numpy(), from_array.to_numpy())
    assert from_array.shape == (2, 5)


def test_sliding_windows_imu_one_window_of_one_axis_keeps_dimensions():
    """One window of a single-axis recording must not collapse to a vector."""
    result = sliding_windows_imu(np.arange(5.0), window_samples=5, overlap_samples=0)

    assert result.shape == (1, 5)


def test_sliding_windows_imu_two_column_levels_gives_three_level_columns():
    """The documented (channel, axis, samples) layout is unchanged."""
    columns = pd.MultiIndex.from_product([["acc", "gyr"], ["x", "y"]])
    data = pd.DataFrame(np.arange(40.0).reshape(10, 4), columns=columns)

    result = sliding_windows_imu(data, window_samples=5, overlap_samples=0)

    assert result.columns.names == ["channel", "axis", "samples"]
    assert result.shape == (2, 20)


@pytest.mark.parametrize("kind", ["range", "naive", "aware"])
def test_sliding_windows_imu_keeps_index_identity(kind):
    """Window labels keep the integer or datetime dtype, time zone, name, and exact (sub-second) timestamps."""
    n = 20
    index = _indexes(n)[kind].rename("time")
    data = _frame(n, index=index)

    result = sliding_windows_imu(data, window_samples=5, overlap_samples=0)

    expected = index[[0, 5, 10, 15]]
    pd.testing.assert_index_equal(result.index, expected)
    assert result.index.name == "time"
    np.testing.assert_array_equal(result.to_numpy(), sliding_windows_imu(_frame(n), 5, overlap_samples=0).to_numpy())


@pytest.mark.parametrize("kind", ["range", "naive", "aware"])
def test_sliding_windows_imu_no_window_keeps_index_dtype(kind):
    """An empty recording gives an empty table whose index has the dtype of the input index."""
    index = _indexes(0)[kind]
    data = _frame(0, index=index)

    result = sliding_windows_imu(data, window_samples=5, overlap_samples=0)

    assert result.shape == (0, 15)
    assert result.index.dtype == index.dtype


def test_sliding_windows_imu_rejects_three_dimensional_arrays():
    """Only 1-D and 2-D arrays are windowed."""
    with pytest.raises(ValueError, match="1-D or 2-D"):
        sliding_windows_imu(np.zeros((10, 3, 2)), window_samples=5, overlap_samples=0)


# --- WearDetection ----------------------------------------------------------------------------------------------------

EXPECTED_WEAR = [1.0] * 8 + [0.0] * 13


@pytest.mark.parametrize("kind", ["range", "naive", "aware"])
def test_wear_detection_several_windows_and_index_kinds(long_acc, kind):
    """Pinned wear flags (6 h, 1 Hz, seed 0: 2 h movement, then 4 h rest) and consistent interval tables."""
    index = _indexes(N_LONG)[kind]
    data = pd.DataFrame(long_acc, columns=ACC, index=index)

    result = WearDetection(FS).predict(data)

    assert result["wear"].tolist() == EXPECTED_WEAR
    starts = np.arange(21) * 900
    ends = np.minimum(starts + 3600, N_LONG)
    if kind == "range":
        # half-open sample positions [start, end); the last window is incomplete and ends at len(data)
        assert result["start"].tolist() == starts.tolist()
        assert result["end"].tolist() == ends.tolist()
        assert result["end"].iloc[-1] == N_LONG
        assert len(data.iloc[result["start"].iloc[0] : result["end"].iloc[0]]) == 3600
    else:
        # first and last sample (inclusive) as timestamps of the input index type
        pd.testing.assert_index_equal(pd.Index(result["start"]), index[starts], check_names=False)
        pd.testing.assert_index_equal(pd.Index(result["end"]), index[ends - 1], check_names=False)
        assert result["start"].dtype == index.dtype
        assert result["start"].iloc[0] == index[0]


def test_wear_detection_array_equals_dataframe(long_acc):
    """An (n, 3) array is the same as a frame with columns acc_x, acc_y, acc_z and a RangeIndex."""
    from_array = WearDetection(FS).predict(long_acc)
    from_frame = WearDetection(FS).predict(pd.DataFrame(long_acc, columns=ACC))

    pd.testing.assert_frame_equal(from_array, from_frame)


def test_wear_detection_one_window_dataframe_and_array():
    """The reported case: exactly one hour at 1 Hz is one window (shape not squeezed)."""
    values = np.ones((3600, 3))

    for data in (pd.DataFrame(values, columns=ACC), values):
        result = WearDetection(FS).predict(data)

        assert result.columns.tolist() == ["wear", "start", "end"]
        assert result["wear"].tolist() == [0.0]
        assert result["start"].tolist() == [0]
        assert result["end"].tolist() == [3600]


def test_wear_detection_short_recording_is_one_padded_window():
    """Fewer samples than one hour form one padded window that ends with the last sample."""
    rng = np.random.default_rng(1)
    data = pd.DataFrame(rng.normal(size=(100, 3)), columns=ACC, index=_indexes(100)["naive"])

    result = WearDetection(FS).predict(data)

    assert result["wear"].tolist() == [1.0]
    assert result["start"].iloc[0] == data.index[0]
    assert result["end"].iloc[0] == data.index[-1]


@pytest.mark.parametrize("kind", ["range", "naive", "aware"])
def test_wear_detection_no_samples_gives_empty_table(kind):
    """A recording without samples has no window: empty table with the same columns."""
    index = _indexes(0)[kind]
    data = pd.DataFrame(np.empty((0, 3)), columns=ACC, index=index)

    result = WearDetection(FS).predict(data)

    assert result.shape == (0, 3)
    assert result.columns.tolist() == ["wear", "start", "end"]
    assert result["start"].dtype == index.dtype


@pytest.mark.parametrize("bad", [np.ones((100, 2)), np.ones(100), np.ones((10, 3, 2)), pd.Series(np.ones(100))])
def test_wear_detection_rejects_input_without_three_axes(bad):
    """Arrays must be (n, 3); a series is not 3-D acceleration data."""
    with pytest.raises(ValueError, match="three|3"):
        WearDetection(FS).predict(bad)


# --- RestPeriods ------------------------------------------------------------------------------------------------------


def test_rest_periods_array_equals_dataframe(long_acc):
    """Arrays with columns x, y, z give the result of a DataFrame with acc_x, acc_y, acc_z (pinned values)."""
    from_array = RestPeriods(FS).predict(long_acc)
    from_frame = RestPeriods(FS).predict(pd.DataFrame(long_acc, columns=ACC))

    pd.testing.assert_frame_equal(from_array, from_frame)
    assert from_array["start"].tolist() == [122]
    assert from_array["end"].tolist() == [359]
    assert from_array["total_duration"].iloc[0] == pytest.approx(5.999722, abs=1e-6)


@pytest.mark.parametrize("kind", ["naive", "aware"])
def test_rest_periods_datetime_index_matches_sample_positions(long_acc, kind):
    """Datetime recordings give the timestamps of the same windows as the sample-position recording."""
    index = _indexes(N_LONG)[kind]
    data = pd.DataFrame(long_acc, columns=ACC, index=index)

    result = RestPeriods(FS).predict(data)
    by_position = RestPeriods(FS).predict(long_acc)

    # window labels are the first samples of 5 s windows; positions of the reference are in minutes
    assert result["start"].iloc[0] == index[0] + pd.Timedelta(minutes=122, seconds=30)
    assert result["end"].iloc[0] == index[0] + pd.Timedelta(hours=5, minutes=59, seconds=55)
    assert result["start"].dtype == index.dtype
    assert int((result["start"].iloc[0] - index[0]).total_seconds() // 60) == by_position["start"].iloc[0]
    assert int((result["end"].iloc[0] - index[0]).total_seconds() // 60) == by_position["end"].iloc[0]
    assert result["total_duration"].iloc[0] == by_position["total_duration"].iloc[0]


@pytest.mark.parametrize("bad", [np.ones((100, 2)), np.ones(100), np.ones((10, 3, 2)), pd.Series(np.ones(100))])
def test_rest_periods_rejects_input_without_three_axes(bad):
    """Arrays must be (n, 3); no ``acc_z`` KeyError."""
    with pytest.raises(ValueError, match="three|3"):
        RestPeriods(FS).predict(bad)


def test_rest_periods_dataframe_needs_named_acceleration_axes():
    """DataFrames must provide acc_x, acc_y and acc_z."""
    data = pd.DataFrame(np.ones((100, 3)), columns=["acc_a", "acc_b", "acc_c"])

    with pytest.raises(ValueError, match="acc_x"):
        RestPeriods(FS).predict(data)


def _assert_empty_rest_schema(result, index_dtype="int64"):
    assert isinstance(result, pd.DataFrame)
    assert result.columns.tolist() == ["start", "end", "total_duration"]
    assert len(result) == 0
    assert result["start"].dtype == index_dtype
    assert result["end"].dtype == index_dtype
    assert result["total_duration"].dtype == "float64"


@pytest.mark.parametrize("n", [0, 1, 5, 100, 1500])
@pytest.mark.parametrize("as_frame", [False, True])
def test_rest_periods_recording_too_short_for_an_angle_estimate_gives_empty_table(n, as_frame):
    """Zero, one and few 5 s windows (the issue's ``np.ones((100, 3))``) give the schema without a row."""
    values = np.ones((n, 3))
    data = pd.DataFrame(values, columns=ACC) if as_frame else values

    _assert_empty_rest_schema(RestPeriods(FS).predict(data))


@pytest.mark.parametrize("kind", ["naive", "aware"])
def test_rest_periods_empty_table_has_datetime_columns_for_datetime_index(kind):
    """The empty table keeps the dtype (resolution and time zone) of the index."""
    index = _indexes(100)[kind]
    data = pd.DataFrame(np.ones((100, 3)), columns=ACC, index=index)

    _assert_empty_rest_schema(RestPeriods(FS).predict(data), index_dtype=index.dtype)


def test_rest_periods_undefined_angle_gives_empty_table():
    """All-zero acceleration has no defined angle (0 / 0): no estimate, no invented interval."""
    _assert_empty_rest_schema(RestPeriods(FS).predict(np.zeros((N_LONG // 6, 3))))


@pytest.mark.parametrize("as_frame", [False, True])
def test_rest_periods_constant_signal_has_no_rest_window(as_frame):
    """A constant hour has a zero threshold and no window below it, so there is no rest period."""
    values = np.ones((3600, 3))
    data = pd.DataFrame(values, columns=ACC) if as_frame else values

    _assert_empty_rest_schema(RestPeriods(FS).predict(data))


@pytest.mark.parametrize("origin", ["offset", "gaps"])
def test_rest_periods_integer_index_uses_positions_not_labels(long_acc, origin):
    """Index labels with a non-zero origin or gaps give the result of the default index."""
    labels = np.arange(N_LONG) + 100_000 if origin == "offset" else np.arange(N_LONG) * 3 + 7
    data = pd.DataFrame(long_acc, columns=ACC, index=labels)

    result = RestPeriods(FS).predict(data)

    pd.testing.assert_frame_equal(result, RestPeriods(FS).predict(long_acc))


def test_rest_periods_on_cut_integer_recording_is_relative_to_the_first_sample(long_acc):
    """Data cut to a wear block (``iloc`` slice that keeps its labels) gives the same minutes as the reset index."""
    frame = pd.DataFrame(long_acc, columns=ACC)
    cut = frame.iloc[1800:]

    result = RestPeriods(FS).predict(cut)

    pd.testing.assert_frame_equal(result, RestPeriods(FS).predict(cut.reset_index(drop=True)))
    # minutes after the first sample of the cut data; the full recording has 122 / 359 minutes from its own start
    assert result["start"].tolist() == [92]
    assert result["end"].tolist() == [329]


@pytest.mark.parametrize("unit", ["us", "ms", "s"])
def test_wear_and_rest_with_coarser_datetime_resolution_match_nanoseconds(long_acc, unit):
    """Microsecond indexes (as of the example data loader) were supported before and give the same results."""
    index = pd.date_range("2024-03-01 08:00:00", periods=N_LONG, freq="1s", tz="Europe/Berlin").as_unit(unit)
    reference = pd.date_range("2024-03-01 08:00:00", periods=N_LONG, freq="1s", tz="Europe/Berlin")
    data = pd.DataFrame(long_acc, columns=ACC, index=index)
    data_ns = pd.DataFrame(long_acc, columns=ACC, index=reference)

    wear = WearDetection(FS).predict(data)
    rest = RestPeriods(FS).predict(data)

    assert wear["wear"].tolist() == EXPECTED_WEAR
    assert wear["start"].dtype == index.dtype
    assert rest["start"].dtype == index.dtype
    pd.testing.assert_frame_equal(wear, WearDetection(FS).predict(data_ns), check_dtype=False)
    pd.testing.assert_frame_equal(rest, RestPeriods(FS).predict(data_ns), check_dtype=False)
    assert rest["start"].iloc[0] == reference[0] + pd.Timedelta(minutes=122, seconds=30)


def test_sleep_pipeline_returns_empty_result_without_rest_period(monkeypatch):
    """The pipeline treats an empty rest table like the other absent outcomes (no ``iloc[0]`` on an empty frame)."""
    from biopsykit.sleep.sleep_processing_pipeline import sleep_processing_pipeline as module

    rng = np.random.default_rng(3)
    data = pd.DataFrame(rng.normal(size=(30 * 60 * 30, 3)) * 0.3 + [0, 0, 1.0], columns=ACC)
    calls = []

    class NoRest:
        def __init__(self, sampling_rate):
            pass

        def predict(self, data):
            calls.append(len(data))
            return RestPeriods(FS)._no_rest_period(data)

    monkeypatch.setattr(module, "RestPeriods", NoRest)

    assert module.predict_pipeline_acceleration(data, sampling_rate=30, convert_to_g=False) == {}
    assert calls == [len(data)]
