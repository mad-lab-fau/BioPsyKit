"""Tests of the respiration cycle detection and respiration rate algorithms (#124).

The pinned values were computed with ``RspProcessor.rsp_compute_rate`` of commit 698dac3, i.e., before the detection
and the rate computation were separated.
"""

import doctest

import neurokit2 as nk
import numpy as np
import pandas as pd
import pytest
from tpcp import clone

from biopsykit.example_data import get_ecg_example
from biopsykit.signals import rsp as rsp_module
from biopsykit.signals.rsp import RspCycleDetection, RspProcessor, RspRateExtraction, _cycle_detection

SAMPLING_RATE_HZ = 10.0
COLUMNS = ["start_sample", "end_sample", "peak_sample", "trough_sample"]


def _sine(sampling_rate_hz=SAMPLING_RATE_HZ, seconds=40):
    time = np.arange(0, seconds, 1 / sampling_rate_hz)
    return np.sin(2 * np.pi * 0.25 * time)


def _piecewise(*points):
    """Signal that is linear between the given (sample, value) points."""
    samples, values = zip(*points, strict=True)
    return np.interp(np.arange(samples[-1] + 1), samples, values)


# peaks at 10, 50, 80, 130 and troughs at 35, 60, 100
ASYMMETRIC = _piecewise((0, 0), (10, 1), (35, -1), (50, 1), (60, -1), (80, 1), (100, -1), (130, 1), (140, 0))


def _nontrivial():
    """Chirp with amplitude modulation and an additional oscillation; one candidate cycle is rejected."""
    time = np.arange(0, 90, 1 / SAMPLING_RATE_HZ)
    signal = np.sin(2 * np.pi * (0.2 * time + 0.0005 * time**2)) * (1 + 0.3 * np.sin(2 * np.pi * 0.02 * time))
    return signal + 0.15 * np.sin(2 * np.pi * 1.3 * time)


def _detect(signal, sampling_rate_hz=SAMPLING_RATE_HZ):
    return RspCycleDetection().extract(rsp=signal, sampling_rate_hz=sampling_rate_hz)


def _rate(detection, sampling_rate_hz=SAMPLING_RATE_HZ):
    return (
        RspRateExtraction()
        .extract(
            cycles=detection.cycles_,
            sampling_rate_hz=sampling_rate_hz,
            signal_length_samples=detection.signal_length_samples_,
        )
        .respiration_rate_bpm_
    )


def _cycles(rows, ids):
    return pd.DataFrame(rows, columns=COLUMNS, index=pd.Index(ids, name="cycle_id"), dtype="Int64")


def test_public_import():
    assert rsp_module.__all__ == ["RspCycleDetection", "RspProcessor", "RspRateExtraction"]


def test_docstring_example():
    result = doctest.testmod(_cycle_detection)
    assert result.attempted > 0
    assert result.failed == 0


def test_exact_cycle_locations_and_rate():
    detection = _detect(ASYMMETRIC)

    expected = _cycles([[10, 50, 10, 35], [50, 80, 50, 60], [80, 130, 80, 100]], [0, 1, 2])
    pd.testing.assert_frame_equal(detection.cycles_, expected)
    assert detection.signal_length_samples_ == 141
    # peak distances 40, 30 -> mean of 15 and 20 bpm; trough distances 25, 40 -> mean of 24 and 15 bpm
    assert _rate(detection) == pytest.approx((17.5 + 19.5) / 2)
    assert RspProcessor.rsp_compute_rate(ASYMMETRIC, SAMPLING_RATE_HZ) == _rate(detection)


def test_sine_rate():
    detection = _detect(_sine())
    assert detection.cycles_["peak_sample"].tolist() == list(range(10, 370, 40))
    assert detection.cycles_["trough_sample"].tolist() == list(range(30, 370, 40))
    assert _rate(detection) == pytest.approx(15)


@pytest.mark.parametrize(
    "signal",
    [
        np.array([]),
        np.array([1.0]),
        np.zeros(100),
        np.ones(100),
        pd.DataFrame({"rsp": [1.0]}),
        _piecewise((0, 0), (10, 1), (30, -1), (40, 0)),
    ],
    ids=["empty", "single_sample", "zeros", "ones", "single_row_dataframe", "one_peak"],
)
def test_no_cycles(signal):
    detection = _detect(signal)
    assert detection.cycles_.empty
    assert list(detection.cycles_.columns) == COLUMNS
    assert detection.cycles_.index.name == "cycle_id"
    assert detection.signal_length_samples_ == len(signal)
    assert np.isnan(_rate(detection))


def test_one_cycle_has_no_rate():
    detection = _detect(_piecewise((0, 0), (10, 1), (30, -1), (50, 1), (60, 0)))
    pd.testing.assert_frame_equal(detection.cycles_, _cycles([[10, 50, 10, 30]], [0]))
    assert np.isnan(_rate(detection))


def test_two_cycles():
    detection = _detect(_piecewise((0, 0), (10, 1), (30, -1), (50, 1), (65, -1), (80, 1), (90, 0)))
    assert len(detection.cycles_) == 2
    # one peak distance of 40 samples, one trough distance of 35 samples
    assert _rate(detection) == pytest.approx((15 + 600 / 35) / 2)


@pytest.mark.parametrize(
    "between",
    [
        # no trough between the second and third peak
        [(65, 0.5), (70, 0.5)],
        # two troughs between them, separated by a peak below the threshold
        [(60, -1), (72, 0.05), (84, -1)],
    ],
    ids=["no_trough", "two_troughs"],
)
def test_rejected_cycle_leaves_id_gap(between):
    signal = _piecewise(
        (0, 0), (10, 1), (30, -1), (50, 1), *between, (100, 1), (120, -1), (140, 1), (160, -1), (180, 1), (190, 0)
    )
    detection = _detect(signal)
    assert detection.cycles_.index.tolist() == [0, 2, 3]
    assert detection.cycles_["peak_sample"].tolist() == [10, 100, 140]
    # documented limitation: the distance from 10 to 100 spans the rejected cycle
    assert _rate(detection) == RspProcessor.rsp_compute_rate(signal, SAMPLING_RATE_HZ)
    assert _rate(detection) < 15


def test_configuration():
    signal = _piecewise(
        (0, 0), (10, 1), (30, -1), (50, 0.15), (70, -1), (90, 1), (110, -1), (130, 1), (150, -1), (170, 1), (180, 0)
    )
    assert _detect(signal).cycles_["peak_sample"].tolist() == [90, 130]
    low_threshold = RspCycleDetection(peak_threshold_factor=0.1).extract(rsp=signal, sampling_rate_hz=10)
    assert low_threshold.cycles_["peak_sample"].tolist() == [10, 50, 90, 130]
    minimum_based = RspCycleDetection(peak_threshold_factor=1, peak_threshold_percentile=0).extract(
        rsp=signal, sampling_rate_hz=10
    )
    assert minimum_based.cycles_["peak_sample"].tolist() == [90, 130]


def test_configured_extrema_distance():
    # peaks every 40 samples with alternating heights
    points = [(0, 0)]
    for i in range(9):
        points += [(10 + 40 * i, 2 if i % 2 == 0 else 1), (30 + 40 * i, -1 - (i % 2 == 1))]
    signal = _piecewise(*points, (370, 0))
    assert _detect(signal).cycles_["peak_sample"].tolist() == list(range(10, 330, 40))

    wide = RspCycleDetection(min_extrema_distance_s=6).extract(rsp=signal, sampling_rate_hz=10)
    # only the higher peaks are far enough apart
    assert wide.cycles_["peak_sample"].tolist() == [10, 90, 170, 250]
    assert wide.cycles_["end_sample"].tolist() == [90, 170, 250, 330]


def test_parity_fractional_sampling_rate():
    """The truncation of fractional sampling rates is a known limitation that must not change silently."""
    # 0.25 Hz waveform sampled at 12.5 Hz: peaks every 50 samples
    signal = _piecewise(
        (0, 0), (13, 1), (38, -1), (63, 1), (88, -1), (113, 1), (138, -1), (163, 1), (188, -1), (200, 0)
    )
    detection = _detect(signal, 12.5)
    assert detection.cycles_["peak_sample"].tolist() == [13, 63, 113]
    # 15 breaths per minute, computed with 12 instead of 12.5 Hz
    assert RspProcessor.rsp_compute_rate(signal, 12.5) == pytest.approx(14.4, rel=1e-12)
    assert _rate(detection, 12.5) == pytest.approx(14.4, rel=1e-12)


@pytest.mark.parametrize("converter", [np.asarray, pd.Series, lambda x: pd.DataFrame({"rsp": x})])
def test_parity_nontrivial_signal(converter):
    signal = converter(_nontrivial())
    detection = _detect(signal)
    assert detection.cycles_.index.tolist() == [*range(7), *range(8, 21)]
    assert RspProcessor.rsp_compute_rate(signal, 10) == pytest.approx(14.091773747167803, rel=1e-12)
    assert _rate(detection) == pytest.approx(14.091773747167803, rel=1e-12)


def test_parity_example_data():
    """ECG-derived respiration of the ECG example recording."""
    ecg, sampling_rate_hz = get_ecg_example()
    peaks = nk.ecg_peaks(ecg["ecg"], sampling_rate=int(sampling_rate_hz))[1]["ECG_R_Peaks"]
    heart_rate = nk.signal_rate(peaks, sampling_rate=int(sampling_rate_hz), desired_length=len(ecg))
    signal = nk.ecg_rsp(heart_rate, sampling_rate=int(sampling_rate_hz))

    detection = _detect(signal, sampling_rate_hz)
    assert _rate(detection, sampling_rate_hz) == RspProcessor.rsp_compute_rate(signal, sampling_rate_hz)
    assert _rate(detection, sampling_rate_hz) == pytest.approx(8.728377072878473, rel=1e-6)


@pytest.mark.parametrize(
    "converter",
    [
        np.asarray,
        lambda x: pd.DataFrame({"rsp": x}),
        lambda x: pd.Series(x).astype("Float64").mask(np.isnan(x), pd.NA),
    ],
    ids=["array", "dataframe", "nullable_series"],
)
def test_missing_values_are_not_bridged(converter):
    time = np.arange(0, 40, 0.1)
    signal = np.where((time >= 16) & (time < 20), np.nan, _sine())
    with pytest.warns(UserWarning, match="missing values"):
        detection = _detect(converter(signal))
    assert detection.cycles_.empty
    assert detection.signal_length_samples_ == 400
    assert np.isnan(_rate(detection))
    # the legacy method keeps returning a rate across the gap
    assert RspProcessor.rsp_compute_rate(signal, 10) == pytest.approx(13.270928370032225, rel=1e-12)


@pytest.mark.parametrize("column", ["peak_sample", "trough_sample"])
@pytest.mark.parametrize("n_cycles", [1, 3])
def test_missing_positions_give_nan_rate(column, n_cycles):
    detection = _detect(ASYMMETRIC)
    cycles = detection.cycles_.iloc[:n_cycles].copy()
    cycles.loc[0, column] = pd.NA
    result = RspRateExtraction().extract(cycles=cycles, sampling_rate_hz=10, signal_length_samples=141)
    assert np.isnan(result.respiration_rate_bpm_)


@pytest.mark.parametrize(
    "signal",
    [
        np.array([0.0, np.inf, 0.0]),
        np.ones((10, 2)),
        pd.DataFrame(np.ones((10, 2))),
        np.array(["a", "b"]),
        np.float64(1.0),
    ],
    ids=["infinite", "2d_array", "two_columns", "strings", "scalar"],
)
def test_invalid_signal(signal):
    with pytest.raises(ValueError):  # noqa: PT011
        _detect(signal)


@pytest.mark.parametrize("sampling_rate_hz", [0, -10, np.nan, np.inf, 0.5])
def test_invalid_sampling_rate(sampling_rate_hz):
    with pytest.raises(ValueError, match="sampling_rate_hz"):
        _detect(_sine(), sampling_rate_hz)
    with pytest.raises(ValueError, match="sampling_rate_hz"):
        _rate(_detect(_sine()), sampling_rate_hz)


@pytest.mark.parametrize(
    "parameters",
    [
        {"min_extrema_distance_s": 0},
        {"min_extrema_distance_s": np.nan},
        {"peak_threshold_factor": -0.1},
        {"peak_threshold_factor": np.inf},
        {"peak_threshold_percentile": 101},
        {"peak_threshold_percentile": np.nan},
    ],
)
def test_invalid_parameters(parameters):
    with pytest.raises(ValueError, match=next(iter(parameters))):
        RspCycleDetection(**parameters).extract(rsp=_sine(), sampling_rate_hz=10)


@pytest.mark.parametrize(
    ("column", "values", "match"),
    [
        ("peak_sample", [10, 80, 50], "increasing"),
        ("trough_sample", [35, 35, 100], "increasing"),
        ("trough_sample", [60, 70, 100], "increasing"),
        ("peak_sample", [10, 60, 80], "increasing"),
        ("peak_sample", [10, np.inf, 80], "finite"),
        ("peak_sample", [10, 50.5, 80], "whole"),
        ("peak_sample", [-1, 50, 80], "within"),
        ("trough_sample", [35, 60, 141], "within"),
    ],
)
def test_invalid_positions(column, values, match):
    cycles = _detect(ASYMMETRIC).cycles_.astype(float)
    cycles[column] = values
    with pytest.raises(ValueError, match=match):
        RspRateExtraction().extract(cycles=cycles, sampling_rate_hz=10, signal_length_samples=141)


@pytest.mark.parametrize("signal_length_samples", [-1, 141.0, None])
def test_invalid_signal_length(signal_length_samples):
    with pytest.raises(ValueError, match="signal_length_samples"):
        RspRateExtraction().extract(
            cycles=_detect(ASYMMETRIC).cycles_, sampling_rate_hz=10, signal_length_samples=signal_length_samples
        )


def test_missing_column():
    cycles = _detect(ASYMMETRIC).cycles_.drop(columns="trough_sample")
    with pytest.raises(ValueError, match="trough_sample"):
        RspRateExtraction().extract(cycles=cycles, sampling_rate_hz=10, signal_length_samples=141)


def test_actions_keep_parameters_and_inputs():
    signal = pd.DataFrame({"rsp": _nontrivial()})
    signal_before = signal.copy()
    detector = RspCycleDetection(min_extrema_distance_s=1.5, peak_threshold_factor=0.3, peak_threshold_percentile=50)
    params = detector.get_params()

    assert detector.extract(rsp=signal, sampling_rate_hz=10) is detector
    assert detector.get_params() == params
    pd.testing.assert_frame_equal(signal, signal_before)

    cycles_before = detector.cycles_.copy()
    extraction = RspRateExtraction()
    assert (
        extraction.extract(cycles=detector.cycles_, sampling_rate_hz=10, signal_length_samples=len(signal))
        is extraction
    )
    assert extraction.get_params() == {}
    pd.testing.assert_frame_equal(detector.cycles_, cycles_before)


def test_clone_is_isolated():
    detector = RspCycleDetection(peak_threshold_factor=0.3).extract(rsp=_sine(), sampling_rate_hz=10)
    cloned = clone(detector)
    assert cloned.get_params() == detector.get_params()
    assert not hasattr(cloned, "cycles_")

    cloned.set_params(peak_threshold_factor=0.4).extract(rsp=np.zeros(10), sampling_rate_hz=10)
    assert detector.peak_threshold_factor == 0.3
    assert len(detector.cycles_) == 9

    extraction = RspRateExtraction()
    extraction.extract(cycles=detector.cycles_, sampling_rate_hz=10, signal_length_samples=400)
    assert not hasattr(clone(extraction), "respiration_rate_bpm_")


def test_results_are_replaced_on_reuse():
    detector = RspCycleDetection()
    extraction = RspRateExtraction()

    first = detector.extract(rsp=_sine(), sampling_rate_hz=10).cycles_
    extraction.extract(cycles=first, sampling_rate_hz=10, signal_length_samples=400)
    assert extraction.respiration_rate_bpm_ == pytest.approx(15)

    detector.extract(rsp=np.zeros(10), sampling_rate_hz=10)
    assert detector.cycles_.empty
    assert detector.signal_length_samples_ == 10
    extraction.extract(cycles=detector.cycles_, sampling_rate_hz=10, signal_length_samples=10)
    assert np.isnan(extraction.respiration_rate_bpm_)
    assert len(first) == 9


INTEGER_SIGNAL = [0, 2, -1, 2, -1, 2, 0]


@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "int64", "uint8", "Int16", "Int64", "UInt8", "Float64"])
@pytest.mark.parametrize("as_frame", [False, True], ids=["series", "dataframe"])
def test_integer_pandas_signals(dtype, as_frame):
    values = [v + 1 for v in INTEGER_SIGNAL] if dtype.lower().startswith("u") else INTEGER_SIGNAL
    signal = pd.Series(values, dtype=dtype)
    expected = _detect(signal.to_numpy(dtype=dtype.lower()), 1)
    detection = _detect(signal.to_frame("rsp") if as_frame else signal, 1)
    pd.testing.assert_frame_equal(detection.cycles_, expected.cycles_)
    if not dtype.lower().startswith("u"):
        assert _rate(detection, 1) == RspProcessor.rsp_compute_rate(np.array(values), 1) == 30


@pytest.mark.parametrize("dtype", ["int16", "int32", "int64", "Int16", "Int32", "Int64"])
@pytest.mark.parametrize(
    "converter",
    [lambda x, dtype: np.array(x, dtype=dtype.lower()), pd.Series, lambda x, dtype: pd.DataFrame(x, dtype=dtype)],
    ids=["array", "series", "dataframe"],
)
def test_parity_signed_integer_minimum(converter, dtype):
    """Negating the smallest value of a signed dtype overflows; this limitation is kept for compatibility."""
    minimum = int(np.iinfo(dtype.lower()).min)
    values = [0, 2, -1, minimum, -1, 2, -1, 2, -1, 2, 0]
    array = np.array(values, dtype=dtype.lower())
    signal = converter(values, dtype=dtype)

    assert RspProcessor.rsp_compute_rate(array, 1) == 30
    assert _rate(_detect(signal, 1), 1) == 30
    assert _rate(_detect(array.astype(float), 1), 1) == pytest.approx(23.75)


GAP = (np.arange(200) >= 80) & (np.arange(200) < 120)


@pytest.mark.parametrize(
    "signal",
    [
        np.ma.masked_array(_sine(seconds=20), mask=GAP),
        np.ma.masked_array(np.round(_sine(seconds=20) * 100).astype(int), mask=GAP),
        np.where(GAP, pd.NA, _sine(seconds=20).astype(object)),
        np.where(GAP, None, _sine(seconds=20).astype(object)),
        np.where(GAP, pd.NA, _sine(seconds=20).astype(object)).tolist(),
        pd.Series(np.where(GAP, pd.NA, _sine(seconds=20).astype(object))),
    ],
    ids=["masked_float", "masked_int", "object_na", "object_none", "list_na", "object_series"],
)
def test_other_missing_value_representations(signal):
    with pytest.warns(UserWarning, match="missing values"):
        detection = _detect(signal)
    assert detection.cycles_.empty
    assert detection.signal_length_samples_ == 200
    assert np.isnan(_rate(detection))


def test_masked_array_without_masked_values():
    assert _rate(_detect(np.ma.masked_array(_sine()))) == pytest.approx(15)


@pytest.mark.parametrize(
    "signal",
    [
        _sine() + 1j,
        _sine() > 0,
        _sine().astype(str),
        pd.Series(_sine().astype(str)),
        pd.Series(_sine() > 0, dtype="boolean"),
        pd.Series(pd.date_range("2026-01-01", periods=10, freq="s")),
        pd.Series(pd.date_range("2026-01-01", periods=10, freq="s", tz="Europe/Berlin")),
        np.arange(10).astype("timedelta64[s]"),
        [0, 1, True, 0],
        np.array([0, 1 + 1j, 0], dtype=object),
        np.array([0, np.timedelta64(1, "s"), 0], dtype=object),
    ],
)
def test_non_real_signal(signal):
    with pytest.raises(ValueError, match="real numbers"):
        _detect(signal)


INVALID_SCALARS = [True, None, pd.NA, "10", 1j, np.timedelta64(10, "s"), pd.Timedelta("10s"), np.array([10.0])]


@pytest.mark.parametrize("value", INVALID_SCALARS)
def test_invalid_scalars(value):
    detection = _detect(_sine())
    with pytest.raises(ValueError, match="sampling_rate_hz"):
        _detect(_sine(), value)
    with pytest.raises(ValueError, match="sampling_rate_hz"):
        _rate(detection, value)
    with pytest.raises(ValueError, match="signal_length_samples"):
        RspRateExtraction().extract(cycles=detection.cycles_, sampling_rate_hz=10, signal_length_samples=value)
    for name in ["min_extrema_distance_s", "peak_threshold_factor", "peak_threshold_percentile"]:
        with pytest.raises(ValueError, match=name):
            RspCycleDetection(**{name: value}).extract(rsp=_sine(), sampling_rate_hz=10)


def test_numpy_scalars_are_valid():
    detection = _detect(_sine(), np.float32(10))
    result = RspRateExtraction().extract(
        cycles=detection.cycles_, sampling_rate_hz=np.int64(10), signal_length_samples=np.int64(400)
    )
    assert result.respiration_rate_bpm_ == pytest.approx(15)


@pytest.mark.parametrize(
    ("peaks", "troughs"),
    [
        ([2, 5], [1, 4]),
        ([2, 5], [6, 9]),
        ([1, 5], [1, 5]),
        ([1, 5], [6, 7]),
        ([5, 1], [6, 2]),
        # order violated across a missing position
        ([1, None, 3], [4, None, 6]),
        ([1 + 1j, 5 + 1j], [2, 6]),
        ([True, False], [2, 6]),
        (["1", "5"], [2, 6]),
        (pd.to_timedelta([1, 5], unit="s"), [2, 6]),
        (pd.to_datetime([1, 5], unit="s"), [2, 6]),
    ],
)
def test_impossible_cycle_tables(peaks, troughs):
    cycles = pd.DataFrame({"peak_sample": peaks, "trough_sample": troughs})
    with pytest.raises(ValueError, match="peak_sample|trough_sample|increasing"):
        RspRateExtraction().extract(cycles=cycles, sampling_rate_hz=10, signal_length_samples=10)


@pytest.mark.parametrize(
    "cycles",
    [
        None,
        {"peak_sample": [1, 5], "trough_sample": [2, 6]},
        pd.DataFrame([[1, 2, 2], [5, 6, 6]], columns=["peak_sample", "trough_sample", "trough_sample"]),
    ],
    ids=["none", "dict", "duplicate_column"],
)
def test_malformed_cycle_tables(cycles):
    with pytest.raises(ValueError, match="cycles"):
        RspRateExtraction().extract(cycles=cycles, sampling_rate_hz=10, signal_length_samples=10)
