"""Contract, compatibility and time-axis regression tests for #174."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from biopsykit.io import BaseRecording
from biopsykit.io.biopac import BiopacRecording
from biopsykit.io.eeg import MuseRecording
from biopsykit.io.fibion import FibionRecording
from biopsykit.io.psg import PSGRecording
from biopsykit.io.tfm import TFMRecording

START = pd.Timestamp("2026-03-29 00:59:59.500", tz="UTC")
TZ = "Europe/Berlin"
DEVICES = [BaseRecording, BiopacRecording, FibionRecording, PSGRecording, MuseRecording]


def _recording(cls) -> BaseRecording:
    # The intentionally irregular third sample distinguishes timestamps from a generated grid.
    seconds = [0.0, 0.5, 1.5]
    frame = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [4, 5, 6]})
    if cls is MuseRecording:
        return MuseRecording(frame.assign(timestamps=START.timestamp() + np.array(seconds)), tz=TZ)
    frame.index = seconds if cls in (BiopacRecording, FibionRecording) else [0, 1, 3]
    return cls({"a": frame[["a"]], "b": frame[["b"]]}, {"a": 2, "b": 2}, START, tz=TZ)


@pytest.mark.parametrize("cls", DEVICES)
def test_recording_contract(cls):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        recording = _recording(cls)
        rate = 250 if cls is MuseRecording else 2
        assert recording.sampling_rates_hz == {"a": rate, "b": rate}
        assert recording.sampling_rate_hz == rate
        assert recording.timezone == TZ
        assert isinstance(recording.start_time, pd.Timestamp)
        assert recording.start_time == START

        original = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [4, 5, 6]})
        expected = original.copy()
        expected.index = pd.RangeIndex(3, name="n_samples")
        pd.testing.assert_frame_equal(recording.data_as_df(), expected, check_exact=True)
        seconds = pd.Index([0.0, 0.5, 1.5])
        dates = START + pd.to_timedelta(seconds, unit="s")
        for mode, index in [
            ("time", seconds.rename("t")),
            ("utc", (seconds + START.timestamp()).rename("utc")),
            ("utc_datetime", dates.rename("date")),
            ("local_datetime", dates.tz_convert(TZ).rename(f"date ({TZ})")),
        ]:
            result = recording.data_as_df(index=mode, datastreams=["b", "a"])
            expected.index = index
            pd.testing.assert_frame_equal(result, expected[["b", "a"]], check_exact=True)
        assert list(recording.data_as_df(datastreams="a")) == ["a"]
        with pytest.raises(ValueError, match="missing"):
            recording.data_as_df(datastreams=["a", "missing"])
        with pytest.raises(ValueError, match="at least one"):
            recording.data_as_df(datastreams=[])
        with pytest.raises(ValueError, match="index"):
            recording.data_as_df(index="unsupported")


@pytest.mark.parametrize("cls", DEVICES[:-1])
def test_mixed_rates_use_selected_channel_rate(cls):
    streams = {"fast": pd.DataFrame({"a": [1, 2, 3]}), "slow": pd.DataFrame({"b": [4, 5]})}
    if cls in (BiopacRecording, FibionRecording):
        streams["fast"].index = [0.0, 0.25, 0.5]
        streams["slow"].index = [0.0, 0.5]
    streams["other"] = streams["slow"].rename(columns={"b": "c"})
    rates = {"fast": 4, "slow": 2, "other": 2}
    recording = cls(streams, rates, START)
    assert recording.sampling_rate_hz is None
    recording.sampling_rates_hz["fast"] = 2
    assert recording.sampling_rates_hz == rates
    with pytest.raises(ValueError, match="sampling rate"):
        recording.data_as_df()
    with pytest.raises(ValueError, match="sampling rate"):
        recording.data_as_df(datastreams=["fast", "slow"])
    fast = recording.data_as_df(datastreams="fast", index="time")
    assert fast.index.tolist() == [0.0, 0.25, 0.5]
    assert fast["a"].tolist() == [1, 2, 3]
    slow = recording.data_as_df(datastreams=["other", "slow"], index="utc_datetime")
    pd.testing.assert_frame_equal(
        slow,
        pd.DataFrame(
            {"c": [4, 5], "b": [4, 5]}, index=pd.DatetimeIndex([START, START + pd.Timedelta("0.5s")], name="date")
        ),
    )
    assert recording.sampling_rate_hz is None


@pytest.mark.parametrize("cls", [BiopacRecording, FibionRecording])
def test_elapsed_seconds_and_positional_start_override(cls):
    frame = pd.DataFrame({"x": [1, 2], "y": [3, 4]}, index=[0.0, 0.25])
    recording = cls({"acc": frame}, {"acc": 4})
    assert recording.start_time is None
    assert recording.sampling_rates_hz == {"acc": 4}
    with pytest.raises(ValueError, match="start time"):
        recording.data_as_df(index="utc")
    result = recording.data_as_df("acc", "utc", START)
    assert result.index.tolist() == [START.timestamp(), START.timestamp() + 0.25]
    assert list(result) == ["x", "y"]
    assert recording.start_time is None
    assert frame.index.name is None


@pytest.mark.parametrize("cls", [BiopacRecording, FibionRecording, PSGRecording])
def test_deprecated_names_preserve_types_and_warn_at_caller(cls):
    recording = cls({"ecg": pd.DataFrame({"ecg": [1, 2]})}, {"ecg": 2}, START)
    aliases = {"start_time_unix": START}
    if cls is PSGRecording:
        aliases = {"start_time_unix": START.timestamp(), "start_time_datetime": START, "sampling_rate": 2}
    for name, expected in aliases.items():
        with pytest.warns(FutureWarning, match=f"{name}.*version 1.0") as caught:
            actual = getattr(recording, name)
        assert type(actual) is type(expected)
        assert actual == expected
        assert [w.filename for w in caught] == [__file__]
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        assert recording.sampling_rate_hz_ecg == 2
        assert recording.ecg["ecg"].tolist() == [1, 2]


def test_psg_edf_rates_are_keyed_by_loaded_channel():
    pytest.importorskip("mne")
    path = Path(__file__).parents[1] / "test_data/fibion/ecg-synthetic.edf"
    recording = PSGRecording.from_edf_file(path)
    assert recording.sampling_rates_hz == {"ECG": 4}
    assert recording.sampling_rate_hz == recording.sampling_rate_hz_sampling_rate == 4
    pd.testing.assert_frame_equal(recording.data_as_df("time"), recording.data_as_df(index="time", datastreams="ECG"))


def test_muse_missing_timestamp_does_not_shift_origin():
    data = pd.DataFrame({"timestamps": [np.nan, 10.0], "TP9": [1, 2]})
    recording = MuseRecording(data)
    assert recording.start_time is None
    pd.testing.assert_index_equal(recording.data_as_df("utc").index, pd.Index([np.nan, 10.0], name="utc"))
    assert recording.data_as_df("time").index.isna().all()
    assert MuseRecording(data.iloc[:0]).start_time is None


def _cells(arrays):
    cells = np.empty(len(arrays), dtype=object)
    cells[:] = [np.asarray(array, dtype=float) for array in arrays]
    return cells


def _write_tfm(path, clock, names=("Start", "Ruhe", "Ruhe", "Ende"), n_ecg=(5, 4, 2)):
    """Write phases with 1000 Hz ECG and 500 Hz ICG. Like in real files, the first phase has one extra sample."""
    ecg = np.split(np.arange(sum(n_ecg), dtype=float), np.cumsum(n_ecg)[:-1])
    icg = [phase[::2] + 100 for phase in ecg]
    ecg[1][1] = np.nan
    raw = {"rawECG1": _cells(ecg), "rawECG2": _cells([-phase for phase in ecg]), "rawICG": _cells(icg)}
    interval = {"Name": np.array(names, dtype=object), "AbsTime": np.array(clock, dtype=object)}
    savemat(path, {"RAW_SIGNALS": raw, "IV": interval})
    return ecg, icg


# 4 ms after the start, then a pause until 1 s after the start
TFM_CLOCKS = [
    ("09:53:55.170", "09:53:55.174", "09:53:56.170", "09:53:56.172"),
    ("23:59:59.500", "23:59:59.504", "00:00:00.500", "00:00:00.502"),
]


@pytest.mark.parametrize("clock", TFM_CLOCKS)
def test_tfm_mat_joins_phases_on_one_time_axis(tmp_path, clock):
    path = tmp_path / "signals.mat"
    ecg, icg = _write_tfm(path, clock)
    recording = TFMRecording.from_mat_file(path)
    assert isinstance(recording, BaseRecording)
    assert recording.sampling_rates_hz == {"ecg_1": 1000, "ecg_2": 1000, "icg_der": 500}
    assert recording.sampling_rate_hz is None
    assert recording.start_time is None
    assert recording.timezone == TZ
    assert recording.phases == ["Start", "Ruhe", "Ruhe"]

    # the extra sample of the first phase (4 ms) is kept, the pause stays visible
    time = pd.Index([0, 0.001, 0.002, 0.003, 0.004, 0.004, 0.005, 0.006, 0.007, 1.0, 1.001], name="t")
    values = np.concatenate(ecg)
    expected = pd.DataFrame({"ecg_2": -values, "ecg_1": values}, index=time)
    result = recording.data_as_df(index="time", datastreams=["ecg_2", "ecg_1"])
    pd.testing.assert_frame_equal(result, expected)
    result = recording.data_as_df("time", datastreams="icg_der")
    time = pd.Index([0, 0.002, 0.004, 0.004, 0.006, 1.0], name="t")
    pd.testing.assert_frame_equal(result, pd.DataFrame({"icg_der": np.concatenate(icg)}, index=time))
    pd.testing.assert_index_equal(
        recording.data_as_df(datastreams="ecg_1").index, pd.RangeIndex(len(values), name="n_samples")
    )

    with pytest.raises(ValueError, match="sampling rate"):
        recording.data_as_df()
    with pytest.raises(ValueError, match="start time"):
        recording.data_as_df(index="utc", datastreams="ecg_1")


def test_tfm_phase_selection(tmp_path):
    path = tmp_path / "signals.mat"
    ecg, icg = _write_tfm(path, TFM_CLOCKS[0])
    recording = TFMRecording.from_mat_file(path)
    start = recording.data_as_df("time", datastreams="ecg_1", phase="Start")
    assert start["ecg_1"].tolist() == ecg[0].tolist()
    # names can repeat: both phases are returned, relative to the start of the recording
    rest = recording.data_as_df("time", datastreams="icg_der", phase="Ruhe")
    assert rest["icg_der"].tolist() == [*icg[1], *icg[2]]
    assert rest.index.tolist() == [0.004, 0.006, 1.0]
    for phase in ("Ende", "missing"):
        with pytest.raises(ValueError, match=f"Phase '{phase}' is not available"):
            recording.data_as_df(datastreams="ecg_1", phase=phase)


def test_tfm_mat_with_one_phase(tmp_path):
    path = tmp_path / "signals.mat"
    raw = {"rawECG1": [1, 2], "rawECG2": [3, 4], "rawICG": [5]}
    savemat(path, {"RAW_SIGNALS": raw})
    recording = TFMRecording.from_mat_file(path)
    assert recording.phases == []
    assert recording.data_as_df("time", datastreams="ecg_1")["ecg_1"].to_dict() == {0.0: 1, 0.001: 2}
    assert recording.data_as_df(datastreams="icg_der")["icg_der"].tolist() == [5]
    savemat(path, {"RAW_SIGNALS": raw, "IV": {"Name": "Ruhe", "AbsTime": "09:00:00.00"}})
    assert TFMRecording.from_mat_file(path).phases == ["Ruhe"]


def test_tfm_mat_rejects_inconsistent_phases(tmp_path):
    path = tmp_path / "signals.mat"
    _write_tfm(path, ["09:00:00.00"], names=["Start"])
    with pytest.raises(ValueError, match="number of phases"):
        TFMRecording.from_mat_file(path)
    cells = _cells([[1, 2], [3, 4]])
    savemat(path, {"RAW_SIGNALS": {"rawECG1": cells, "rawECG2": cells, "rawICG": cells}})
    with pytest.raises(ValueError, match="no phase information"):
        TFMRecording.from_mat_file(path)


def test_unknown_rate_and_start_are_not_inferred():
    recording = FibionRecording({"ecg": pd.DataFrame({"ecg": [1]})}, {"ecg": np.nan}, pd.NaT)
    assert recording.start_time is None
    assert recording.sampling_rate_hz is None
    assert recording.sampling_rates_hz == {"ecg": None}
    assert recording.data_as_df(index="time").index.tolist() == [0]


@pytest.mark.parametrize("cls", [BiopacRecording, FibionRecording, PSGRecording, TFMRecording])
def test_channel_named_like_metadata_is_still_available(cls):
    signal = pd.DataFrame({"start_time": [1, 2]})
    recording = cls({"start_time": signal}, {"start_time": 2})
    assert recording.start_time is None
    assert recording.sampling_rates_hz == {"start_time": 2}
    assert recording.data_as_df(datastreams="start_time")["start_time"].tolist() == [1, 2]
