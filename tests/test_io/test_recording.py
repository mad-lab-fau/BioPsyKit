"""Contract, compatibility and time-axis regression tests for #174."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from biopsykit.io import BaseRecording, Recording, RecordingMetadata
from biopsykit.io.biopac import BiopacRecording
from biopsykit.io.eeg import MuseRecording
from biopsykit.io.fibion import FibionRecording
from biopsykit.io.psg import PSGRecording
from biopsykit.io.tfm import TFMRecording

START = pd.Timestamp("2026-03-29 00:59:59.500", tz="UTC")
TZ = "Europe/Berlin"
DEVICES = [BaseRecording, BiopacRecording, FibionRecording, PSGRecording, MuseRecording]


def _recording(cls) -> Recording:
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


def _check_unknown_metadata(recording: RecordingMetadata):
    assert recording.sampling_rates_hz == {"ecg_1": None, "ecg_2": None, "icg_der": None}
    assert recording.sampling_rate_hz is None
    assert recording.start_time is None
    assert recording.timezone == TZ


def test_tfm_mat_preserves_raw_signals_without_inventing_metadata(tmp_path):
    path = tmp_path / "signals.mat"
    raw = {"rawECG1": [1, 2], "rawECG2": [3, 4], "rawICG": [5, 6, 7]}
    savemat(path, {"RAW_SIGNALS": raw})
    recording = TFMRecording.from_mat_file(path)
    _check_unknown_metadata(recording)
    assert isinstance(recording.data_as_df(), dict)
    for name, key in recording.CHANNEL_MAPPING.items():
        np.testing.assert_array_equal(recording.data_as_df()[name], raw[key])


@pytest.mark.parametrize("rates, expected", [({"a": 2}, None), ({"a": 2, "b": 4}, None), ({"a": 2, "b": 2}, 2)])
def test_tfm_known_rates(rates, expected):
    recording = TFMRecording({"a": pd.DataFrame(), "b": pd.DataFrame()}, rates)
    assert recording.sampling_rate_hz == expected
    assert recording.sampling_rates_hz == {"a": 2, "b": rates.get("b")}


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
    if cls is TFMRecording:
        assert recording.data_as_df()["start_time"] is signal
    else:
        assert recording.data_as_df(datastreams="start_time")["start_time"].tolist() == [1, 2]
