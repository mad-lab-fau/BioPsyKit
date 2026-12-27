"""Requested PSG datastreams select channels by substring and are loaded completely or raise (#109)."""

import re
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from .test_psg_time_contract import _write_edf_plus

CHANNELS = ["ECG", "EEG Fpz", "EEG Cz", "EMG"]


@pytest.fixture
def raw_psg(monkeypatch):
    """Patch the EDF reader to return a four-channel recording (ECG/EEG/EEG/EMG types)."""
    mne = pytest.importorskip("mne")
    data = np.arange(16, dtype=float).reshape(4, 4)
    raw = mne.io.RawArray(
        data, mne.create_info(CHANNELS, sfreq=2, ch_types=["ecg", "eeg", "eeg", "emg"]), verbose=False
    )
    raw.set_meas_date(pd.Timestamp("2026-01-01 12:00:00", tz="UTC").to_pydatetime())
    monkeypatch.setattr(mne.io, "read_raw_edf", lambda path: raw)
    return data


def _folder_with_edf(tmp_path):
    (tmp_path / "recording.edf").touch()
    return tmp_path


def _load(method, tmp_path, datastreams):
    from biopsykit.io.psg import PSGRecording

    if method == "load_data":
        data_dict, _, _ = PSGRecording.load_data(tmp_path / "recording.edf", datastreams)
        return data_dict
    if method == "load_data_folder":
        data_dict, _, _ = PSGRecording.load_data_folder(_folder_with_edf(tmp_path), datastreams)
        return data_dict
    if method == "from_edf_file":
        return PSGRecording.from_edf_file(tmp_path / "recording.edf", datastreams)._data
    return PSGRecording.from_edf_file(_folder_with_edf(tmp_path), datastreams)._data


METHODS = ["load_data", "load_data_folder", "from_edf_file", "from_edf_file_folder"]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "datastreams, expected",
    [
        (None, CHANNELS),
        (["EMG", "ECG"], ["EMG", "ECG"]),
        ("EEG Fpz", ["EEG Fpz"]),
        (("ECG",), ["ECG"]),
        # substring selection like DataFrame.filter(like=...)
        ("EEG", ["EEG Fpz", "EEG Cz"]),
        (["EMG", "EEG"], ["EMG", "EEG Fpz", "EEG Cz"]),
        (["EEG", "EEG Cz"], ["EEG Fpz", "EEG Cz"]),
        ("E", CHANNELS),
    ],
)
def test_available_datastreams_are_loaded_completely(raw_psg, tmp_path, method, datastreams, expected):
    data_dict = _load(method, tmp_path, datastreams)
    assert list(data_dict) == expected
    for name in expected:
        assert list(data_dict[name].columns) == [name]
        np.testing.assert_array_equal(data_dict[name][name].to_numpy(), raw_psg[CHANNELS.index(name)])


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "datastreams, missing",
    [
        (["ECG", "absent"], ["absent"]),
        (["absent", "ECG", "also absent"], ["absent", "also absent"]),
        (["absent"], ["absent"]),
        ("absent", ["absent"]),
        # matching is case-sensitive
        (["eeg"], ["eeg"]),
        (["ecg", "EMG"], ["ecg"]),
    ],
)
def test_missing_datastreams_raise_and_list_available_ones(raw_psg, tmp_path, method, datastreams, missing):
    with pytest.raises(ValueError, match=re.escape(f"Datastreams {missing} not found")) as error:
        _load(method, tmp_path, datastreams)
    assert f"Available datastreams: {CHANNELS}" in str(error.value)


def test_missing_datastream_raises_without_printing(raw_psg, tmp_path, capsys):
    with pytest.raises(ValueError, match="absent"):
        _load("load_data", tmp_path, ["ECG", "absent"])
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("folder", [False, True])
def test_real_edf_missing_datastream_raises(tmp_path, folder):
    pytest.importorskip("mne")
    from biopsykit.io.psg import PSGRecording

    path = tmp_path / "recording.edf"
    _write_edf_plus(path, datetime(2026, 7, 1, 12, 0, 13))
    target = tmp_path if folder else path

    dataset = PSGRecording.from_edf_file(target, ["ECG"])
    assert dataset.channels == ["ECG"]
    np.testing.assert_allclose(dataset.ECG["ECG"], np.arange(380) * 1e-6, rtol=0, atol=1e-15)

    with pytest.raises(ValueError, match=re.escape("Datastreams ['EEG'] not found in recording.edf")):
        PSGRecording.from_edf_file(target, ["ECG", "EEG"])


@pytest.mark.parametrize("method", METHODS)
def test_empty_datastreams_raise(raw_psg, tmp_path, method):
    with pytest.raises(ValueError, match="must not be empty"):
        _load(method, tmp_path, [])


@pytest.mark.parametrize("datastreams", [[0], ["ECG", 1]])
def test_non_string_datastreams_raise(raw_psg, tmp_path, datastreams):
    with pytest.raises(ValueError, match="must be strings"):
        _load("load_data", tmp_path, datastreams)
