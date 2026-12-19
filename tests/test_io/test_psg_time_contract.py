"""PSG time representations must preserve elapsed time and absolute instants."""

import numpy as np
import pandas as pd
import pytest


@pytest.mark.parametrize("datetime_index", [False, True])
def test_index_representations_agree_across_dst_and_preserve_input(datetime_index):
    from biopsykit.io.psg import PSGDataset

    start = pd.Timestamp("2026-03-29 00:59:59.5", tz="UTC")
    expected = start + pd.to_timedelta(np.arange(4) / 2, unit="s")
    raw = pd.DataFrame({"ECG": [1.0, 2.0, 3.0, 4.0]}, index=expected if datetime_index else None)
    original = raw.copy(deep=True)
    dataset = PSGDataset({"ECG": raw}, {"ECG": 2}, start_time=start)
    assert dataset.start_time_unix == pytest.approx(start.timestamp())
    pd.testing.assert_index_equal(dataset.data_as_df("utc_datetime").index, expected.rename("date"))
    np.testing.assert_allclose(dataset.data_as_df("time").index, [0, 0.5, 1, 1.5])
    np.testing.assert_allclose(dataset.data_as_df("utc").index, expected.as_unit("ns").asi8 / 1e9)
    local = dataset.data_as_df("local_datetime").index
    pd.testing.assert_index_equal(local.tz_convert("UTC"), expected.rename("date (Europe/Berlin)"))
    assert local[0].hour == 1 and local[1].hour == 3
    assert dataset.data_as_df().index.tolist() == [0, 1, 2, 3]
    pd.testing.assert_frame_equal(raw, original)


def test_naive_start_is_interpreted_in_the_recording_timezone():
    from biopsykit.io.psg import PSGDataset

    dataset = PSGDataset(
        {"ECG": pd.DataFrame({"ECG": [1.0, 2.0]})}, {"ECG": 2}, pd.Timestamp("2026-01-01 12:00:00"), tz="Europe/Berlin"
    )
    assert dataset.start_time_datetime == pd.Timestamp("2026-01-01 11:00:00", tz="UTC")


def test_missing_start_allows_relative_time_and_rejects_absolute_requests():
    from biopsykit.io.psg import PSGDataset

    dataset = PSGDataset({"ECG": pd.DataFrame({"ECG": [1.0, 2.0]})}, {"ECG": 2})
    np.testing.assert_allclose(dataset.data_as_df("time").index, [0, 0.5])
    with pytest.raises(ValueError, match="start time"):
        dataset.data_as_df("utc_datetime")


def test_incompatible_channel_rates_are_not_combined():
    from biopsykit.io.psg import PSGDataset

    dataset = PSGDataset({"A": pd.DataFrame({"A": [1, 2]}), "B": pd.DataFrame({"B": [3, 4]})}, {"A": 2, "B": 4})
    with pytest.raises(ValueError, match="sampling rate"):
        dataset.data_as_df()


def test_epochs_are_half_open_intervals_relative_to_recording_start():
    from biopsykit.io.psg import PSGDataset

    index = pd.Timestamp("2026-01-01 00:00:13", tz="UTC") + pd.to_timedelta([0, 14.9, 15, 29.9, 30, 60], unit="s")
    epochs, start = PSGDataset._generate_epochs(index)
    np.testing.assert_array_equal(epochs, [0, 0, 0, 0, 1, 2])
    assert start == index[0]


def test_real_mne_raw_data_reaches_utc_index_via_edf_entry_point(monkeypatch):
    mne = pytest.importorskip("mne")
    from biopsykit.io.psg import PSGDataset

    raw = mne.io.RawArray(
        np.array([[1.0, 2.0, 3.0, 4.0]]), mne.create_info(["ECG"], sfreq=2, ch_types=["ecg"]), verbose=False
    )
    start = pd.Timestamp("2026-01-01 12:00:00", tz="UTC")
    raw.set_meas_date(start.to_pydatetime())
    monkeypatch.setattr(mne.io, "read_raw_edf", lambda path: raw)
    dataset = PSGDataset.from_edf_file("recording.edf")
    assert dataset.start_time_datetime == start
    np.testing.assert_allclose(dataset.data_as_df("time").index, [0, 0.5, 1, 1.5])
    assert str(dataset.data_as_df("utc_datetime").index.tz) == "UTC"
