"""PSG time representations must preserve elapsed time and absolute instants."""

import os
import subprocess
import sys
from datetime import datetime, timezone
from textwrap import dedent

import numpy as np
import pandas as pd
import pytest


def _assert_unix_index(dataset, expected_start, elapsed):
    assert dataset.start_time_unix == pytest.approx(expected_start, rel=0, abs=2.5e-7)
    index = dataset.data_as_df("utc").index
    assert index.dtype == np.dtype("float64")
    np.testing.assert_allclose(index, expected_start + np.asarray(elapsed), rtol=0, atol=2.5e-7)


def _write_edf_plus(path, start):
    """Write 95 one-second records with an ECG and EDF+ timekeeping annotations."""
    fields = [
        ("0", 8),
        ("X X X X", 80),
        (f"Startdate {start:%d-%b-%Y} X X X", 80),
        (start.strftime("%d.%m.%y"), 8),
        (start.strftime("%H.%M.%S"), 8),
        ("768", 8),
        ("EDF+C", 44),
        ("95", 8),
        ("1", 8),
        ("2", 4),
    ]
    signal_fields = [
        (("ECG", "EDF Annotations"), 16),
        (("", ""), 80),
        (("uV", ""), 8),
        (("-32768", "-1"), 8),
        (("32767", "1"), 8),
        (("-32768", "-32768"), 8),
        (("32767", "32767"), 8),
        (("", ""), 80),
        (("4", "32"), 8),
        (("", ""), 32),
    ]
    fields.extend((value, width) for values, width in signal_fields for value in values)
    header = b"".join(value.encode("ascii").ljust(width, b" ") for value, width in fields)
    assert len(header) == 768
    with path.open("wb") as file:
        file.write(header)
        for second in range(95):
            file.write(np.arange(second * 4, second * 4 + 4, dtype="<i2").tobytes())
            file.write(f"+{second}\x14\x14\x00".encode("ascii").ljust(64, b"\x00"))


@pytest.mark.parametrize("datetime_index", [False, True])
def test_index_representations_agree_across_dst_and_preserve_input(datetime_index):
    from biopsykit.io.psg import PSGRecording

    start = pd.Timestamp("2026-03-29 00:59:59.5", tz="UTC")
    expected = start + pd.to_timedelta(np.arange(4) / 2, unit="s")
    raw = pd.DataFrame({"ECG": [1.0, 2.0, 3.0, 4.0]}, index=expected if datetime_index else None)
    original = raw.copy(deep=True)
    dataset = PSGRecording({"ECG": raw}, {"ECG": 2}, start_time=start)
    expected_unix = datetime(2026, 3, 29, 0, 59, 59, 500000, tzinfo=timezone.utc).timestamp()
    _assert_unix_index(dataset, expected_unix, [0, 0.5, 1, 1.5])
    pd.testing.assert_index_equal(dataset.data_as_df("utc_datetime").index, expected.rename("date"))
    np.testing.assert_allclose(dataset.data_as_df("time").index, [0, 0.5, 1, 1.5])
    local = dataset.data_as_df("local_datetime").index
    pd.testing.assert_index_equal(local.tz_convert("UTC"), expected.rename("date (Europe/Berlin)"))
    assert local[0].hour == 1 and local[1].hour == 3
    assert dataset.data_as_df().index.tolist() == [0, 1, 2, 3]
    pd.testing.assert_frame_equal(raw, original)


def test_naive_start_is_interpreted_in_the_recording_timezone():
    from biopsykit.io.psg import PSGRecording

    dataset = PSGRecording(
        {"ECG": pd.DataFrame({"ECG": [1.0, 2.0]})}, {"ECG": 2}, pd.Timestamp("2026-01-01 12:00:00"), tz="Europe/Berlin"
    )
    assert dataset.start_time_datetime == pd.Timestamp("2026-01-01 11:00:00", tz="UTC")


def test_missing_start_allows_relative_time_and_rejects_absolute_requests():
    from biopsykit.io.psg import PSGRecording

    dataset = PSGRecording({"ECG": pd.DataFrame({"ECG": [1.0, 2.0]})}, {"ECG": 2})
    np.testing.assert_allclose(dataset.data_as_df("time").index, [0, 0.5])
    with pytest.raises(ValueError, match="start time"):
        dataset.data_as_df("utc_datetime")


def test_incompatible_channel_rates_are_not_combined():
    from biopsykit.io.psg import PSGRecording

    dataset = PSGRecording({"A": pd.DataFrame({"A": [1, 2]}), "B": pd.DataFrame({"B": [3, 4]})}, {"A": 2, "B": 4})
    with pytest.raises(ValueError, match="sampling rate"):
        dataset.data_as_df()


@pytest.mark.parametrize("rate", [0, -2, np.nan, np.inf])
def test_invalid_sampling_rates_raise_value_error(rate):
    from biopsykit.io.psg import PSGRecording

    dataset = PSGRecording({"ECG": pd.DataFrame({"ECG": [1, 2]})}, {"ECG": rate})
    with pytest.raises(ValueError, match="sampling rate must be finite and greater than zero"):
        dataset.data_as_df("time")


@pytest.mark.parametrize("datetime_index", [False, True])
def test_missing_index_coordinates_remain_nan_in_unix_output(datetime_index):
    from biopsykit.io.psg import PSGRecording

    start = pd.Timestamp("2026-01-01 12:00:13.125", tz="UTC")
    index = pd.DatetimeIndex([start, pd.NaT, start + pd.Timedelta(seconds=1)]) if datetime_index else [0, np.nan, 2]
    dataset = PSGRecording({"ECG": pd.DataFrame({"ECG": [1, 2, 3]}, index=index)}, {"ECG": 2}, start)
    expected_start = datetime(2026, 1, 1, 12, 0, 13, 125000, tzinfo=timezone.utc).timestamp()
    _assert_unix_index(dataset, expected_start, [0, np.nan, 1])


@pytest.mark.parametrize("tz", [None, "UTC"])
def test_empty_datetime_index_without_start(tz):
    from biopsykit.io.psg import PSGRecording

    raw = pd.DataFrame({"ECG": []}, index=pd.DatetimeIndex([], tz=tz))
    dataset = PSGRecording({"ECG": raw}, {"ECG": 2})
    for mode in (None, "time", "utc", "utc_datetime", "local_datetime"):
        assert dataset.data_as_df(mode).empty
    assert dataset.data_as_df("utc").index.dtype == np.dtype("float64")
    assert str(dataset.data_as_df("utc_datetime").index.tz) == "UTC"
    epochs, start = PSGRecording._generate_epochs(raw.index)
    assert len(epochs) == 0
    assert start is None


def test_missing_first_timestamp_requires_explicit_elapsed_time_origin():
    from biopsykit.io.psg import PSGRecording

    start = pd.Timestamp("2026-01-01 12:00:00", tz="UTC")
    index = pd.DatetimeIndex([pd.NaT, start + pd.Timedelta(seconds=1)])
    raw = pd.DataFrame({"ECG": [1, 2]}, index=index)
    dataset = PSGRecording({"ECG": raw}, {"ECG": 1})
    with pytest.raises(ValueError, match="Cannot determine elapsed-time origin"):
        dataset.data_as_df("time")
    pd.testing.assert_index_equal(dataset.data_as_df("utc_datetime").index, index.rename("date"))

    dataset = PSGRecording({"ECG": raw}, {"ECG": 1}, start_time=start)
    np.testing.assert_allclose(dataset.data_as_df("time").index, [np.nan, 1])


def test_epochs_are_half_open_intervals_relative_to_recording_start():
    from biopsykit.io.psg import PSGRecording

    index = pd.Timestamp("2026-01-01 00:00:13", tz="UTC") + pd.to_timedelta([0, 14.9, 15, 29.9, 30, 60], unit="s")
    epochs, start = PSGRecording._generate_epochs(index)
    np.testing.assert_array_equal(epochs, [0, 0, 0, 0, 1, 2])
    assert start == index[0]


def test_real_mne_raw_data_reaches_utc_index_via_edf_entry_point(monkeypatch):
    mne = pytest.importorskip("mne")
    from biopsykit.io.psg import PSGRecording

    raw = mne.io.RawArray(
        np.array([[1.0, 2.0, 3.0, 4.0]]), mne.create_info(["ECG"], sfreq=2, ch_types=["ecg"]), verbose=False
    )
    start = pd.Timestamp("2026-01-01 12:00:00.125", tz="UTC")
    raw.set_meas_date(start.to_pydatetime())
    monkeypatch.setattr(mne.io, "read_raw_edf", lambda path: raw)
    dataset = PSGRecording.from_edf_file("recording.edf")
    assert dataset.start_time_datetime == start
    expected_unix = datetime(2026, 1, 1, 12, 0, 0, 125000, tzinfo=timezone.utc).timestamp()
    _assert_unix_index(dataset, expected_unix, [0, 0.5, 1, 1.5])
    np.testing.assert_allclose(dataset.data_as_df("time").index, [0, 0.5, 1, 1.5])
    assert str(dataset.data_as_df("utc_datetime").index.tz) == "UTC"


@pytest.mark.parametrize("month, utc_hour", [(1, 11), (7, 10)])
@pytest.mark.parametrize("folder", [False, True])
def test_real_edf_header_clock_is_local_time(tmp_path, month, utc_hour, folder):
    pytest.importorskip("mne")
    from biopsykit.io.psg import PSGRecording

    path = tmp_path / "recording.edf"
    header_clock = datetime(2026, month, 1, 12, 0, 13)
    _write_edf_plus(path, header_clock)
    dataset = PSGRecording.from_edf_file(str(tmp_path if folder else path), tz="Europe/Berlin")
    expected_start = datetime(2026, month, 1, utc_hour, 0, 13, tzinfo=timezone.utc)
    elapsed = np.arange(380) / 4
    expected_index = pd.Timestamp(expected_start) + pd.to_timedelta(elapsed, unit="s")
    assert dataset.start_time_datetime == expected_start
    pd.testing.assert_index_equal(dataset.data_as_df("utc_datetime").index, expected_index.rename("date"))
    assert dataset.data_as_df("local_datetime").index[0].tz_localize(None) == header_clock
    _assert_unix_index(dataset, expected_start.timestamp(), elapsed)
    np.testing.assert_allclose(dataset.data_as_df()["ECG"], np.arange(380) * 1e-6, rtol=0, atol=1e-15)
    epochs, _ = PSGRecording._generate_epochs(dataset.ECG.index)
    np.testing.assert_array_equal(np.bincount(epochs), [120, 120, 120, 20])


def test_edf_header_timezone_can_be_utc(tmp_path):
    pytest.importorskip("mne")
    from biopsykit.io.psg import PSGRecording

    path = tmp_path / "recording.edf"
    _write_edf_plus(path, datetime(2026, 7, 1, 12, 0, 13))
    dataset = PSGRecording.from_edf_file(path, tz=None)
    assert dataset.start_time_datetime == datetime(2026, 7, 1, 12, 0, 13, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    "header_clock, reason", [("2026-03-29 02:30:00", "nonexistent"), ("2026-10-25 02:30:00", "ambiguous")]
)
def test_edf_header_clock_requires_unambiguous_local_time(tmp_path, header_clock, reason):
    pytest.importorskip("mne")
    from biopsykit.io.psg import PSGRecording

    path = tmp_path / "recording.edf"
    _write_edf_plus(path, datetime.fromisoformat(header_clock))
    with pytest.raises(
        ValueError, match=f"EDF header clock {header_clock} is {reason} in recording timezone 'Europe/Berlin'"
    ):
        PSGRecording.from_edf_file(path, tz="Europe/Berlin")


def test_mne_is_imported_only_for_edf_loading():
    code = dedent(
        """\
        import sys
        from importlib.abc import MetaPathFinder

        class BlockMNE(MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "mne" or fullname.startswith("mne."):
                    raise ModuleNotFoundError("MNE blocked for this test")

        sys.meta_path.insert(0, BlockMNE())
        from biopsykit.io.psg import PSGRecording
        assert "mne" not in sys.modules
        try:
            PSGRecording.from_edf_file("recording.edf")
        except ImportError as error:
            assert "biopsykit[mne]" in str(error)
        else:
            raise AssertionError("EDF loading should require MNE")
        """
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


@pytest.mark.parametrize("datetime_index", [False, True])
@pytest.mark.parametrize("mode", ["time", "utc", "utc_datetime", "local_datetime"])
def test_missing_time_point_only_affects_its_own_sample(datetime_index, mode):
    from biopsykit.io.psg import PSGRecording

    start = pd.Timestamp("2026-01-01 12:00:00", tz="UTC")
    if datetime_index:
        index = pd.DatetimeIndex([start, pd.NaT, start + pd.Timedelta(seconds=1), start + pd.Timedelta(seconds=1.5)])
    else:
        index = [0, np.nan, 2, 3]
    raw = pd.DataFrame({"ECG": [10.0, 20.0, 30.0, 40.0]}, index=index)
    dataset = PSGRecording({"ECG": raw}, {"ECG": 2}, start)
    result = dataset.data_as_df(mode)
    np.testing.assert_array_equal(result["ECG"].to_numpy(), raw["ECG"].to_numpy())
    index_values = result.index
    if mode in ("time", "utc"):
        offset = start.timestamp() if mode == "utc" else 0
        np.testing.assert_allclose(index_values, offset + np.array([0, np.nan, 1, 1.5]), rtol=0, atol=2.5e-7)
    else:
        assert list(index_values.isna()) == [False, True, False, False]
        assert index_values[[0, 2, 3]].tolist() == [
            start,
            start + pd.Timedelta(seconds=1),
            start + pd.Timedelta(seconds=1.5),
        ]


@pytest.mark.parametrize("with_missing", [False, True])
def test_epochs_are_nullable_int64_and_missing_samples_are_na(with_missing):
    from biopsykit.io.psg import PSGRecording

    start = pd.Timestamp("2026-01-01 00:00:13", tz="UTC")
    seconds = [0, 14.9, np.nan if with_missing else 15, 29.9, 30, 60]
    index = start + pd.to_timedelta(seconds, unit="s")
    epochs, _ = PSGRecording._generate_epochs(index)
    assert epochs.dtype == pd.Int64Dtype()
    expected = [0, 0, pd.NA if with_missing else 0, 0, 1, 2]
    assert epochs.tolist() == expected


def test_empty_epochs_are_int64():
    from biopsykit.io.psg import PSGRecording

    epochs, start = PSGRecording._generate_epochs(pd.DatetimeIndex([], tz="UTC"))
    assert epochs.dtype == pd.Int64Dtype()
    assert len(epochs) == 0
    assert start is None


def test_epoch_counts_at_4_hz_are_unchanged():
    from biopsykit.io.psg import PSGRecording

    index = pd.Timestamp("2026-01-01 12:00:13.125", tz="UTC") + pd.to_timedelta(np.arange(380) / 4, unit="s")
    epochs, _ = PSGRecording._generate_epochs(index)
    assert pd.Series(epochs).value_counts(sort=False).sort_index().tolist() == [120, 120, 120, 20]


@pytest.mark.parametrize(
    "header_clock, option, expected_utc",
    [
        ("2026-10-25 02:30:00", "dst", "2026-10-25 00:30:00"),
        ("2026-10-25 02:30:00", "standard", "2026-10-25 01:30:00"),
        ("2026-03-29 02:30:00", "shift_forward", "2026-03-29 01:00:00"),
        ("2026-03-29 02:30:00", "shift_backward", "2026-03-29 00:59:59.999999"),
    ],
)
def test_edf_header_clock_dst_resolution_options(tmp_path, header_clock, option, expected_utc):
    pytest.importorskip("mne")
    from biopsykit.io.psg import PSGRecording

    kwarg = "edf_clock_ambiguous" if option in ("dst", "standard") else "edf_clock_nonexistent"
    path = tmp_path / "recording.edf"
    _write_edf_plus(path, datetime.fromisoformat(header_clock))
    expected = pd.Timestamp(expected_utc, tz="UTC")
    dataset = PSGRecording.from_edf_file(path, tz="Europe/Berlin", **{kwarg: option})
    assert dataset.start_time_datetime == expected
    # also reachable via the other public loaders
    raw, _ = PSGRecording.load_data_raw(path, tz="Europe/Berlin", **{kwarg: option})
    assert pd.Timestamp(raw.info["meas_date"]) == expected
    _, _, start = PSGRecording.load_data(path, tz="Europe/Berlin", **{kwarg: option})
    assert start == expected
    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "recording.edf").write_bytes(path.read_bytes())
    _, _, start = PSGRecording.load_data_folder(folder, tz="Europe/Berlin", **{kwarg: option})
    assert start == expected


def test_edf_header_clock_dst_options_do_not_change_unambiguous_clocks(tmp_path):
    pytest.importorskip("mne")
    from biopsykit.io.psg import PSGRecording

    path = tmp_path / "recording.edf"
    _write_edf_plus(path, datetime(2026, 7, 1, 12, 0, 13))
    dataset = PSGRecording.from_edf_file(path, edf_clock_ambiguous="standard", edf_clock_nonexistent="shift_backward")
    assert dataset.start_time_datetime == pd.Timestamp("2026-07-01 10:00:13", tz="UTC")


@pytest.mark.parametrize(
    "kwargs, name",
    [
        ({"edf_clock_ambiguous": "NaT"}, "edf_clock_ambiguous"),
        ({"edf_clock_nonexistent": "NaT"}, "edf_clock_nonexistent"),
    ],
)
def test_invalid_dst_options_raise_value_error(tmp_path, kwargs, name):
    from biopsykit.io.psg import PSGRecording

    with pytest.raises(ValueError, match=f"{name} must be one of"):
        PSGRecording.load_data_raw(tmp_path / "recording.edf", **kwargs)


def test_epochs_with_leading_missing_time_require_an_origin():
    from biopsykit.io.psg import PSGRecording

    start = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")
    index = pd.DatetimeIndex([pd.NaT, start + pd.Timedelta(seconds=10), start + pd.Timedelta(seconds=40)])
    with pytest.raises(ValueError, match="Cannot determine elapsed-time origin"):
        PSGRecording._generate_epochs(index)
    epochs, origin = PSGRecording._generate_epochs(index, origin=start)
    assert epochs.tolist() == [pd.NA, 0, 1]
    assert origin == start
    with pytest.raises(ValueError, match="Cannot determine elapsed-time origin"):
        PSGRecording._create_dt_index(None, np.array([np.nan, 1.0]))


def test_epoch_origin_is_the_recording_start_in_the_public_path():
    from biopsykit.io.psg import PSGRecording

    start = pd.Timestamp("2026-01-01 12:00:13.125", tz="UTC")
    times = np.arange(380) / 4
    index, epochs, origin = PSGRecording._create_dt_index(start, times)
    assert origin == start == index[0]
    expected, _ = PSGRecording._generate_epochs(index)
    assert epochs.tolist() == expected.tolist()


@pytest.mark.parametrize("kwargs", [{"edf_clock_ambiguous": "NaT"}, {"edf_clock_nonexistent": "NaT"}])
@pytest.mark.parametrize("method", ["load_data_folder", "from_edf_file"])
def test_invalid_dst_options_raise_before_folder_checks(tmp_path, kwargs, method):
    from biopsykit.io.psg import PSGRecording

    for path in (tmp_path, tmp_path / "does_not_exist"):
        with pytest.raises(ValueError, match="must be one of"):
            getattr(PSGRecording, method)(path, **kwargs)
