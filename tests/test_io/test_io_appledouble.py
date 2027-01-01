"""Tests that macOS AppleDouble files (``._<name>``) next to real data files are ignored by the folder loaders."""

import shutil
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from biopsykit.io.carwatch_logs import load_log_one_subject, load_logs_all_subjects
from biopsykit.io.ecg import load_hr_phase_dict_csv, load_hr_phase_dict_folder, write_hr_phase_dict_csv
from biopsykit.io.fibion import FibionRecording
from biopsykit.io.nilspod import load_folder_nilspod, load_synced_session_nilspod

from .test_psg_time_contract import _write_edf_plus

TEST_DATA = Path(__file__).parent.joinpath("../test_data")
JUNK = b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X        \x00\x02junk"


def _write_junk(path: Path) -> Path:
    path.write_bytes(JUNK)
    return path


def test_psg_ignores_appledouble_file(tmp_path):
    pytest.importorskip("mne")
    from biopsykit.io.psg import PSGRecording

    _write_edf_plus(tmp_path / "recording.edf", datetime(2026, 7, 1, 12, 0, 13))
    _write_junk(tmp_path / "._recording.edf")
    dataset = PSGRecording.from_edf_file(tmp_path, tz="Europe/Berlin")
    assert len(dataset.data_as_df()) == 380


def test_psg_only_appledouble_file_behaves_like_empty_folder(tmp_path):
    from biopsykit.io.psg import PSGRecording

    _write_junk(tmp_path / "._recording.edf")
    with pytest.raises(FileNotFoundError, match="No PSG files found"):
        PSGRecording.load_data_folder(tmp_path)


def test_nilspod_folder_ignores_appledouble_files(tmp_path):
    folder = tmp_path / "multi"
    shutil.copytree(TEST_DATA / "nilspod" / "multi_recordings", folder)
    expected, expected_fs = load_folder_nilspod(folder, legacy_support="warn")
    for f in list(folder.glob("*.bin")):
        _write_junk(folder / f"._{f.name}")
    actual, actual_fs = load_folder_nilspod(folder, legacy_support="warn")
    assert list(actual) == list(expected)
    assert actual_fs == expected_fs
    for key in expected:
        pd.testing.assert_frame_equal(actual[key], expected[key])


def test_nilspod_synced_session_ignores_appledouble_files(tmp_path):
    folder = tmp_path / "synced"
    shutil.copytree(TEST_DATA / "nilspod" / "synced_sample_session", folder)
    expected, expected_fs = load_synced_session_nilspod(folder, legacy_support="warn")
    for f in list(folder.glob("*.bin")):
        _write_junk(folder / f"._{f.name}")
    actual, actual_fs = load_synced_session_nilspod(folder, legacy_support="warn")
    pd.testing.assert_frame_equal(actual, expected)
    assert actual_fs == expected_fs


@pytest.mark.parametrize("loader", [load_folder_nilspod, load_synced_session_nilspod])
def test_nilspod_only_appledouble_files_behaves_like_empty_folder(tmp_path, loader):
    _write_junk(tmp_path / "._recording.bin")
    with pytest.raises(ValueError, match="No NilsPod files found"):
        loader(tmp_path, legacy_support="warn")


@pytest.mark.filterwarnings("ignore:The heart rate file.*:FutureWarning")
def test_hr_subject_folder_ignores_appledouble_files(tmp_path):
    folder = tmp_path / "hr"
    shutil.copytree(TEST_DATA / "load_hr_subject_dict_folder", folder)
    expected = load_hr_phase_dict_folder(folder, r"hr_result_(\w+).xlsx")
    _write_junk(folder / "._hr_result_Vp01.xlsx")
    assert list(load_hr_phase_dict_folder(folder, r"hr_result_(\w+).xlsx")) == list(expected)

    expected = load_hr_phase_dict_folder(folder, "hr_result_*.xlsx", "Vp*")
    _write_junk(folder / "Vp03" / "._hr_result_Vp03.xlsx")
    actual = load_hr_phase_dict_folder(folder, "hr_result_*.xlsx", "Vp*")
    assert list(actual) == list(expected)


@pytest.mark.filterwarnings("ignore:The heart rate file.*:FutureWarning")
def test_hr_subject_folder_only_appledouble_files_behaves_like_empty_folder(tmp_path):
    _write_junk(tmp_path / "._hr_result_Vp01.xlsx")
    with pytest.raises(FileNotFoundError):
        load_hr_phase_dict_folder(tmp_path, r"hr_result_(\w+).xlsx")


def test_hr_phase_dict_csv_folder_ignores_appledouble_files(tmp_path):
    phases = {
        "Baseline": pd.DataFrame({"heart_rate_bpm": [60.0, 61.0]}, index=pd.Index([0.0, 1.0], name="time")),
        "Stress": pd.DataFrame({"heart_rate_bpm": [80.0, 81.0]}, index=pd.Index([0.0, 1.0], name="time")),
    }
    write_hr_phase_dict_csv(phases, tmp_path, "hr_{}.csv")
    pattern = r"hr_(\w+).csv"
    expected = load_hr_phase_dict_csv(tmp_path, pattern, assert_format=False)
    _write_junk(tmp_path / "._hr_Baseline.csv")
    actual = load_hr_phase_dict_csv(tmp_path, pattern, assert_format=False)
    assert list(actual) == list(expected)
    for key in expected:
        pd.testing.assert_frame_equal(actual[key], expected[key])


def test_hr_phase_dict_csv_folder_only_appledouble_files_behaves_like_empty_folder(tmp_path):
    _write_junk(tmp_path / "._hr_Baseline.csv")
    with pytest.raises(ValueError, match="No csv files found"):
        load_hr_phase_dict_csv(tmp_path, r"hr_(\w+).csv")


def _write_log_csv(path: Path):
    path.write_text('1556000000000;app_start;{"a": 1}\n1556000001000;alarm_set;{"a": 2}\n')


def test_carwatch_logs_ignore_appledouble_files(tmp_path):
    subject = tmp_path / "AB12C"
    subject.mkdir()
    _write_log_csv(subject / "logs_AB12C.csv")
    expected = load_log_one_subject(subject)
    _write_junk(subject / "._logs_AB12C.csv")
    pd.testing.assert_frame_equal(load_log_one_subject(subject), expected)

    # junk files at the base folder level are neither subject folders nor csv log files
    _write_junk(tmp_path / "._AB12C")
    assert list(load_logs_all_subjects(tmp_path, return_df=False)) == ["AB12C"]


def test_carwatch_logs_base_folder_csv_and_zip_ignore_appledouble_files(tmp_path):
    csv_folder = tmp_path / "csv"
    csv_folder.mkdir()
    pd.DataFrame({"time": ["2019-04-23 06:13:20"], "action": ["app_start"]}).to_csv(
        csv_folder / "logs_AB12C.csv", sep=";", index=False
    )
    _write_junk(csv_folder / "._logs_AB12C.csv")
    assert list(load_logs_all_subjects(csv_folder, has_subject_folders=False, return_df=False)) == ["AB12C"]

    zip_folder = tmp_path / "zip"
    zip_folder.mkdir()
    _write_junk(zip_folder / "._logs_AB12C.zip")
    # a folder with only a junk zip file is treated like a folder without any log files
    assert load_logs_all_subjects(zip_folder, has_subject_folders=False, return_df=False) == {}


def test_fibion_folder_ignores_appledouble_files(tmp_path):
    pytest.importorskip("mne")
    shutil.copy(TEST_DATA / "fibion" / "ecg-synthetic.edf", tmp_path / "ecg-synthetic.edf")
    expected = FibionRecording.from_folder(tmp_path).ecg
    _write_junk(tmp_path / "._ecg-synthetic.edf")
    _write_junk(tmp_path / "._ecg-synthetic.csv")
    pd.testing.assert_frame_equal(FibionRecording.from_folder(tmp_path).ecg, expected)


def test_fibion_only_appledouble_files_behaves_like_empty_folder(tmp_path):
    _write_junk(tmp_path / "._ecg-synthetic.edf")
    with pytest.raises(ValueError, match="No .csv or .edf files found"):
        FibionRecording.from_folder(tmp_path)


def test_sleep_analyzer_folder_consistency_with_appledouble_files(tmp_path):
    # consistency test only: the glob pattern never matched ``._raw_...`` files, so this also passed before
    from biopsykit.io.sleep_analyzer import load_withings_sleep_analyzer_raw_folder

    _write_junk(tmp_path / "._raw_sleep-monitor_hr.csv")
    with pytest.raises(ValueError, match="No sleep analyzer raw files found"):
        load_withings_sleep_analyzer_raw_folder(tmp_path)


def test_nilspod_synced_session_matches_nilspodlib_selection_and_order(monkeypatch):
    from nilspodlib import SyncedSession

    folder = TEST_DATA / "nilspod" / "synced_sample_session"
    original_glob = Path.glob

    def reversed_glob(self, pattern, *args, **kwargs):
        # deterministic, non-sorted glob order, used by both nilspodlib and biopsykit
        return iter(sorted(original_glob(self, pattern, *args, **kwargs), reverse=True))

    monkeypatch.setattr(Path, "glob", reversed_glob)
    session = SyncedSession.from_folder_path(folder, legacy_support="warn", tz="Europe/Berlin").align_to_syncregion()
    expected = session.data_as_df(None, index="local_datetime", concat_df=True)
    actual, _ = load_synced_session_nilspod(folder, legacy_support="warn", timezone="Europe/Berlin")
    # the loader must preserve exactly the glob order (a sorting implementation would reverse it)
    assert list(actual.columns) == list(expected.columns)
    assert actual.iloc[0, 0] == expected.iloc[0, 0]
    pd.testing.assert_frame_equal(actual, expected, check_names=False)
    assert actual.columns.get_level_values(0).is_monotonic_decreasing


def test_nilspod_synced_session_filter_pattern_semantics(tmp_path):
    sub = tmp_path / "sub"
    shutil.copytree(TEST_DATA / "nilspod" / "synced_sample_session", sub)
    # recordings only in a subdirectory: the top-level check fails, even with a recursive pattern
    with pytest.raises(ValueError, match="No NilsPod files found in directory"):
        load_synced_session_nilspod(tmp_path, legacy_support="warn", filter_pattern="**/*.bin")
    # valid top-level recordings, but the custom pattern matches nothing: pattern-specific error
    with pytest.raises(ValueError, match=r'No files matching "no\*\.bin" where found in'):
        load_synced_session_nilspod(sub, legacy_support="warn", filter_pattern="no*.bin")


def test_carwatch_zip_with_export_folder_containing_only_appledouble_file(tmp_path):
    csv = tmp_path / "logs_AB12C.csv"
    _write_log_csv(csv)
    with zipfile.ZipFile(tmp_path / "logs_AB12C.zip", "w") as zf:
        zf.write(csv, "logs_AB12C.csv")
    csv.unlink()
    export_folder = tmp_path / "AB12C"
    export_folder.mkdir()
    _write_junk(export_folder / "._logs_AB12C.csv")
    result = load_log_one_subject(tmp_path / "logs_AB12C.zip")
    assert len(result) == 2
