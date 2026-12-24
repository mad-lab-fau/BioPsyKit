from contextlib import contextmanager
from pathlib import Path

import warnings

import numpy as np
import pandas as pd
import pytest

from biopsykit.io.ecg import (
    load_hr_phase_dict,
    load_hr_phase_dict_csv,
    load_hr_phase_dict_folder,
    load_rpeak_phase_dict,
    write_hr_phase_dict,
    write_hr_phase_dict_csv,
    write_rpeak_phase_dict,
)
from biopsykit.utils.dtypes import is_hr_phase_dict
from biopsykit.utils.exceptions import FileExtensionError, ValidationError

TEST_FILE_PATH = Path(__file__).parent.joinpath("../test_data")


@contextmanager
def does_not_raise():
    yield


def hr_phase_dict_correct():
    phases = ["phase1", "phase2", "phase3"]
    df = pd.DataFrame(columns=["heart_rate_bpm"], index=pd.Index(range(5), name="time"))
    hr_phase_dict = dict.fromkeys(phases, df)
    return hr_phase_dict


def hr_phase_dict_datetimeindex_correct():
    phases = ["phase1", "phase2", "phase3"]
    df = pd.DataFrame(
        columns=["heart_rate_bpm"],
        index=pd.DatetimeIndex(
            pd.to_datetime(["00:01 12.02.2021", "00:02 12.02.2021", "00:03 12.02.2021", "00:04 12.02.2021"]),
            name="time",
        ),
    )
    hr_phase_dict = dict.fromkeys(phases, df)
    return hr_phase_dict


def hr_phase_dict_none():
    return None


def hr_phase_dict_wrong_col_name():
    phases = ["phase1", "phase2", "phase3"]
    df = pd.DataFrame(columns=["hr"], index=range(5))
    hr_phase_dict = dict.fromkeys(phases, df)
    return hr_phase_dict


def hr_phase_dict_too_many_columns():
    phases = ["phase1", "phase2", "phase3"]
    df = pd.DataFrame(columns=["heart_rate_bpm", "test"], index=range(5))
    hr_phase_dict = dict.fromkeys(phases, df)
    return hr_phase_dict


def hr_phase_dict_wrong_col_index():
    phases = ["phase1", "phase2", "phase3"]
    df = pd.DataFrame(
        columns=pd.MultiIndex.from_product([["hr"], [1, 2, 3]], names=["heart_rate_bpm", "number"]), index=range(5)
    )
    hr_phase_dict = dict.fromkeys(phases, df)
    return hr_phase_dict


def hr_phase_dict_wrong_index_name():
    phases = ["phase1", "phase2", "phase3"]
    index = pd.Index(range(5), name="Time")
    df = pd.DataFrame(columns=["heart_rate_bpm"], index=index)
    hr_phase_dict = dict.fromkeys(phases, df)
    return hr_phase_dict


def hr_phase_dict_wrong_index_levels():
    phases = ["phase1", "phase2", "phase3"]
    index = pd.MultiIndex.from_product([["phase1"], range(5)], names=["Phase", "Time"])
    df = pd.DataFrame(columns=["heart_rate_bpm"], index=index)
    hr_phase_dict = dict.fromkeys(phases, df)
    return hr_phase_dict


class TestIoEcg:
    @pytest.mark.parametrize(
        ("input_data", "expected"),
        [
            (hr_phase_dict_none(), pytest.raises(ValidationError)),
            (hr_phase_dict_wrong_col_name(), pytest.raises(ValidationError)),
            (hr_phase_dict_too_many_columns(), pytest.raises(ValidationError)),
            (hr_phase_dict_wrong_col_index(), pytest.raises(ValidationError)),
            (hr_phase_dict_wrong_index_name(), pytest.raises(ValidationError)),
            (hr_phase_dict_wrong_index_levels(), pytest.raises(ValidationError)),
            (hr_phase_dict_correct(), does_not_raise()),
        ],
        ids=[
            "none",
            "wrong_col_names",
            "too_many_cols",
            "wrong_col_idx",
            "wrong_idx_name",
            "wrong_idx_levels",
            "correct",
        ],
    )
    def test_check_data_format_invalid_exception(self, input_data, expected):
        with expected:
            is_hr_phase_dict(data=input_data, raise_exception=True)

    @pytest.mark.parametrize(
        ("input_data", "expected"),
        [
            (hr_phase_dict_none(), False),
            (hr_phase_dict_wrong_col_name(), False),
            (hr_phase_dict_too_many_columns(), False),
            (hr_phase_dict_wrong_col_index(), False),
            (hr_phase_dict_wrong_index_name(), False),
            (hr_phase_dict_wrong_index_levels(), False),
            (hr_phase_dict_correct(), True),
        ],
        ids=[
            "none",
            "wrong_col_names",
            "too_many_cols",
            "wrong_col_idx",
            "wrong_idx_name",
            "wrong_idx_levels",
            "correct",
        ],
    )
    def test_check_data_format_invalid_bool(self, input_data, expected):
        assert is_hr_phase_dict(data=input_data, raise_exception=False) == expected

    @pytest.mark.parametrize(
        ("filename", "expected"),
        [
            ("hr_result.xlsx", does_not_raise()),
            ("hr_result_wrong_format.xlsx", pytest.raises(ValidationError)),
            ("abc.xlsx", pytest.raises(FileNotFoundError)),
        ],
    )
    def test_load_hr_subject_dict(self, filename, expected):
        with expected, warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            load_hr_phase_dict(TEST_FILE_PATH.joinpath(filename))

    @pytest.mark.parametrize(
        ("base_path", "filename", "expected"),
        [
            ("load_hr_subject_dict_folder", r"hr_result_(\w+).xlsx", does_not_raise()),
            ("load_hr_subject_dict_folder", "ecg_result.xlsx", pytest.raises(FileNotFoundError)),
            ("test", r"hr_result_(\w+).xlsx", pytest.raises(FileNotFoundError)),
        ],
    )
    def test_load_hr_subject_dict_folder(self, base_path, filename, expected):
        with expected, warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            dict_hr_subject = load_hr_phase_dict_folder(TEST_FILE_PATH.joinpath(base_path), filename)
            assert len(dict_hr_subject) == 2
            assert list(dict_hr_subject.keys()) == ["Vp01", "Vp02"]
            assert all(is_hr_phase_dict(dict_phase, raise_exception=False) for dict_phase in dict_hr_subject.values())

    @pytest.mark.parametrize(
        ("base_path", "filename", "subfolder", "expected"),
        [
            ("load_hr_subject_dict_folder", r"hr_result_(\w+).xlsx", "Vp*", does_not_raise()),
            ("load_hr_subject_dict_folder", "hr_result_*.xlsx", "Vp*", does_not_raise()),
            ("load_hr_subject_dict_folder", "hr_result_*.xlsx", "Ab*", pytest.raises(FileNotFoundError)),
        ],
    )
    def test_load_hr_subject_dict_folder_subfolder(self, base_path, filename, subfolder, expected):
        with expected, warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            dict_hr_subject = load_hr_phase_dict_folder(
                TEST_FILE_PATH.joinpath(base_path), filename, subfolder_pattern=subfolder
            )
            assert len(dict_hr_subject) == 2
            assert list(dict_hr_subject.keys()) == ["Vp03", "Vp04"]
            assert all(is_hr_phase_dict(dict_phase, raise_exception=False) for dict_phase in dict_hr_subject.values())

    @pytest.mark.parametrize(
        ("base_path", "filename", "subfolder"),
        [
            ("load_hr_subject_dict_folder", "hr_result_*.xlsx", "Pb*"),
        ],
    )
    def test_load_hr_subject_dict_folder_subfolder_multiple_filed(self, base_path, filename, subfolder):
        with pytest.warns(UserWarning):
            warnings.simplefilter("ignore", FutureWarning)
            dict_hr_subject = load_hr_phase_dict_folder(
                TEST_FILE_PATH.joinpath(base_path), filename, subfolder_pattern=subfolder
            )
            assert len(dict_hr_subject) == 2
            assert list(dict_hr_subject.keys()) == ["Pb01", "Pb02"]
            assert all(is_hr_phase_dict(dict_phase, raise_exception=False) for dict_phase in dict_hr_subject.values())
            assert all(list(dict_phase.keys()) == ["Part1", "Part2"] for dict_phase in dict_hr_subject.values())

    @pytest.mark.parametrize(
        ("data", "filename", "expected"),
        [
            (hr_phase_dict_correct(), "test.xlsx", does_not_raise()),
            (hr_phase_dict_datetimeindex_correct(), "test.xlsx", does_not_raise()),
            (hr_phase_dict_wrong_index_levels(), "test.xlsx", pytest.raises(ValidationError)),
            (hr_phase_dict_wrong_index_levels(), "", pytest.raises(FileExtensionError)),
            (hr_phase_dict_correct(), "test.csv", pytest.raises(FileExtensionError)),
        ],
    )
    def test_write_hr_subject_dict(self, data, filename, expected, tmp_path):
        with expected:
            write_hr_phase_dict(data, tmp_path.joinpath(filename))


LEGACY_FILE = TEST_FILE_PATH.joinpath("hr_result.xlsx")
LEGACY_FOLDER = TEST_FILE_PATH.joinpath("load_hr_subject_dict_folder")


def _raw_legacy_phase_dict(path):
    return pd.read_excel(path, index_col="time", sheet_name=None)


class TestLegacyHeartRateColumn:
    def test_load_legacy_file_warns_and_renames_with_identical_values(self):
        raw = _raw_legacy_phase_dict(LEGACY_FILE)
        assert all(list(df.columns) == ["Heart_Rate"] for df in raw.values())
        with pytest.warns(FutureWarning, match="Heart_Rate.*heart_rate_bpm"):
            loaded = load_hr_phase_dict(LEGACY_FILE)
        assert list(loaded) == list(raw)
        for key, df in loaded.items():
            assert list(df.columns) == ["heart_rate_bpm"]
            np.testing.assert_array_equal(df["heart_rate_bpm"].to_numpy(), raw[key]["Heart_Rate"].to_numpy())
            assert len(df) == len(raw[key])
        assert is_hr_phase_dict(loaded)

    def test_load_legacy_file_without_format_check_warns(self):
        with pytest.warns(FutureWarning):
            loaded = load_hr_phase_dict(LEGACY_FILE, assert_format=False)
        assert all(list(df.columns) == ["heart_rate_bpm"] for df in loaded.values())

    def test_write_load_roundtrip_uses_new_column_without_warning(self, tmp_path):
        with pytest.warns(FutureWarning):
            loaded = load_hr_phase_dict(LEGACY_FILE)
        path = tmp_path / "hr.xlsx"
        write_hr_phase_dict(loaded, path)
        assert all(list(df.columns) == ["heart_rate_bpm"] for df in _raw_legacy_phase_dict(path).values())
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            reloaded = load_hr_phase_dict(path)
        for key in loaded:
            pd.testing.assert_frame_equal(reloaded[key], loaded[key])

    def test_writers_reject_legacy_column(self, tmp_path):
        legacy = {"p": pd.DataFrame({"Heart_Rate": [60.0, 61.0]}, index=pd.Index([0.0, 1.0], name="time"))}
        with pytest.raises(ValidationError, match="heart_rate_bpm"):
            write_hr_phase_dict(legacy, tmp_path / "hr.xlsx")
        with pytest.raises(ValidationError, match="heart_rate_bpm"):
            write_hr_phase_dict_csv(legacy, tmp_path, "hr_{}.csv")

    def test_validator_message_names_migration(self):
        legacy = {"p": pd.DataFrame({"Heart_Rate": [60.0]}, index=pd.Index([0.0], name="time"))}
        with pytest.raises(ValidationError, match=r"legacy heart rate column 'Heart_Rate'.*legacy_convert_hr_data"):
            is_hr_phase_dict(legacy)
        assert is_hr_phase_dict(legacy, raise_exception=False) is False

    def test_folder_loader_warns_once_per_call(self):
        with pytest.warns(FutureWarning) as record:
            result = load_hr_phase_dict_folder(LEGACY_FOLDER, r"hr_result_(\w+).xlsx")
        assert len([w for w in record if issubclass(w.category, FutureWarning)]) == 1
        assert all(list(df.columns) == ["heart_rate_bpm"] for phases in result.values() for df in phases.values())

    def test_folder_loader_subfolder_warns_once_per_call(self):
        with pytest.warns(FutureWarning) as record:
            load_hr_phase_dict_folder(LEGACY_FOLDER, "hr_result_*.xlsx", "Vp*")
        assert len([w for w in record if issubclass(w.category, FutureWarning)]) == 1

    def test_csv_loader_legacy_files(self, tmp_path):
        data = pd.DataFrame({"Heart_Rate": [60.0, 61.5]}, index=pd.Index([0.0, 1.0], name="time"))
        data.to_csv(tmp_path / "hr_Baseline.csv")
        with pytest.warns(FutureWarning, match="Heart_Rate"):
            loaded = load_hr_phase_dict_csv(tmp_path, r"hr_(\w+).csv")
        assert list(loaded["Baseline"].columns) == ["heart_rate_bpm"]
        np.testing.assert_array_equal(loaded["Baseline"]["heart_rate_bpm"].to_numpy(), [60.0, 61.5])

    def test_csv_roundtrip_new_column_no_warning(self, tmp_path):
        data = {"Baseline": pd.DataFrame({"heart_rate_bpm": [60.0, 61.5]}, index=pd.Index([0.0, 1.0], name="time"))}
        write_hr_phase_dict_csv(data, tmp_path, "hr_{}.csv")
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            loaded = load_hr_phase_dict_csv(tmp_path, r"hr_(\w+).csv")
        np.testing.assert_array_equal(loaded["Baseline"]["heart_rate_bpm"].to_numpy(), [60.0, 61.5])


class TestRPeakPhaseDict:
    @staticmethod
    def _rpeaks():
        times = pd.date_range("2020-01-01 12:00:00.1234", periods=4, freq="800ms", tz="Europe/Berlin")
        return pd.DataFrame(
            {
                "r_peak_time": times,
                "r_peak_sample": pd.array([100, 300, 500, 700], dtype="Int64"),
                "rr_interval_ms": pd.array([781.25, 781.25, 781.25, np.nan], dtype="Float64"),
                "heart_rate_bpm": [76.8, 76.8, 76.8, np.nan],
            },
            index=pd.RangeIndex(4, name="heartbeat_id"),
        )

    def test_roundtrip_new_schema(self, tmp_path):
        data = {"Baseline": self._rpeaks(), "Stress": self._rpeaks()}
        write_rpeak_phase_dict(data, tmp_path / "rpeaks.xlsx")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            loaded = load_rpeak_phase_dict(tmp_path / "rpeaks.xlsx")
        assert list(loaded) == ["Baseline", "Stress"]
        df = loaded["Baseline"]
        assert df.index.name == "heartbeat_id"
        assert str(df["r_peak_time"].dt.tz) == "Europe/Berlin"
        diff = (df["r_peak_time"] - data["Baseline"]["r_peak_time"]).abs()
        assert (diff < pd.Timedelta("1ms")).all()
        np.testing.assert_array_equal(df["r_peak_sample"], [100, 300, 500, 700])
        np.testing.assert_allclose(df["rr_interval_ms"], [781.25, 781.25, 781.25, np.nan])

    def test_write_rejects_invalid_and_load_rejects_legacy(self, tmp_path):
        with pytest.raises(ValidationError):
            write_rpeak_phase_dict({"p": pd.DataFrame({"x": [1]})}, tmp_path / "x.xlsx")
        with pytest.raises(FileExtensionError):
            write_rpeak_phase_dict({"p": self._rpeaks()}, tmp_path / "x.csv")
        legacy = pd.DataFrame(
            {"R_Peak_Idx": [1.0, 2.0], "RR_Interval": [1.0, 1.0]}, index=pd.Index([0, 1], name="heartbeat_id")
        )
        with pd.ExcelWriter(tmp_path / "legacy.xlsx") as writer:
            legacy.to_excel(writer, sheet_name="p")
        with pytest.raises(ValidationError, match="legacy"):
            load_rpeak_phase_dict(tmp_path / "legacy.xlsx")
