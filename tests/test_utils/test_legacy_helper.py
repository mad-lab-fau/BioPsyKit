import warnings

import numpy as np
import pandas as pd
import pytest

from biopsykit.example_data import get_ecg_processing_results_path_example
from biopsykit.io.ecg import load_hr_phase_dict, write_hr_phase_dict
from biopsykit.utils.dtypes import is_hr_phase_dict, is_r_peak_result_dataframe
from biopsykit.utils.legacy_helper import (
    legacy_convert_hr_data,
    legacy_convert_hr_phase_dict,
    legacy_convert_rpeak_data,
)


@pytest.fixture(scope="module")
def results_path():
    return get_ecg_processing_results_path_example()


def _read(path):
    return pd.read_excel(path, sheet_name=None, index_col="time")


class TestLegacyConvertHrData:
    def test_dataframe_values_unchanged_and_input_untouched(self, results_path):
        legacy = _read(results_path / "hr_result_Vp01.xlsx")["Baseline"]
        converted = legacy_convert_hr_data(legacy)
        assert list(converted.columns) == ["heart_rate_bpm"]
        assert list(legacy.columns) == ["Heart_Rate"]
        np.testing.assert_array_equal(converted["heart_rate_bpm"].to_numpy(), legacy["Heart_Rate"].to_numpy())
        pd.testing.assert_index_equal(converted.index, legacy.index)

    def test_nested_dict_without_warning(self, results_path):
        nested = {
            "Vp01": _read(results_path / "hr_result_Vp01.xlsx"),
            "Vp02": _read(results_path / "hr_result_Vp02.xlsx"),
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            converted = legacy_convert_hr_data(nested)
        assert list(converted) == ["Vp01", "Vp02"]
        for subject, phases in nested.items():
            assert list(converted[subject]) == list(phases)
            assert all(list(df.columns) == ["heart_rate_bpm"] for df in converted[subject].values())
        assert is_hr_phase_dict(converted["Vp01"])

    def test_ecg_rate_column(self):
        df = pd.DataFrame({"ECG_Rate": [60.0, 61.0]}, index=pd.Index([0, 1], name="time"))
        assert list(legacy_convert_hr_data(df).columns) == ["heart_rate_bpm"]

    def test_new_format_returned_unchanged(self):
        df = pd.DataFrame({"heart_rate_bpm": [60.0]}, index=pd.Index([0], name="time"))
        assert legacy_convert_hr_data(df) is df

    def test_invalid_input(self):
        with pytest.raises(ValueError, match="No heart rate column"):
            legacy_convert_hr_data(pd.DataFrame({"x": [1.0]}))
        with pytest.raises(TypeError):
            legacy_convert_hr_data([1, 2, 3])


class TestLegacyConvertHrPhaseDictFile:
    def test_export_false_returns_new_format(self, results_path):
        converted = legacy_convert_hr_phase_dict(results_path / "hr_result_Vp01.xlsx", export=False)
        raw = _read(results_path / "hr_result_Vp01.xlsx")
        assert list(converted) == list(raw)
        for key, df in converted.items():
            assert list(df.columns) == ["heart_rate_bpm"]
            np.testing.assert_array_equal(df["heart_rate_bpm"].to_numpy(), raw[key]["Heart_Rate"].to_numpy())
        assert is_hr_phase_dict(converted)

    def test_export_true_rewrites_file_and_loads_without_warning(self, results_path, tmp_path):
        path = tmp_path / "hr.xlsx"
        with pytest.warns(FutureWarning):
            write_hr_phase_dict_legacy = load_hr_phase_dict(results_path / "hr_result_Vp01.xlsx")
        # write a legacy file (old column name) to convert
        legacy = {
            k: v.rename(columns={"heart_rate_bpm": "Heart_Rate"}).tz_localize(None)
            for k, v in write_hr_phase_dict_legacy.items()
        }
        pd.ExcelWriter  # noqa: B018 (keep pandas import used)
        with pd.ExcelWriter(path) as writer:
            for key, df in legacy.items():
                df.to_excel(writer, sheet_name=key)
        assert legacy_convert_hr_phase_dict(path) is None
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            loaded = load_hr_phase_dict(path)
        for key, df in loaded.items():
            assert list(df.columns) == ["heart_rate_bpm"]
            np.testing.assert_array_equal(
                df["heart_rate_bpm"].to_numpy(), write_hr_phase_dict_legacy[key]["heart_rate_bpm"].to_numpy()
            )

    def test_rejects_files_with_several_columns(self, results_path):
        with pytest.raises(ValueError, match="exactly one heart rate column"):
            legacy_convert_hr_phase_dict(results_path / "rpeaks_result_Vp01.xlsx", export=False)


class TestLegacyConvertRPeakData:
    def test_schema_and_values(self, results_path):
        raw = _read(results_path / "rpeaks_result_Vp01.xlsx")["Baseline"]
        converted = legacy_convert_rpeak_data(raw)
        assert is_r_peak_result_dataframe(converted, require_rr_interval=True)
        assert converted.index.name == "heartbeat_id"
        assert list(converted.columns) == [
            "r_peak_time",
            "r_peak_sample",
            "rr_interval_ms",
            "r_peak_quality",
            "r_peak_outlier",
            "heart_rate_bpm",
        ]
        np.testing.assert_array_equal(
            converted["r_peak_sample"].to_numpy(), np.rint(raw["R_Peak_Idx"].to_numpy()).astype("int64")
        )
        assert converted["r_peak_sample"].dtype == np.dtype("int64")
        np.testing.assert_allclose(converted["rr_interval_ms"].to_numpy(), raw["RR_Interval"].to_numpy() * 1000)
        np.testing.assert_array_equal(converted["heart_rate_bpm"].to_numpy(), raw["Heart_Rate"].to_numpy())
        np.testing.assert_array_equal(converted["r_peak_quality"].to_numpy(), raw["R_Peak_Quality"].to_numpy())
        np.testing.assert_array_equal(converted["r_peak_outlier"].to_numpy(), raw["R_Peak_Outlier"].to_numpy())
        assert converted["r_peak_time"].dt.tz is not None
        np.testing.assert_array_equal(converted["r_peak_time"].dt.tz_localize(None).to_numpy(), raw.index.to_numpy())
        assert (raw["R_Peak_Idx"] % 1 != 0).any()  # legacy example data contains imputed, fractional positions
        assert np.max(np.abs(converted["r_peak_sample"].to_numpy() - raw["R_Peak_Idx"].to_numpy())) <= 0.5
        assert list(raw.columns)[1] == "R_Peak_Idx"  # input untouched

    def test_nested_dict(self, results_path):
        nested = {"Vp01": _read(results_path / "rpeaks_result_Vp01.xlsx")}
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            converted = legacy_convert_rpeak_data(nested)
        assert list(converted["Vp01"]) == ["Baseline", "Intervention", "Stress", "Recovery"]
        assert all(is_r_peak_result_dataframe(df) for df in converted["Vp01"].values())

    def test_invalid_input(self):
        with pytest.raises(ValueError, match="missing the columns"):
            legacy_convert_rpeak_data(pd.DataFrame({"r_peak_sample": [1]}))
        bad = pd.DataFrame(
            {"R_Peak_Idx": [1.0, np.nan], "RR_Interval": [1.0, 1.0]},
            index=pd.DatetimeIndex(["2020-01-01 00:00:00", "2020-01-01 00:00:01"], name="time"),
        )
        with pytest.raises(ValueError, match="R_Peak_Idx"):
            legacy_convert_rpeak_data(bad)
        with pytest.raises(TypeError):
            legacy_convert_rpeak_data("x")
