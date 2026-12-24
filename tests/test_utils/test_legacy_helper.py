import warnings

import numpy as np
import pandas as pd
import pytest

from biopsykit.example_data import get_ecg_processing_results_path_example
from biopsykit.protocols import BaseProtocol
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

    @staticmethod
    def _legacy(index, idx=(100.0, 356.0, 612.0, 868.0), rr=(1.0, 1.0, 1.0, np.nan), **extra):
        return pd.DataFrame({"R_Peak_Idx": idx, "RR_Interval": rr, **extra}, index=index)

    def test_numeric_index_is_not_interpreted_as_time(self):
        index = pd.Index([0.0, 1.0, 2.0, 3.0], name="time")
        converted = legacy_convert_rpeak_data(self._legacy(index))
        assert "r_peak_time" not in converted.columns
        pd.testing.assert_index_equal(converted.index, index)
        np.testing.assert_array_equal(converted["r_peak_sample"], [100, 356, 612, 868])

    def test_numeric_index_not_split_by_protocol_into_wrong_subphases(self):
        index = pd.Index(np.linspace(0, 31.03, 43), name="time")
        legacy = self._legacy(index, idx=np.arange(43) * 180.0, rr=np.full(43, 0.7))
        protocol = BaseProtocol(name="Base", structure={"P": {"A": 10, "B": 0}})
        protocol.rpeak_data["Study"] = {"Vp01": {"P": legacy_convert_rpeak_data(legacy)}}
        with pytest.raises(ValueError, match="r_peak_time"):
            protocol.compute_hrv_results(
                "x", split_into_subphases=True, params={"split_into_subphases": {"A": 10, "B": 0}}, sampling_rate_hz=256
            )

    def test_partially_migrated_frame_preserves_columns(self):
        index = pd.DatetimeIndex(pd.date_range("2020-01-01", periods=4, freq="s"), name="time")
        legacy = self._legacy(index, heart_rate_bpm=[60.0, 61.0, 62.0, 63.0], my_annotation=list("abcd"))
        converted = legacy_convert_rpeak_data(legacy)
        assert list(converted.columns) == [
            "r_peak_time",
            "r_peak_sample",
            "rr_interval_ms",
            "heart_rate_bpm",
            "my_annotation",
        ]
        np.testing.assert_array_equal(converted["heart_rate_bpm"], [60.0, 61.0, 62.0, 63.0])
        assert list(converted["my_annotation"]) == list("abcd")
        assert np.isnan(converted["rr_interval_ms"].iloc[-1])  # missing RR stays missing
        np.testing.assert_array_equal(converted["rr_interval_ms"].iloc[:3], [1000.0] * 3)

    def test_ambiguous_columns_raise(self):
        index = pd.DatetimeIndex(pd.date_range("2020-01-01", periods=4, freq="s"), name="time")
        with pytest.raises(ValueError, match="Ambiguous R-peak columns.*Heart_Rate.*heart_rate_bpm"):
            legacy_convert_rpeak_data(self._legacy(index, Heart_Rate=[60.0] * 4, heart_rate_bpm=[61.0] * 4))
        with pytest.raises(ValueError, match="Ambiguous R-peak columns.*R_Peak_Idx.*r_peak_sample"):
            legacy_convert_rpeak_data(self._legacy(index, r_peak_sample=[1, 2, 3, 4]))
        with pytest.raises(ValueError, match="Ambiguous R-peak time"):
            legacy_convert_rpeak_data(self._legacy(index, r_peak_time=index))

    def test_rounding_ties_to_even_and_collisions(self):
        index = pd.Index(range(3))
        converted = legacy_convert_rpeak_data(self._legacy(index, idx=[0.5, 1.5, 4.5], rr=[1.0, 1.0, 1.0]))
        np.testing.assert_array_equal(converted["r_peak_sample"], [0, 2, 4])  # ties to even
        with pytest.raises(ValueError, match="collide"):
            legacy_convert_rpeak_data(self._legacy(pd.Index(range(3)), idx=[1.5, 2.5, 3.5], rr=[1.0] * 3))

    def test_missing_sample_positions_raise_missing_rr_allowed(self):
        index = pd.Index(range(3))
        with pytest.raises(ValueError, match="R_Peak_Idx"):
            legacy_convert_rpeak_data(self._legacy(index, idx=[1.0, np.nan, 3.0], rr=[1.0] * 3))
        converted = legacy_convert_rpeak_data(self._legacy(index, idx=[1.0, 2.0, 3.0], rr=[np.nan, 1.0, 1.0]))
        assert np.isnan(converted["rr_interval_ms"].iloc[0])
        with pytest.raises(ValueError, match="infinite"):
            legacy_convert_rpeak_data(self._legacy(index, idx=[1.0, 2.0, 3.0], rr=[np.inf, 1.0, 1.0]))

    def test_invalid_input(self):
        with pytest.raises(ValueError, match="missing the column 'R_Peak_Idx'"):
            legacy_convert_rpeak_data(pd.DataFrame({"r_peak_sample": [1]}))
        with pytest.raises(ValueError, match="missing the column 'RR_Interval'"):
            legacy_convert_rpeak_data(pd.DataFrame({"R_Peak_Idx": [1]}))
        with pytest.raises(TypeError):
            legacy_convert_rpeak_data("x")
