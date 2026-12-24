"""Tests for the heart rate schema (column ``heart_rate_bpm``) in the Protocol API, example data, and ECG plots."""

import re
import warnings
from dataclasses import dataclass

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import biopsykit as bp
from biopsykit.protocols import BaseProtocol
from biopsykit.signals.ecg import EcgProcessingPipeline, EcgProcessor
from biopsykit.signals.ecg.plotting import ecg_plot, hr_distribution_plot, hr_plot, individual_beats_plot
from biopsykit.utils.dtypes import is_hr_phase_dict, is_hr_subject_data_dict
from biopsykit.utils.legacy_helper import legacy_convert_hr_data

SUBPHASES = {"Start": 20, "Middle": 30, "End": 10}
STRUCTURE = dict.fromkeys(["Baseline", "Intervention", "Stress", "Recovery"], SUBPHASES)

# Reference values computed with the legacy column name ``Heart_Rate`` before the schema migration (PR #130 base).
# The migration only renames the column, so the values must be identical.
EXPECTED_HR_PHASES = [
    85.5797559423,
    77.0213016707,
    88.2631522912,
    85.8557222602,
    86.8779522259,
    91.3831362148,
    106.9531847461,
    96.4229795227,
]
EXPECTED_HR_SUBPHASES_NORM_HEAD = [
    -8.4186873487,
    -10.1592134475,
    -11.3065043049,
    14.1467602838,
]  # inclusive numeric-seconds split (#129)
EXPECTED_HR_ABOVE_BASELINE_HEAD = [49.45054945054945, 3.59712230215827]
EXPECTED_ENSEMBLE = {  # phase: (shape, sum of all values)
    "Baseline": ((60, 2), 5.32903283),
    "Intervention": ((109, 2), -763.05390186),
    "Stress": ((124, 2), 3555.40886078),
    "Recovery": ((129, 2), 1485.75229567),
}


@pytest.fixture(scope="module")
def hr_data():
    path = bp.example_data.get_ecg_processing_results_path_example()
    data = {}
    for subject_id in ["Vp01", "Vp02"]:
        legacy = pd.read_excel(path / f"hr_result_{subject_id}.xlsx", sheet_name=None, index_col="time")
        data[subject_id] = legacy_convert_hr_data(legacy)
    return data


@pytest.fixture(scope="module")
def protocol(hr_data):
    base_protocol = BaseProtocol(name="Base", structure=STRUCTURE)
    base_protocol.add_hr_data(hr_data)
    return base_protocol


class TestProtocolHeartRateBpm:
    def test_add_hr_data_rejects_legacy_column(self, hr_data):
        legacy = {
            subject: {phase: df.rename(columns={"heart_rate_bpm": "Heart_Rate"}) for phase, df in phases.items()}
            for subject, phases in hr_data.items()
        }
        with pytest.raises(bp.utils.exceptions.ValidationError, match="legacy_convert_hr_data"):
            BaseProtocol(name="Base", structure=STRUCTURE).add_hr_data(legacy)

    def test_hr_results_phases(self, protocol):
        protocol.compute_hr_results("hr_phases")
        result = protocol.hr_results["hr_phases"]
        assert list(result.columns) == ["heart_rate_bpm"]
        assert result.index.names == ["subject", "phase"]
        np.testing.assert_allclose(result["heart_rate_bpm"].to_numpy(), EXPECTED_HR_PHASES, rtol=0, atol=1e-9)

    def test_hr_results_subphases_normalized(self, protocol):
        protocol.compute_hr_results(
            "hr_subphases_norm",
            normalize_to=True,
            select_phases=True,
            split_into_subphases=True,
            params={
                "normalize_to": "Baseline",
                "select_phases": ["Intervention", "Stress", "Recovery"],
                "split_into_subphases": SUBPHASES,
            },
        )
        result = protocol.hr_results["hr_subphases_norm"]
        assert list(result.columns) == ["heart_rate_bpm"]
        assert result.shape == (18, 1)
        np.testing.assert_allclose(
            result["heart_rate_bpm"].to_numpy()[:4], EXPECTED_HR_SUBPHASES_NORM_HEAD, rtol=0, atol=1e-9
        )

    def test_hr_ensemble(self, protocol):
        protocol.compute_hr_ensemble("hr_ensemble", params={"normalize_to": "Baseline"})
        ensemble = protocol.hr_ensemble["hr_ensemble"]
        assert list(ensemble) == list(EXPECTED_ENSEMBLE)
        for phase, (shape, total) in EXPECTED_ENSEMBLE.items():
            assert ensemble[phase].shape == shape
            assert list(ensemble[phase].columns) == ["Vp01", "Vp02"]
            assert float(ensemble[phase].to_numpy().sum()) == pytest.approx(total, abs=1e-6)

    def test_hr_above_baseline(self, protocol):
        protocol.compute_hr_above_baseline("above_bl", "Baseline")
        result = protocol.hr_above_baseline_results["above_bl"]
        assert list(result.columns) == ["heart_rate_bpm"]
        np.testing.assert_allclose(result["heart_rate_bpm"].to_numpy()[:2], EXPECTED_HR_ABOVE_BASELINE_HEAD, atol=1e-9)


class TestExampleDataHeartRateBpm:
    def test_hr_subject_data_dict_example(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            data = bp.example_data.get_hr_subject_data_dict_example()
        assert is_hr_subject_data_dict(data)
        for phases in data.values():
            assert all(list(df.columns) == ["heart_rate_bpm"] for df in phases.values())
        raw = pd.read_excel(
            bp.example_data.get_ecg_processing_results_path_example().parent / "ecg_results" / "hr_result_Vp01.xlsx",
            sheet_name=None,
            index_col="time",
        )
        for phase, df in data["Vp01"].items():
            np.testing.assert_array_equal(df["heart_rate_bpm"].to_numpy(), raw[phase]["Heart_Rate"].to_numpy())

    def test_hr_subject_data_dict_tuple_example(self):
        data = bp.example_data.get_hr_subject_data_dict_tuple_example()
        assert list(data) == [("Vp01", "Control"), ("Vp01", "Intervention")]
        assert all(list(df.columns) == ["heart_rate_bpm"] for phases in data.values() for df in phases.values())

    def test_mist_hr_example(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            data = bp.example_data.get_mist_hr_example()
        assert is_hr_phase_dict(data)
        assert all(list(df.columns) == ["heart_rate_bpm"] for df in data.values())


@dataclass
class _Datapoint:
    ecg: pd.DataFrame
    sampling_rate_hz: float


@pytest.fixture(scope="module")
def pipeline_result():
    ecg, fs = bp.example_data.get_ecg_example()
    ecg = ecg.loc["2019-10-23 12:35":"2019-10-23 12:36"]
    pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(compute_hrv=False)
    return pipeline.run(_Datapoint(ecg=ecg, sampling_rate_hz=fs)), fs


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


class TestEcgPlots:
    @pytest.mark.parametrize(
        ("kwargs", "n_axes"),
        [
            ({}, 4),
            ({"plot_ecg_signal": False}, 3),
            ({"plot_distribution": False, "plot_individual_beats": False}, 2),
        ],
    )
    def test_ecg_plot_with_pipeline_outputs(self, pipeline_result, kwargs, n_axes):
        pipeline, fs = pipeline_result
        fig, axs = ecg_plot(pipeline.ecg_processed_, pipeline.rpeaks_, fs, **kwargs)
        assert len(axs) == n_axes
        assert fig is not None

    def test_ecg_plot_heart_rate_axis_matches_rpeaks(self, pipeline_result):
        pipeline, fs = pipeline_result
        _, axs = ecg_plot(pipeline.ecg_processed_, pipeline.rpeaks_, fs, plot_individual_beats=False)
        line = axs[1].get_lines()[0]
        np.testing.assert_allclose(line.get_ydata(), pipeline.rpeaks_["heart_rate_bpm"].to_numpy(dtype=float))

    def test_individual_beats_plot(self, pipeline_result):
        pipeline, fs = pipeline_result
        _, ax = individual_beats_plot(pipeline.ecg_processed_, pipeline.rpeaks_, fs)
        assert len(ax.get_lines()) > 0
        _, ax = individual_beats_plot(pipeline.ecg_processed_, pipeline.rpeaks_["r_peak_sample"].to_numpy(), fs)
        assert len(ax.get_lines()) > 0

    @pytest.mark.parametrize("func", [ecg_plot, individual_beats_plot])
    def test_legacy_ecg_processor_usage_raises_type_error(self, func):
        ecg, fs = bp.example_data.get_ecg_example()
        with pytest.warns(FutureWarning):
            ep = EcgProcessor(data=ecg, sampling_rate=fs)
        with pytest.raises(TypeError, match="no longer accepts an EcgProcessor"):
            func(ep, key="Data")
        with pytest.raises(TypeError, match="no longer accepts an EcgProcessor"):
            func(ep, "Data")

    @pytest.mark.parametrize("func", [ecg_plot, individual_beats_plot])
    def test_legacy_columns_and_arguments_raise_type_error(self, func, pipeline_result):
        pipeline, fs = pipeline_result
        legacy = pd.DataFrame({"ECG_Clean": [0.0, 1.0], "ECG_R_Peaks": [0, 1]})
        with pytest.raises(TypeError, match=re.escape("ECG_Clean")):
            func(legacy, pipeline.rpeaks_, fs)
        with pytest.raises(TypeError, match="sampling_rate"):
            func(pipeline.ecg_processed_, pipeline.rpeaks_, fs, sampling_rate=256)
        with pytest.raises(TypeError, match="ecg_signal"):
            func(ecg_signal=legacy)

    @pytest.mark.parametrize("func", [ecg_plot, individual_beats_plot])
    def test_missing_arguments_raise_type_error(self, func, pipeline_result):
        pipeline, _ = pipeline_result
        with pytest.raises(TypeError, match="sampling_rate_hz"):
            func(pipeline.ecg_processed_, pipeline.rpeaks_)

    def test_ecg_plot_missing_values_raise_value_error(self, pipeline_result):
        pipeline, fs = pipeline_result
        ecg_nan = pipeline.ecg_processed_.copy()
        ecg_nan.iloc[5, ecg_nan.columns.get_loc("ecg")] = np.nan
        with pytest.raises(ValueError, match=r"ecg_processed\['ecg'\].*missing"):
            ecg_plot(ecg_nan, pipeline.rpeaks_, fs)
        with pytest.raises(ValueError, match=r"ecg_processed\['ecg'\].*missing"):
            individual_beats_plot(ecg_nan, pipeline.rpeaks_, fs)
        rpeaks_nan = pipeline.rpeaks_.copy()
        rpeaks_nan["heart_rate_bpm"] = rpeaks_nan["heart_rate_bpm"].astype("Float64")
        rpeaks_nan.iloc[2, rpeaks_nan.columns.get_loc("heart_rate_bpm")] = pd.NA
        with pytest.raises(ValueError, match=r"heart_rate_bpm.*1 missing"):
            ecg_plot(pipeline.ecg_processed_, rpeaks_nan, fs)
        rpeaks_nan = pipeline.rpeaks_.copy()
        rpeaks_nan["r_peak_sample"] = rpeaks_nan["r_peak_sample"].astype("Int64")
        rpeaks_nan.iloc[1, rpeaks_nan.columns.get_loc("r_peak_sample")] = pd.NA
        with pytest.raises(ValueError, match=r"r_peak_sample.*missing"):
            individual_beats_plot(pipeline.ecg_processed_, rpeaks_nan, fs)

    def test_ecg_plot_missing_columns_raise_value_error(self, pipeline_result):
        pipeline, fs = pipeline_result
        with pytest.raises(ValueError, match=r"missing the required column\(s\) \['heart_rate_bpm'\]"):
            ecg_plot(pipeline.ecg_processed_, pipeline.rpeaks_.drop(columns="heart_rate_bpm"), fs)
        with pytest.raises(ValueError, match="ecg_quality"):
            ecg_plot(pipeline.ecg_processed_.drop(columns="ecg_quality"), pipeline.rpeaks_, fs)

    def test_hr_plot_and_distribution_plot(self):
        index = pd.date_range("2020-01-01", periods=30, freq="s", tz="Europe/Berlin", name="time")
        hr = pd.DataFrame({"heart_rate_bpm": np.linspace(60, 90, 30)}, index=index)
        fig, ax = hr_plot(hr)
        np.testing.assert_allclose(ax.get_lines()[0].get_ydata(), hr["heart_rate_bpm"].to_numpy())
        assert "Mean: 75.0 bpm" in [text.get_text() for text in ax.get_legend().get_texts()]
        fig, ax = hr_distribution_plot(hr)
        assert ax.get_xlim() == (59.0, 91.0)
        assert fig is not None

    @pytest.mark.parametrize("func", [hr_plot, hr_distribution_plot])
    def test_hr_plots_reject_legacy_column_and_missing_values(self, func):
        index = pd.Index(np.arange(5.0), name="time")
        with pytest.raises(ValueError, match="legacy heart rate column 'Heart_Rate'.*legacy_convert_hr_data"):
            func(pd.DataFrame({"Heart_Rate": np.arange(5.0)}, index=index))
        with pytest.raises(ValueError, match="missing the required column 'heart_rate_bpm'"):
            func(pd.DataFrame({"x": np.arange(5.0)}, index=index))
        with pytest.raises(ValueError, match=r"heart_rate\['heart_rate_bpm'\].*1 missing"):
            func(pd.DataFrame({"heart_rate_bpm": [60.0, np.nan, 62.0, 63.0, 64.0]}, index=index))
