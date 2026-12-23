"""Protocol HRV and HRV plots consume the new R-peak schema and never call the legacy ``EcgProcessor``."""

import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from biopsykit.example_data import (
    get_ecg_processing_results_path_example,
    get_hr_subject_data_dict_example,
)
from biopsykit.protocols import BaseProtocol
from biopsykit.signals.ecg import EcgProcessor
from biopsykit.signals.ecg.hrv_extraction import HrvExtraction
from biopsykit.signals.ecg.outlier_correction import RPeakOutlierCorrectionHrvLipponen2019
from biopsykit.signals.ecg.plotting import (
    hrv_frequency_plot,
    hrv_plot,
    hrv_poincare_plot,
    rr_distribution_plot,
)
from biopsykit.utils.dtypes import is_r_peak_result_dataframe
from biopsykit.utils.exceptions import InsufficientRPeaksError, ValidationError

FS = 256.0
SUBJECTS = ["Vp01", "Vp02"]


def _to_new_schema(legacy: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "r_peak_time": legacy.index.to_numpy(),
            "r_peak_sample": legacy["R_Peak_Idx"].round().astype(int).to_numpy(),
            "rr_interval_ms": legacy["RR_Interval"].to_numpy() * 1000,
        }
    ).rename_axis("heartbeat_id")


@pytest.fixture(scope="module")
def legacy_data():
    path = get_ecg_processing_results_path_example()
    return {s: pd.read_excel(path / f"rpeaks_result_{s}.xlsx", sheet_name=None, index_col=0) for s in SUBJECTS}


@pytest.fixture(scope="module")
def rpeak_data(legacy_data):
    return {s: {p: _to_new_schema(df) for p, df in phases.items()} for s, phases in legacy_data.items()}


@pytest.fixture
def protocol(rpeak_data):
    protocol = BaseProtocol(name="test")
    protocol.add_hr_data(get_hr_subject_data_dict_example(), rpeak_data=rpeak_data)
    return protocol


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


# --- validator ---------------------------------------------------------------------------------------------------


def test_validator_accepts_new_schema(rpeak_data):
    assert is_r_peak_result_dataframe(rpeak_data["Vp01"]["Baseline"], require_rr_interval=True)
    assert is_r_peak_result_dataframe(rpeak_data["Vp01"]["Baseline"][["r_peak_sample"]])


def test_validator_rejects_legacy_schema_with_hint(legacy_data):
    with pytest.raises(ValidationError, match="legacy"):
        is_r_peak_result_dataframe(legacy_data["Vp01"]["Baseline"])
    assert is_r_peak_result_dataframe(legacy_data["Vp01"]["Baseline"], raise_exception=False) is False


def test_validator_rejects_missing_or_non_numeric(rpeak_data):
    df = rpeak_data["Vp01"]["Baseline"]
    with pytest.raises(ValidationError):
        is_r_peak_result_dataframe(df[["r_peak_sample"]], require_rr_interval=True)
    with pytest.raises(ValidationError):
        is_r_peak_result_dataframe(df.assign(r_peak_sample=df["r_peak_sample"].astype(str)))
    with pytest.raises(ValidationError):
        is_r_peak_result_dataframe(np.zeros(3))


# --- protocol ----------------------------------------------------------------------------------------------------


def test_compute_hrv_results_no_legacy_calls_and_new_defaults(protocol):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        protocol.compute_hrv_results("hrv", sampling_rate_hz=FS)
    result = protocol.hrv_results["hrv"]
    assert list(result.index.names) == ["subject", "phase"]
    assert result.shape == (8, 36)
    assert "HRV_MeanHR" in result.columns
    assert "HRV_HF" in result.columns  # frequency domain is part of the new default
    assert "HRV_SD1" not in result.columns  # nonlinear is not


@pytest.mark.parametrize(
    ("subject", "phase", "expected"),
    [
        ("Vp01", "Baseline", {"HRV_MeanHR": 85.571031, "HRV_MeanNN": 701.171875, "HRV_SDNN": 44.086389}),
        ("Vp01", "Stress", {"HRV_MeanHR": 88.21643, "HRV_MeanNN": 680.14541, "HRV_SDNN": 51.211148}),
        ("Vp02", "Baseline", {"HRV_MeanHR": 86.826943, "HRV_MeanNN": 691.029744, "HRV_SDNN": 40.551896}),
        ("Vp02", "Recovery", {"HRV_MeanHR": 96.427987, "HRV_MeanNN": 622.225996, "HRV_SDNN": 35.542445}),
    ],
)
def test_compute_hrv_results_pinned_values(protocol, subject, phase, expected):
    protocol.compute_hrv_results("hrv", sampling_rate_hz=FS)
    row = protocol.hrv_results["hrv"].loc[(subject, phase)]
    for column, value in expected.items():
        assert row[column] == pytest.approx(value, abs=1e-5)
    assert row["HRV_HF"] == pytest.approx(row["HRV_HF"])  # finite


def test_new_path_matches_legacy_hrv_process_for_same_rpeaks(protocol, legacy_data):
    protocol.compute_hrv_results("all", sampling_rate_hz=FS, hrv_extraction_algo=HrvExtraction(hrv_types="all"))
    result = protocol.hrv_results["all"]
    with pytest.warns(FutureWarning):
        old = EcgProcessor.hrv_process(
            rpeaks=legacy_data["Vp02"]["Stress"], hrv_types="all", correct_rpeaks=True, sampling_rate=FS
        )
    new = result.loc[("Vp02", "Stress")]
    shared = [c for c in old.columns if c in new.index]
    assert len(shared) == old.shape[1]
    np.testing.assert_allclose(
        new[shared].to_numpy(float), old[shared].iloc[0].to_numpy(float), rtol=1e-9, equal_nan=True
    )
    # the only additional column is HRV_MeanHR
    assert set(new.index) - set(old.columns) == {"HRV_MeanHR"}


def test_no_correction_uses_samples_as_given(protocol, rpeak_data):
    protocol.compute_hrv_results("raw", sampling_rate_hz=FS, hrv_r_peak_correction_algo=None)
    protocol.compute_hrv_results("corr", sampling_rate_hz=FS)
    raw = protocol.hrv_results["raw"].loc[("Vp01", "Baseline")]
    samples = rpeak_data["Vp01"]["Baseline"]["r_peak_sample"].to_numpy()
    assert raw["HRV_MeanNN"] == pytest.approx(np.mean(np.diff(samples)) / FS * 1000, abs=1e-6)
    assert raw["HRV_MeanNN"] != protocol.hrv_results["corr"].loc[("Vp01", "Baseline"), "HRV_MeanNN"]


def test_algorithm_instances_are_not_modified(protocol):
    correction = RPeakOutlierCorrectionHrvLipponen2019()
    extraction = HrvExtraction(hrv_types="time")
    protocol.compute_hrv_results(
        "t", sampling_rate_hz=FS, hrv_r_peak_correction_algo=correction, hrv_extraction_algo=extraction
    )
    assert not hasattr(correction, "points_")
    assert not hasattr(extraction, "hrv_extracted_")
    assert extraction.hrv_types == "time"
    assert not any(c.startswith("HRV_LF") for c in protocol.hrv_results["t"].columns)


def test_legacy_arguments_are_rejected(protocol):
    with pytest.raises(TypeError):
        protocol.compute_hrv_results("x")  # sampling_rate_hz is required
    with pytest.raises(TypeError):
        protocol.compute_hrv_results("x", sampling_rate_hz=FS, hrv_params={"hrv_types": "all"})
    with pytest.raises(ValueError, match="hrv_r_peak_correction_algo"):
        protocol.compute_hrv_results("x", sampling_rate_hz=FS, hrv_r_peak_correction_algo="legacy")


def test_legacy_rpeak_schema_raises_value_error(protocol, legacy_data):
    protocol.rpeak_data["Study"] = legacy_data
    with pytest.raises(ValueError, match="legacy"):
        protocol.compute_hrv_results("x", sampling_rate_hz=FS)


@pytest.mark.parametrize("bad_fs", [0, -1, float("nan"), float("inf"), True, "256"])
def test_invalid_sampling_rate_raises(protocol, bad_fs):
    with pytest.raises(ValueError, match="sampling_rate_hz"):
        protocol.compute_hrv_results("x", sampling_rate_hz=bad_fs)


def _with_phase(protocol, rpeaks):
    data = {"Vp01": {"Baseline": rpeaks}}
    protocol.rpeak_data["Study"] = data


def test_infinite_and_non_increasing_values_raise(protocol, rpeak_data):
    base = rpeak_data["Vp01"]["Baseline"]
    _with_phase(protocol, base.assign(rr_interval_ms=np.where(base.index == 3, np.inf, base["rr_interval_ms"])))
    with pytest.raises(ValueError, match="infinite"):
        protocol.compute_hrv_results("x", sampling_rate_hz=FS)
    shuffled = base.assign(r_peak_sample=base["r_peak_sample"].to_numpy()[::-1])
    _with_phase(protocol, shuffled)
    with pytest.raises(ValueError, match="increasing"):
        protocol.compute_hrv_results("x", sampling_rate_hz=FS)


def test_missing_values_give_nan_for_that_phase_only(protocol, rpeak_data):
    protocol.compute_hrv_results("ref", sampling_rate_hz=FS)
    data = {s: {p: df.copy() for p, df in phases.items()} for s, phases in rpeak_data.items()}
    data["Vp01"]["Stress"] = data["Vp01"]["Stress"].astype({"r_peak_sample": float})
    data["Vp01"]["Stress"].loc[5, "r_peak_sample"] = np.nan
    protocol.rpeak_data["Study"] = data
    protocol.compute_hrv_results("nan", sampling_rate_hz=FS)
    ref, res = protocol.hrv_results["ref"], protocol.hrv_results["nan"]
    assert res.loc[("Vp01", "Stress")].isna().all()
    ok = res.drop(index=("Vp01", "Stress"))
    pd.testing.assert_frame_equal(ok, ref.drop(index=("Vp01", "Stress")))


def test_too_few_rpeaks_raise(protocol, rpeak_data):
    _with_phase(protocol, rpeak_data["Vp01"]["Baseline"].iloc[:3])
    with pytest.raises(InsufficientRPeaksError):
        protocol.compute_hrv_results("x", sampling_rate_hz=FS)


def test_split_into_subphases_uses_r_peak_time(protocol, rpeak_data):
    subphases = {"A": 60, "B": 60}
    protocol.compute_hrv_results(
        "sub",
        select_phases=True,
        split_into_subphases=True,
        sampling_rate_hz=FS,
        hrv_extraction_algo=HrvExtraction("time"),
        params={"select_phases": ["Stress"], "split_into_subphases": subphases},
    )
    result = protocol.hrv_results["sub"]
    assert list(result.index.names) == ["subject", "phase", "subphase"]
    assert len(result) == 4
    stress = rpeak_data["Vp01"]["Stress"]
    start = stress["r_peak_time"].iloc[0]
    sub_a = stress[stress["r_peak_time"] < start + pd.Timedelta(seconds=60)]
    expected = sub_a["r_peak_sample"].diff().iloc[1:].mean() / FS * 1000
    # RR from samples of the corrected beats of subphase A (correction keeps the count of the first beats)
    assert result.loc[("Vp01", "Stress", "A"), "HRV_MeanNN"] == pytest.approx(expected, rel=0.02)


def test_split_into_subphases_requires_datetime_r_peak_time(protocol, rpeak_data):
    data = {"Vp01": {"Baseline": rpeak_data["Vp01"]["Baseline"].drop(columns="r_peak_time")}}
    protocol.rpeak_data["Study"] = data
    with pytest.raises(ValueError, match="r_peak_time"):
        protocol.compute_hrv_results(
            "x", split_into_subphases=True, sampling_rate_hz=FS, params={"split_into_subphases": {"A": 30}}
        )


# --- plots -------------------------------------------------------------------------------------------------------


def test_hrv_plots_no_legacy_calls(rpeak_data):
    rpeaks = rpeak_data["Vp01"]["Stress"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        fig, axes = hrv_plot(rpeaks, FS)
        assert len(axes) == 5
        fig, axes = hrv_plot(rpeaks, FS, plot_psd=False, hrv_r_peak_correction_algo=None)
        assert len(axes) == 4
        assert rr_distribution_plot(rpeaks, FS)[1].get_xlabel() == "RR Intervals [ms]"
        assert len(hrv_poincare_plot(rpeaks, FS)[1]) == 3
        assert hrv_frequency_plot(rpeaks, FS)[1].get_xlabel() == "Frequency [Hz]"
        # corrected R-peaks (only r_peak_sample) are accepted by the sub-plots
        corrected = RPeakOutlierCorrectionHrvLipponen2019().correct_outlier(rpeaks=rpeaks, sampling_rate_hz=FS).points_
        rr_distribution_plot(corrected, FS)


def test_hrv_plot_rr_values_are_derived_from_samples(rpeak_data):
    rpeaks = rpeak_data["Vp01"]["Baseline"]
    _, ax = rr_distribution_plot(rpeaks, FS)
    heights = sum(p.get_height() for p in ax.patches)
    assert heights == len(rpeaks) - 1


def test_hrv_plot_signature_has_no_ecg_processor(rpeak_data):
    with pytest.raises(TypeError):
        hrv_plot(rpeak_data["Vp01"]["Baseline"], FS, ecg_processor=object())  # type: ignore[call-arg]


def test_hrv_plots_validate_input(rpeak_data):
    rpeaks = rpeak_data["Vp01"]["Baseline"]
    with pytest.raises(ValueError, match="legacy"):
        hrv_plot(rpeaks.rename(columns={"r_peak_sample": "R_Peak_Idx", "rr_interval_ms": "RR_Interval"}), FS)
    with pytest.raises(ValueError, match="sampling_rate_hz"):
        rr_distribution_plot(rpeaks, 0)
    with pytest.raises(ValueError, match="missing"):
        hrv_poincare_plot(rpeaks.astype({"r_peak_sample": float}).assign(r_peak_sample=np.nan), FS)
    with pytest.raises(InsufficientRPeaksError):
        hrv_frequency_plot(rpeaks.iloc[:3], FS)
