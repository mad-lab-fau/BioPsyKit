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
from biopsykit.signals.ecg._hrv import compute_hrv_from_rpeaks, resolve_hrv_algos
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
    freq = result[["HRV_ULF", "HRV_VLF", "HRV_LF", "HRV_HF", "HRV_VHF", "HRV_TP", "HRV_LFHF"]].to_numpy(float)
    assert np.isfinite(freq[:, 2:]).all()
    assert (result[["HRV_LF", "HRV_HF", "HRV_TP"]].to_numpy(float) > 0).all()


@pytest.mark.parametrize(
    ("subject", "phase", "expected"),
    [
        (
            "Vp01",
            "Baseline",
            {"HRV_MeanHR": 85.571031, "HRV_MeanNN": 701.171875, "HRV_SDNN": 44.055267, "HRV_HF": 0.018693},
        ),
        (
            "Vp01",
            "Stress",
            {"HRV_MeanHR": 88.215218, "HRV_MeanNN": 680.154755, "HRV_SDNN": 51.214994, "HRV_HF": 0.009922},
        ),
        (
            "Vp02",
            "Baseline",
            {"HRV_MeanHR": 86.826943, "HRV_MeanNN": 691.029744, "HRV_SDNN": 40.551896, "HRV_HF": 0.059921},
        ),
        (
            "Vp02",
            "Recovery",
            {"HRV_MeanHR": 96.425062, "HRV_MeanNN": 622.244867, "HRV_SDNN": 35.563712, "HRV_HF": 0.011971},
        ),
    ],
)
def test_compute_hrv_results_pinned_values(protocol, subject, phase, expected):
    protocol.compute_hrv_results("hrv", sampling_rate_hz=FS)
    row = protocol.hrv_results["hrv"].loc[(subject, phase)]
    for column, value in expected.items():
        assert row[column] == pytest.approx(value, abs=1e-5)


def _float_sample_data(legacy_data):
    """New schema that keeps the fractional (imputed) R-peak positions of the legacy data."""
    return {
        s: {p: _to_new_schema(df).assign(r_peak_sample=df["R_Peak_Idx"].to_numpy()) for p, df in phases.items()}
        for s, phases in legacy_data.items()
    }


def _assert_hrv_matches_legacy(new, old, label):
    shared = list(old.columns)
    assert set(shared) <= set(new.index)
    np.testing.assert_allclose(
        new[shared].to_numpy(float), old.iloc[0].to_numpy(float), rtol=1e-9, equal_nan=True, err_msg=label
    )
    # the only additional computed column is HRV_MeanHR. Length-dependent nonlinear columns that the old path
    # omitted for this phase are NaN (they exist because longer phases of the same result have them)
    extra = set(new.index) - set(shared) - {"HRV_MeanHR"}
    assert new[list(extra)].isna().all()
    assert np.isfinite(new["HRV_MeanHR"])


def test_new_path_matches_legacy_hrv_process_without_correction(protocol, legacy_data):
    # all subjects and phases, including phases with fractional (outlier-imputed) legacy R-peak positions
    assert any((df["R_Peak_Idx"] % 1 != 0).any() for phases in legacy_data.values() for df in phases.values())
    protocol.rpeak_data["Study"] = _float_sample_data(legacy_data)
    protocol.compute_hrv_results(
        "all", sampling_rate_hz=FS, hrv_r_peak_correction_algo=None, hrv_extraction_algo=HrvExtraction(hrv_types="all")
    )
    result = protocol.hrv_results["all"]
    assert len(result) == 8
    for (subject, phase), new in result.iterrows():
        with pytest.warns(FutureWarning):
            old = EcgProcessor.hrv_process(
                rpeaks=legacy_data[subject][phase], hrv_types="all", correct_rpeaks=False, sampling_rate=FS
            )
        _assert_hrv_matches_legacy(new, old, f"{subject} {phase}")


def test_new_correction_differs_from_legacy_only_by_rounding_instead_of_truncation(protocol, legacy_data):
    """The legacy correction truncates cumulative RR times, the new one rounds: peaks differ by at most one sample.

    HRV agrees with the legacy ``hrv_process`` to numerical precision for exactly those phases whose corrected peaks
    are identical (Vp02 Baseline); in the other phases the moved peaks change the variability parameters slightly.
    """
    new_data = _float_sample_data(legacy_data)
    protocol.rpeak_data["Study"] = new_data
    protocol.compute_hrv_results("all", sampling_rate_hz=FS, hrv_extraction_algo=HrvExtraction(hrv_types="all"))
    result = protocol.hrv_results["all"]
    identical, moved = [], []
    for (subject, phase), new in result.iterrows():
        legacy = legacy_data[subject][phase]
        with pytest.warns(FutureWarning):
            old_peaks = EcgProcessor.correct_rpeaks(rpeaks=legacy, sampling_rate=FS)["R_Peak_Idx"].to_numpy()
        new_peaks = (
            RPeakOutlierCorrectionHrvLipponen2019()
            .correct_outlier(rpeaks=new_data[subject][phase], sampling_rate_hz=FS)
            .points_["r_peak_sample"]
            .to_numpy()
        )
        assert len(old_peaks) == len(new_peaks)
        assert np.abs(old_peaks - new_peaks).max() <= 1
        if (old_peaks == new_peaks).all():
            identical.append((subject, phase))
            with pytest.warns(FutureWarning):
                old = EcgProcessor.hrv_process(rpeaks=legacy, hrv_types="all", correct_rpeaks=True, sampling_rate=FS)
            _assert_hrv_matches_legacy(new, old, f"{subject} {phase}")
        else:
            moved.append((subject, phase))
            # MeanNN is unaffected by one-sample shifts of interior peaks up to the shifted end points
            with pytest.warns(FutureWarning):
                old = EcgProcessor.hrv_process(rpeaks=legacy, hrv_types="all", correct_rpeaks=True, sampling_rate=FS)
            assert new["HRV_MeanNN"] == pytest.approx(old["HRV_MeanNN"].iloc[0], abs=2 * 1000 / FS / len(old_peaks))
    assert identical == [("Vp02", "Baseline")]
    assert len(moved) == 7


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


@pytest.mark.parametrize(
    "bad_fs",
    [
        0,
        -1,
        float("nan"),
        float("inf"),
        True,
        np.bool_(True),
        "256",
        np.timedelta64(250, "s"),
        np.timedelta64(4, "ns"),
        np.datetime64("2024-01-01"),
        pd.Timedelta(seconds=1),
        10**400,
        None,
    ],
)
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


def test_too_few_rpeaks_give_nan_row_and_warning_for_that_phase_only(protocol, rpeak_data):
    # re-pinned: used to raise InsufficientRPeaksError and abort the whole run (see test_ecg_error_contract.py)
    protocol.compute_hrv_results("ref", sampling_rate_hz=FS)
    data = {s: {p: df.copy() for p, df in phases.items()} for s, phases in rpeak_data.items()}
    data["Vp01"]["Baseline"] = data["Vp01"]["Baseline"].iloc[:3]
    protocol.rpeak_data["Study"] = data
    with pytest.warns(UserWarning, match="subject 'Vp01', phase 'Baseline'"):
        protocol.compute_hrv_results("x", sampling_rate_hz=FS)
    ref, res = protocol.hrv_results["ref"], protocol.hrv_results["x"]
    assert res.loc[("Vp01", "Baseline")].isna().all()
    pd.testing.assert_frame_equal(res.drop(index=("Vp01", "Baseline")), ref.drop(index=("Vp01", "Baseline")))


def _synthetic_rpeaks(n=200, fs=250, pattern=(245, 255)):
    """R-peaks with exact beats at integer seconds for every second beat (RR alternates 0.98 s / 1.02 s)."""
    rr = np.resize(np.asarray(pattern), n)
    samples = np.concatenate([[0], np.cumsum(rr)[:-1]])
    times = pd.Timestamp("2024-01-01 10:00:00") + pd.to_timedelta(samples / fs, unit="s")
    return pd.DataFrame({"r_peak_time": times, "r_peak_sample": samples, "rr_interval_ms": rr / fs * 1000}).rename_axis(
        "heartbeat_id"
    )


SUBPHASES = {"A": 60, "B": 60}
TIME_ONLY = HrvExtraction(hrv_types="time")


def _subphase_protocol(rpeaks_by_subject):
    protocol = BaseProtocol(name="test")
    protocol.rpeak_data["Study"] = {s: {"P": df} for s, df in rpeaks_by_subject.items()}
    return protocol


def _compute_subphases(protocol, **kwargs):
    protocol.compute_hrv_results(
        "sub",
        split_into_subphases=True,
        sampling_rate_hz=250,
        hrv_extraction_algo=TIME_ONLY,
        params={"split_into_subphases": SUBPHASES},
        **kwargs,
    )
    return protocol.hrv_results["sub"]


def test_split_into_subphases_boundary_beat_only_in_earlier_subphase():
    from biopsykit.protocols._utils import _split_rpeak_dict_into_subphases  # noqa: PLC0415

    rpeaks = _synthetic_rpeaks()
    start = rpeaks["r_peak_time"].iloc[0]
    split = _split_rpeak_dict_into_subphases({"S": rpeaks}, SUBPHASES)["S"]
    a, b = split["A"], split["B"]
    pd.testing.assert_frame_equal(
        a,
        rpeaks[rpeaks["r_peak_time"] < start + pd.Timedelta(seconds=60)]
        .reset_index(drop=True)
        .rename_axis("heartbeat_id"),
    )
    expected_b = rpeaks[
        (rpeaks["r_peak_time"] >= start + pd.Timedelta(seconds=60))
        & (rpeaks["r_peak_time"] <= start + pd.Timedelta(seconds=120))
    ]
    pd.testing.assert_frame_equal(b, expected_b.reset_index(drop=True).rename_axis("heartbeat_id"))
    # the beat exactly at 60 s belongs only to the later subphase (issue #131), the first beat (t = 0) to A; the
    # last of consecutive subphases is closed at its end, so the beat exactly at 120 s is kept in B
    assert b["r_peak_sample"].iloc[0] == 60 * 250
    assert a["r_peak_sample"].iloc[-1] < b["r_peak_sample"].iloc[0]
    assert b["r_peak_sample"].iloc[-1] == 120 * 250
    assert (len(a), len(b)) == (60, 61)
    assert len(a) + len(b) == int((rpeaks["r_peak_time"] <= start + pd.Timedelta(seconds=120)).sum())


def test_subphase_hrv_values_match_reference_slices():
    rpeaks = _synthetic_rpeaks()
    result = _compute_subphases(_subphase_protocol({"S1": rpeaks}))
    start = rpeaks["r_peak_time"].iloc[0]
    for name, (lo, hi) in {"A": (0, 60), "B": (60, 120)}.items():
        # [lo, hi), the last of consecutive subphases is closed at its end
        end = start + pd.Timedelta(seconds=hi)
        in_end = rpeaks["r_peak_time"] <= end if name == "B" else rpeaks["r_peak_time"] < end
        ref = rpeaks[(rpeaks["r_peak_time"] >= start + pd.Timedelta(seconds=lo)) & in_end]
        correction, extraction = resolve_hrv_algos("default", TIME_ONLY)
        expected = compute_hrv_from_rpeaks(ref, 250, correction, extraction).iloc[0]
        np.testing.assert_allclose(result.loc[("S1", "P", name)].to_numpy(float), expected.to_numpy(float), rtol=1e-12)
    assert list(result.index.names) == ["subject", "phase", "subphase"]


def test_split_without_duplicate_removal_of_last_duration_zero():
    from biopsykit.protocols._utils import _split_rpeak_dict_into_subphases  # noqa: PLC0415

    rpeaks = _synthetic_rpeaks(n=100, pattern=(300,))  # 1.2 s spacing
    split = _split_rpeak_dict_into_subphases({"S": rpeaks}, {"A": 60, "B": 0})["S"]
    assert len(split["A"]) == 50
    # B lasts until the last R-peak (and is not cut after len(data) = 100 seconds)
    assert split["B"]["r_peak_sample"].iloc[-1] == rpeaks["r_peak_sample"].iloc[-1]
    assert len(split["B"]) == 50  # the beat exactly at 60 s belongs only to B
    assert len(split["A"]) + len(split["B"]) == len(rpeaks)


@pytest.mark.parametrize(("nat_beat", "nan_subphases"), [(30, ["A"]), (90, ["B"]), (0, ["A", "B"]), (199, [])])
def test_nat_in_r_peak_time_gives_nan_for_affected_subphase_only(nat_beat, nan_subphases):
    rpeaks = _synthetic_rpeaks()
    reference = _compute_subphases(_subphase_protocol({"S1": rpeaks}))
    broken = rpeaks.copy()
    broken.loc[nat_beat, "r_peak_time"] = pd.NaT
    result = _compute_subphases(_subphase_protocol({"S1": broken}))
    assert result.shape == reference.shape
    for name in ["A", "B"]:
        row = result.loc[("S1", "P", name)]
        if name in nan_subphases:
            assert row.isna().all()
        else:
            np.testing.assert_allclose(row.to_numpy(float), reference.loc[("S1", "P", name)].to_numpy(float))


def test_nat_at_subphase_boundary_marks_both_neighbors_nan():
    rpeaks = _synthetic_rpeaks()
    rpeaks.loc[60, "r_peak_time"] = pd.NaT
    result = _compute_subphases(_subphase_protocol({"S1": rpeaks}))
    assert result.isna().all(axis=1).all()


def test_non_increasing_r_peak_time_raises():
    rpeaks = _synthetic_rpeaks()
    swapped = rpeaks.copy()
    swapped["r_peak_time"] = swapped["r_peak_time"].to_numpy()[::-1]
    with pytest.raises(ValueError, match="increasing"):
        _compute_subphases(_subphase_protocol({"S1": swapped}))
    duplicate = rpeaks.copy()
    duplicate.loc[11, "r_peak_time"] = duplicate.loc[10, "r_peak_time"]
    with pytest.raises(ValueError, match="increasing"):
        _compute_subphases(_subphase_protocol({"S1": duplicate}))


def test_empty_recording_gives_nan_and_does_not_abort():
    rpeaks = _synthetic_rpeaks()
    empty = rpeaks.iloc[0:0]
    assert len(empty) == 0
    reference = _compute_subphases(_subphase_protocol({"S2": rpeaks}))
    result = _compute_subphases(_subphase_protocol({"S1": empty, "S2": rpeaks}))
    assert result.loc["S1"].isna().all(axis=None)
    assert result.shape == (4, reference.shape[1])
    pd.testing.assert_frame_equal(result.loc[["S2"]], reference)
    # without subphases
    protocol = _subphase_protocol({"S1": empty, "S2": rpeaks})
    protocol.compute_hrv_results("plain", sampling_rate_hz=250, hrv_extraction_algo=TIME_ONLY)
    assert protocol.hrv_results["plain"].loc[("S1", "P")].isna().all()
    assert np.isfinite(protocol.hrv_results["plain"].loc[("S2", "P"), "HRV_MeanNN"])


def test_empty_typed_pipeline_result_gives_nan():
    from biopsykit.signals.ecg.event_extraction import RPeakExtractionNeurokit  # noqa: PLC0415

    ecg = pd.DataFrame({"ecg": np.zeros(1)}, index=pd.date_range("2024-01-01", periods=1, freq="4ms", name="time"))
    empty = RPeakExtractionNeurokit(handle_missing_events="ignore").extract(ecg=ecg, sampling_rate_hz=250).points_
    assert len(empty) == 0
    result = _compute_subphases(_subphase_protocol({"S1": empty}))
    assert result.shape[0] == 2
    assert result.isna().all(axis=None)


def test_single_missing_phase_returns_full_nan_schema(protocol, rpeak_data):
    protocol.compute_hrv_results("ref", sampling_rate_hz=FS)
    expected_columns = protocol.hrv_results["ref"].columns
    broken = rpeak_data["Vp01"]["Baseline"].astype({"r_peak_sample": float})
    broken.loc[3, "r_peak_sample"] = np.nan
    protocol.rpeak_data["Study"] = {"Vp01": {"Baseline": broken}}
    protocol.compute_hrv_results("one", sampling_rate_hz=FS)
    result = protocol.hrv_results["one"]
    assert result.shape == (1, 36)
    assert list(result.columns) == list(expected_columns)
    assert result["HRV_MeanNN"].isna().all()  # no KeyError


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


def test_rr_distribution_plot_bins_match_rr_intervals_from_samples(rpeak_data):
    rpeaks = rpeak_data["Vp01"]["Baseline"]
    rri = np.diff(rpeaks["r_peak_sample"].to_numpy(float)) / FS * 1000
    counts, edges = np.histogram(rri, bins=10)
    _, ax = rr_distribution_plot(rpeaks, FS)
    bars = sorted(ax.patches, key=lambda p: p.get_x())
    np.testing.assert_allclose([p.get_height() for p in bars], counts)
    np.testing.assert_allclose([p.get_x() for p in bars], edges[:-1])
    np.testing.assert_allclose([p.get_x() + p.get_width() for p in bars], edges[1:])


def test_poincare_plot_statistics_match_rr_intervals_from_samples(rpeak_data):
    rpeaks = rpeak_data["Vp01"]["Baseline"]
    rri = np.diff(rpeaks["r_peak_sample"].to_numpy(float)) / FS * 1000
    sd1 = np.std(np.diff(rri), ddof=1) / np.sqrt(2)
    sd2 = np.sqrt(2 * np.std(rri, ddof=1) ** 2 - sd1**2)
    _, axs = hrv_poincare_plot(rpeaks, FS)
    legend = [t.get_text() for t in axs[0].get_legend().get_texts()]
    assert legend[0] == f"SD1: ${sd1:.3f} ms$"
    assert legend[1] == f"SD2: ${sd2:.3f} ms$"


def test_legacy_plot_usage_is_rejected_consistently(rpeak_data):
    rpeaks = rpeak_data["Vp01"]["Baseline"]
    legacy_processor = object.__new__(EcgProcessor)  # isinstance check only; avoids the constructor warning
    plots = [hrv_plot, rr_distribution_plot, hrv_poincare_plot, hrv_frequency_plot]
    for plot in plots:
        with pytest.raises(TypeError, match="sampling_rate_hz"):
            plot(legacy_processor, "Data")
        with pytest.raises(TypeError, match="sampling_rate_hz"):
            plot(rpeaks, 250, sampling_rate=500)
        with pytest.raises(TypeError, match="sampling_rate_hz"):
            plot(ecg_processor=legacy_processor, key="Data")
    with pytest.raises(TypeError, match="sampling_rate_hz"):
        hrv_plot(rpeaks, FS, ecg_processor=object())
    assert plt.get_fignums() == []


def test_hrv_plots_validate_input(rpeak_data):
    rpeaks = rpeak_data["Vp01"]["Baseline"]
    with pytest.raises(ValueError, match="legacy"):
        hrv_plot(rpeaks.rename(columns={"r_peak_sample": "R_Peak_Idx", "rr_interval_ms": "RR_Interval"}), FS)
    for bad in (0, np.timedelta64(250, "s"), 10**400):
        with pytest.raises(ValueError, match="sampling_rate_hz"):
            rr_distribution_plot(rpeaks, bad)
    with pytest.raises(ValueError, match="missing"):
        hrv_poincare_plot(rpeaks.astype({"r_peak_sample": float}).assign(r_peak_sample=np.nan), FS)
    with pytest.raises(InsufficientRPeaksError):
        hrv_frequency_plot(rpeaks.iloc[:3], FS)


def test_non_positive_rr_intervals_raise(protocol, rpeak_data):
    base = rpeak_data["Vp01"]["Baseline"]
    protocol.compute_hrv_results("ref", sampling_rate_hz=FS)
    for bad in (-1000.0, 0.0):
        broken = base.assign(rr_interval_ms=np.where(base.index == 10, bad, base["rr_interval_ms"]))
        _with_phase(protocol, broken)
        with pytest.raises(ValueError, match="positive"):
            protocol.compute_hrv_results("x", sampling_rate_hz=FS)
        with pytest.raises(ValueError, match="positive"):
            hrv_plot(broken, FS)
    # a non-positive RR interval is irrelevant (and allowed) without correction
    _with_phase(protocol, base.assign(rr_interval_ms=-1.0))
    protocol.compute_hrv_results("nocorr", sampling_rate_hz=FS, hrv_r_peak_correction_algo=None)
    assert np.isfinite(protocol.hrv_results["nocorr"].filter(regex="MeanNN|MeanHR").to_numpy(float)).all()


def test_nan_rr_interval_is_excluded_as_gap(protocol, rpeak_data):
    # a missing RR interval spans a gap in the ECG: it is excluded from the HRV instead of making the phase NaN
    base = rpeak_data["Vp01"]["Baseline"]
    _with_phase(protocol, base.assign(rr_interval_ms=np.where(base.index == 10, np.nan, base["rr_interval_ms"])))
    protocol.compute_hrv_results("x", sampling_rate_hz=FS)
    result = protocol.hrv_results["x"]
    assert np.isfinite(result[["HRV_MeanNN", "HRV_SDNN", "HRV_RMSSD"]].to_numpy(float)).all()


def test_complex_values_are_rejected(protocol, rpeak_data):
    base = rpeak_data["Vp01"]["Baseline"]
    for column in ("r_peak_sample", "rr_interval_ms"):
        _with_phase(protocol, base.assign(**{column: base[column].astype(complex)}))
        with pytest.raises(ValueError, match="real-valued"):
            protocol.compute_hrv_results("x", sampling_rate_hz=FS)
    with pytest.raises(ValidationError):
        is_r_peak_result_dataframe(base.assign(r_peak_sample=base["r_peak_sample"] + 1j))


# --- review round 2 ----------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_pipeline_rpeaks():
    """R-peaks of the first 120 s of both example ECGs (non-periodic, real rhythm) from the pipeline."""
    from biopsykit.example_data import get_ecg_example, get_ecg_example_02  # noqa: PLC0415
    from biopsykit.signals.ecg import EcgProcessingPipeline  # noqa: PLC0415

    result = {}
    for subject, getter in (("Vp01", get_ecg_example), ("Vp02", get_ecg_example_02)):
        ecg, fs = getter()

        class Recording:
            pass

        recording = Recording()
        recording.ecg = ecg.iloc[: int(fs * 120)]
        recording.sampling_rate_hz = fs
        pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline(compute_hrv=False).run(recording)
        result[subject] = (pipeline.rpeaks_.copy(), fs)
    return result


@pytest.mark.parametrize("nat_rows", [[0], [0, 1], [0, 1, 2]])
@pytest.mark.parametrize("broken_subject", SUBJECTS)
def test_leading_nat_makes_all_subphases_of_that_recording_nan(real_pipeline_rpeaks, broken_subject, nat_rows):
    from biopsykit.protocols._utils import _split_rpeak_dict_into_subphases  # noqa: PLC0415

    other_subject = next(s for s in SUBJECTS if s != broken_subject)
    broken = real_pipeline_rpeaks[broken_subject][0].copy()
    broken.loc[nat_rows, "r_peak_time"] = pd.NaT
    complete_other = real_pipeline_rpeaks[other_subject][0]
    fs = real_pipeline_rpeaks[other_subject][1]
    assert fs == real_pipeline_rpeaks[broken_subject][1]

    # the origin of the subphase times is unknown: no subphase is shifted or reconstructed, all are empty
    split = _split_rpeak_dict_into_subphases({"S": broken}, SUBPHASES)["S"]
    assert [len(v) for v in split.values()] == [0, 0]

    def hrv(data):
        protocol = _subphase_protocol(data)
        protocol.compute_hrv_results(
            "x",
            split_into_subphases=True,
            sampling_rate_hz=fs,
            hrv_extraction_algo=TIME_ONLY,
            params={"split_into_subphases": SUBPHASES},
        )
        return protocol.hrv_results["x"]

    reference = hrv({broken_subject: real_pipeline_rpeaks[broken_subject][0], other_subject: complete_other})
    result = hrv({broken_subject: broken, other_subject: complete_other})
    # full NaN schema for both subphases of the broken recording
    assert result.shape == reference.shape
    assert list(result.columns) == list(reference.columns)
    assert result.loc[broken_subject].isna().all(axis=None)
    assert reference.loc[broken_subject].notna().any(axis=None)
    # the other, complete recording is bit-identical to the all-complete run (and to a run on its own)
    pd.testing.assert_frame_equal(result.loc[[other_subject]], reference.loc[[other_subject]], check_exact=True)
    alone = hrv({other_subject: complete_other})
    pd.testing.assert_frame_equal(result.loc[[other_subject]], alone, check_exact=True)


def test_leading_nat_with_irregular_rhythm_gives_all_nan_subphases():
    rng = np.random.default_rng(3)
    steps = np.round(250 * (0.8 + 0.08 * rng.random(220))).astype(int)
    rpeaks = _synthetic_rpeaks(n=len(steps), pattern=steps)
    broken = rpeaks.copy()
    broken.loc[0, "r_peak_time"] = pd.NaT
    result = _compute_subphases(_subphase_protocol({"S1": broken, "S2": rpeaks}))
    reference = _compute_subphases(_subphase_protocol({"S2": rpeaks}))
    assert result.loc["S1"].isna().all(axis=None)
    pd.testing.assert_frame_equal(result.loc[["S2"]], reference, check_exact=True)


def test_nat_in_second_beat_is_not_a_leading_nat():
    """Only a missing time of the first beat makes the origin unknown; later NaT use the neighbour rule."""
    rpeaks = _synthetic_rpeaks()
    reference = _compute_subphases(_subphase_protocol({"S1": rpeaks}))
    broken = rpeaks.copy()
    broken.loc[1, "r_peak_time"] = pd.NaT
    result = _compute_subphases(_subphase_protocol({"S1": broken}))
    assert result.loc[("S1", "P", "A")].isna().all()
    pd.testing.assert_series_equal(result.loc[("S1", "P", "B")], reference.loc[("S1", "P", "B")], check_exact=True)


def test_open_ended_last_subphase_includes_the_final_beat():
    from biopsykit.protocols._utils import _split_rpeak_dict_into_subphases  # noqa: PLC0415

    rpeaks = _synthetic_rpeaks(n=100, fs=256, pattern=(211,))
    assert rpeaks["r_peak_sample"].iloc[-1] == 20889  # 81.597656250 s
    split = _split_rpeak_dict_into_subphases({"S": rpeaks}, {"A": 60, "B": 0})["S"]
    assert split["B"]["r_peak_sample"].iloc[-1] == 20889
    assert len(split["B"]) == 27
    assert len(split["A"]) == 73
    # a missing last time makes the open-ended subphase NaN but never drops other beats silently
    broken = rpeaks.copy()
    broken.loc[99, "r_peak_time"] = pd.NaT
    split = _split_rpeak_dict_into_subphases({"S": broken}, {"A": 60, "B": 0})["S"]
    assert len(split["B"]) == 0
    assert len(split["A"]) == 73


def test_duplicate_required_columns_are_invalid_not_attribute_errors(rpeak_data):
    base = rpeak_data["Vp01"]["Baseline"]
    for column in ("r_peak_sample", "rr_interval_ms"):
        duplicated = pd.concat([base, base[[column]]], axis=1)
        with pytest.raises(ValidationError, match="duplicated"):
            is_r_peak_result_dataframe(duplicated, require_rr_interval=True)
        assert is_r_peak_result_dataframe(duplicated, require_rr_interval=True, raise_exception=False) is False
        with pytest.raises(ValueError, match="duplicated"):
            hrv_plot(duplicated, FS)
        protocol = BaseProtocol(name="dup")
        protocol.rpeak_data["Study"] = {"S": {"P": duplicated}}
        with pytest.raises(ValueError, match="duplicated"):
            protocol.compute_hrv_results("x", sampling_rate_hz=FS)


@pytest.mark.parametrize("fs", [0.5, 1, 4, 1000])
def test_nan_schema_is_independent_of_the_sampling_rate(fs):
    rpeaks = pd.DataFrame({"r_peak_sample": [0.0, np.nan, 20.0, 30.0], "rr_interval_ms": [1.0, 1.0, 1.0, 1.0]})
    reference = None
    for hrv_types in ("time", "default", "all"):
        correction, extraction = resolve_hrv_algos("default", HrvExtraction(hrv_types))
        row = compute_hrv_from_rpeaks(rpeaks, fs, correction, extraction)
        assert row.shape[0] == 1
        assert row.isna().all(axis=None)
        if hrv_types == "all":
            reference = row
    correction, extraction = resolve_hrv_algos("default", HrvExtraction("all"))
    expected = compute_hrv_from_rpeaks(rpeaks, 256, correction, extraction)
    assert list(reference.columns) == list(expected.columns)
    assert expected.shape[1] > 90


def test_rpeak_boundary_convention_partitions_beats_and_matches_numeric_rule():
    """Boundary beats belong to the later subphase only; same rule as the numeric/datetime HR splitter (#131)."""
    from biopsykit.protocols._utils import _split_rpeak_dict_into_subphases  # noqa: PLC0415

    rpeaks = _synthetic_rpeaks(n=200)
    for subphases in ({"A": 30, "B": 30, "C": 0}, {"A": 60, "B": 60, "C": 40}, {"A": (0, 60), "B": (60, 120)}):
        split = _split_rpeak_dict_into_subphases({"S": rpeaks}, subphases)["S"]
        samples = np.concatenate([df["r_peak_sample"].to_numpy() for df in split.values()])
        assert len(np.unique(samples)) == len(samples)  # no beat in two subphases
        if list(subphases.values())[-1] == 0:
            assert len(samples) == len(rpeaks)  # nothing lost for an open-ended last subphase
    # exact boundary beats (multiples of 30 s) are only in the later subphase
    split = _split_rpeak_dict_into_subphases({"S": rpeaks}, {"A": 30, "B": 30, "C": 0})["S"]
    assert split["A"]["r_peak_sample"].iloc[-1] < 30 * 250
    assert split["B"]["r_peak_sample"].iloc[0] == 30 * 250
    assert split["B"]["r_peak_sample"].iloc[-1] < 60 * 250
    assert split["C"]["r_peak_sample"].iloc[0] == 60 * 250
    # t = 0: the first beat is in the first subphase
    assert split["A"]["r_peak_sample"].iloc[0] == 0
