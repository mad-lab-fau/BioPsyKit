"""Missing ECG samples (NaN gaps) stay missing through preprocessing, R-peak extraction, correction and HRV."""

import warnings
from types import SimpleNamespace

import neurokit2 as nk
import numpy as np
import pandas as pd
import pytest

from biopsykit.example_data import get_ecg_example
from biopsykit.signals.ecg import EcgProcessingPipeline
from biopsykit.signals.ecg.event_extraction import RPeakExtractionNeurokit
from biopsykit.signals.ecg.hrv_extraction import HrvExtraction
from biopsykit.signals.ecg.outlier_correction import RPeakOutlierCorrection
from biopsykit.signals.ecg.preprocessing import EcgPreprocessingNeurokit

GAP_S = (20.0, 23.0)


@pytest.fixture(scope="module")
def example_60s():
    ecg, fs = get_ecg_example()
    return ecg.iloc[: int(60 * fs)].copy(), fs


def _with_gap(ecg: pd.DataFrame, fs: float, gap_s: tuple[float, float] = GAP_S) -> tuple[pd.DataFrame, np.ndarray]:
    gap = ecg.copy()
    missing = np.zeros(len(ecg), dtype=bool)
    missing[int(gap_s[0] * fs) : int(gap_s[1] * fs)] = True
    gap.loc[missing, "ecg"] = np.nan
    return gap, missing


def _quiet(func, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return func(*args, **kwargs)


# --- preprocessing ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["neurokit", "biosppy"])
def test_preprocessing_keeps_gap_and_filters_like_neurokit_elsewhere(method, example_60s):
    ecg, fs = example_60s
    ecg_gap, missing = _with_gap(ecg, fs)
    out = EcgPreprocessingNeurokit(method=method).clean(ecg=ecg_gap, sampling_rate_hz=fs).ecg_clean_
    np.testing.assert_array_equal(out["ecg"].isna().to_numpy(), missing)
    # outside the gap: exactly what NeuroKit gives when it fills the gap itself (forward, then backward fill)
    expected = nk.ecg_clean(ecg_gap["ecg"].ffill().bfill(), sampling_rate=fs, method=method)
    np.testing.assert_array_equal(out["ecg"].to_numpy()[~missing], np.asarray(expected)[~missing])


@pytest.mark.parametrize("method", ["neurokit", "biosppy"])
def test_preprocessing_without_missing_values_is_unchanged(method, example_60s):
    ecg, fs = example_60s
    out = EcgPreprocessingNeurokit(method=method).clean(ecg=ecg, sampling_rate_hz=fs).ecg_clean_
    np.testing.assert_array_equal(out["ecg"].to_numpy(), nk.ecg_clean(ecg["ecg"], sampling_rate=fs, method=method))


@pytest.mark.parametrize("dtype", ["float64", "Float64"])
def test_preprocessing_leading_and_trailing_gaps(dtype, example_60s):
    ecg, fs = example_60s
    ecg_gap = ecg.astype({"ecg": dtype})
    missing = np.zeros(len(ecg), dtype=bool)
    missing[:100] = True
    missing[-100:] = True
    ecg_gap.loc[missing, "ecg"] = np.nan if dtype == "float64" else pd.NA
    out = EcgPreprocessingNeurokit(method="neurokit").clean(ecg=ecg_gap, sampling_rate_hz=fs).ecg_clean_
    np.testing.assert_array_equal(out["ecg"].isna().to_numpy(), missing)


# --- R-peak extraction --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("gap_s", [GAP_S, (20.0, 20.004)])  # 3 s and a single sample
def test_extraction_detects_after_gap_and_marks_gap_interval(gap_s, example_60s):
    ecg, fs = example_60s
    ecg_gap, missing = _with_gap(ecg, fs, gap_s)
    clean = _quiet(EcgPreprocessingNeurokit(method="neurokit").clean, ecg=ecg_gap, sampling_rate_hz=fs).ecg_clean_
    algo = _quiet(RPeakExtractionNeurokit(handle_missing_events="ignore").extract, ecg=clean, sampling_rate_hz=fs)
    points = algo.points_
    samples = points["r_peak_sample"].to_numpy()
    gap_end = int(gap_s[1] * fs)

    # NeuroKit alone finds no R-peak after the first NaN; here the whole recording after the gap is covered
    assert not missing[samples].any()
    assert samples.max() > len(ecg) - 2 * fs
    assert (samples >= gap_end).sum() > 40

    # exactly the RR interval from the last R-peak before the gap to the first one after it is missing
    before_gap = samples < int(gap_s[0] * fs)
    expected_missing = np.zeros(len(samples), dtype=bool)
    expected_missing[np.flatnonzero(before_gap)[-1]] = True
    np.testing.assert_array_equal(points["rr_interval_ms"].isna().to_numpy(), expected_missing)
    np.testing.assert_array_equal(points["heart_rate_bpm"].isna().to_numpy(), expected_missing)
    assert np.isfinite(points.loc[~expected_missing, "rr_interval_ms"]).all()

    processed = algo.ecg_processed_
    assert processed["ecg_quality"].isna().to_numpy()[missing].all()
    np.testing.assert_array_equal(processed["heart_rate_bpm"].isna().to_numpy(), missing)
    assert (processed["r_peak_indicator"].to_numpy()[missing] == 0).all()


def test_extraction_warning_names_missing_samples(example_60s):
    ecg, fs = example_60s
    ecg_gap, missing = _with_gap(ecg, fs)
    with pytest.warns(UserWarning, match=f"{missing.sum()} missing samples .* RR intervals and heart rate"):
        RPeakExtractionNeurokit(handle_missing_events="warn").extract(ecg=ecg_gap, sampling_rate_hz=fs)


# --- outlier correction -------------------------------------------------------------------------------------------


def test_correction_imputes_outliers_but_keeps_gap_intervals_missing(example_60s):
    ecg, fs = example_60s
    ecg_gap, missing = _with_gap(ecg, fs)
    algo = _quiet(RPeakExtractionNeurokit(handle_missing_events="ignore").extract, ecg=ecg_gap, sampling_rate_hz=fs)
    rpeaks = algo.points_
    gap_row = rpeaks.index[rpeaks["rr_interval_ms"].isna()]
    assert len(gap_row) == 1
    outlier = pd.DataFrame({"is_outlier": False}, index=rpeaks.index)
    outlier.loc[gap_row[0] - 3, "is_outlier"] = True

    result = RPeakOutlierCorrection().correct_outlier(
        ecg=algo.ecg_processed_, rpeaks=rpeaks, outlier_detection_results=outlier
    )
    corrected = result.points_
    assert corrected["rr_interval_ms"].isna().sum() == 1
    assert pd.isna(corrected.loc[gap_row[0], "rr_interval_ms"])
    assert pd.isna(corrected.loc[gap_row[0], "heart_rate_bpm"])
    assert not pd.isna(corrected.loc[gap_row[0] - 3, "rr_interval_ms"])  # the outlier is imputed
    np.testing.assert_array_equal(result.ecg_processed_["heart_rate_bpm"].isna().to_numpy(), missing)


# --- HRV extraction -----------------------------------------------------------------------------------------------


def _gap_rpeaks(fs: float = 1000.0) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    rri = rng.normal(800, 40, 120).round()  # ms, at 1000 Hz one sample per ms
    rri[60] = 5000  # interval across a 4.2 s gap
    samples = np.concatenate([[1000], 1000 + np.cumsum(rri)]).astype(int)
    rr = np.append(rri, np.nan)
    rr[60] = np.nan
    rpeaks = pd.DataFrame({"r_peak_sample": samples, "rr_interval_ms": rr}).rename_axis("heartbeat_id")
    return rpeaks, rri, samples


def test_hrv_excludes_intervals_across_gaps():
    fs = 1000.0
    rpeaks, rri, samples = _gap_rpeaks(fs)
    hrv = HrvExtraction(hrv_types="hrv_time").extract(rpeaks=rpeaks, sampling_rate_hz=fs).hrv_extracted_
    valid = np.ones(len(rri), dtype=bool)
    valid[60] = False
    np.testing.assert_allclose(hrv["HRV_MeanNN"].iloc[0], rri[valid].mean())
    # successive differences across the gap are excluded as well
    diffs = np.delete(np.diff(rri), [59, 60])  # without the pairs (59, 60) and (60, 61)
    np.testing.assert_allclose(hrv["HRV_RMSSD"].iloc[0], np.sqrt(np.mean(diffs**2)))
    expected = nk.hrv_time({"RRI": rri[valid], "RRI_Time": samples[1:][valid] / fs}, sampling_rate=fs)
    pd.testing.assert_series_equal(
        hrv[expected.columns].iloc[0], expected.iloc[0], check_names=False, check_exact=False
    )


def test_hrv_without_gaps_or_rr_column_is_unchanged():
    fs = 1000.0
    rpeaks, _, samples = _gap_rpeaks(fs)
    complete = rpeaks.assign(rr_interval_ms=np.append(np.diff(samples), 800.0))
    with_rr = HrvExtraction(hrv_types="hrv_time").extract(rpeaks=complete, sampling_rate_hz=fs).hrv_extracted_
    without_rr = (
        HrvExtraction(hrv_types="hrv_time")
        .extract(rpeaks=complete[["r_peak_sample"]], sampling_rate_hz=fs)
        .hrv_extracted_
    )
    pd.testing.assert_frame_equal(with_rr, without_rr)
    expected = nk.hrv_time(complete["r_peak_sample"], sampling_rate=fs)
    np.testing.assert_array_equal(with_rr[expected.columns].to_numpy(), expected.to_numpy())


def test_hrv_is_nan_if_too_few_intervals_remain():
    fs = 1000.0
    samples = np.array([1000, 1800, 6000, 6800, 12000])
    rpeaks = pd.DataFrame({"r_peak_sample": samples, "rr_interval_ms": [800.0, np.nan, 800.0, np.nan, 800.0]})
    hrv = HrvExtraction(hrv_types="hrv_frequency").extract(rpeaks=rpeaks, sampling_rate_hz=fs).hrv_extracted_
    assert hrv.isna().all(axis=None)


# --- pipeline -----------------------------------------------------------------------------------------------------


def test_default_pipeline_keeps_gap_until_hrv(example_60s):
    ecg, fs = example_60s
    ecg_gap, missing = _with_gap(ecg, fs)
    run = lambda data: _quiet(  # noqa: E731
        EcgProcessingPipeline.get_default_biopsykit_pipeline().run, SimpleNamespace(ecg=data, sampling_rate_hz=fs)
    )
    reference = run(ecg)
    pipeline = run(ecg_gap)

    np.testing.assert_array_equal(pipeline.ecg_clean_["ecg"].isna().to_numpy(), missing)
    assert not missing[pipeline.rpeaks_raw_["r_peak_sample"].to_numpy()].any()
    assert pipeline.rpeaks_["rr_interval_ms"].isna().sum() == 1
    np.testing.assert_array_equal(pipeline.ecg_processed_["heart_rate_bpm"].isna().to_numpy(), missing)
    assert pipeline.rpeaks_hrv_["rr_interval_ms"].iloc[:-1].isna().sum() == 1

    # HRV of the recording with a 3 s gap stays close to the one without the gap
    hrv, ref = pipeline.hrv_extracted_.iloc[0], reference.hrv_extracted_.iloc[0]
    assert abs(hrv["HRV_MeanNN"] - ref["HRV_MeanNN"]) < 2
    assert abs(hrv["HRV_RMSSD"] - ref["HRV_RMSSD"]) < 3
