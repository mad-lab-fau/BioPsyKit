"""``RPeakOutlierCorrectionHrvLipponen2019`` must keep the sample positions of regular rhythms.

The R-peak positions are rebuilt from the cumulative RR intervals in milliseconds. Truncating (instead of rounding)
this floating-point sum moved peaks by one sample, which created artificial RR variability.
"""

import numpy as np
import pandas as pd
import pytest

from biopsykit.signals.ecg.hrv_extraction import HrvExtraction
from biopsykit.signals.ecg.outlier_correction import RPeakOutlierCorrectionHrvLipponen2019

SAMPLING_RATES = [250, 256, 360, 500, 1000]


def _rpeaks(samples: np.ndarray, fs: float) -> pd.DataFrame:
    rr_ms = np.append(np.diff(samples) / fs * 1000, np.nan)
    rr_ms[-1] = np.nanmean(rr_ms)
    return pd.DataFrame({"r_peak_sample": samples, "rr_interval_ms": rr_ms}).rename_axis("heartbeat_id")


@pytest.mark.parametrize("fs", SAMPLING_RATES)
@pytest.mark.parametrize("spacing", ["reviewer_222", "333", "417", "0.85_s", "1.2_s"])
def test_constant_rhythm_keeps_sample_positions_and_has_no_variability(fs, spacing):
    step = {"reviewer_222": 222, "333": 333, "417": 417, "0.85_s": round(0.85 * fs), "1.2_s": round(1.2 * fs)}[spacing]
    samples = 1000 + step * np.arange(301)
    rpeaks = _rpeaks(samples, fs)

    corrected = RPeakOutlierCorrectionHrvLipponen2019().correct_outlier(rpeaks=rpeaks, sampling_rate_hz=fs).points_

    assert corrected["r_peak_sample"].dtype == np.int64
    np.testing.assert_array_equal(corrected["r_peak_sample"].to_numpy(), samples)
    hrv = HrvExtraction("time").extract(rpeaks=corrected, sampling_rate_hz=fs).hrv_extracted_.iloc[0]
    assert hrv["HRV_RMSSD"] == pytest.approx(0, abs=1e-9)
    assert hrv["HRV_SDNN"] == pytest.approx(0, abs=1e-9)
    assert hrv["HRV_MeanNN"] == pytest.approx(step / fs * 1000)


def test_colliding_rounded_positions_raise_instead_of_returning_duplicate_peaks():
    # 250 Hz, RR 1006, 4, 1000 ms: positions 0, 251.5, 252.5, 502.5 round (ties to even) to 0, 252, 252, 502
    rpeaks = pd.DataFrame({"r_peak_sample": [0, 252, 252, 502], "rr_interval_ms": [1006.0, 4.0, 1000.0, 1000.0]})
    with pytest.raises(ValueError, match="strictly increasing"):
        RPeakOutlierCorrectionHrvLipponen2019().correct_outlier(rpeaks=rpeaks, sampling_rate_hz=250)


def test_colliding_positions_raise_in_protocol():
    from biopsykit.protocols import BaseProtocol  # noqa: PLC0415

    # strictly increasing input positions (passes input validation); only the reconstruction collides: 0, 252, 252, 502
    rpeaks = pd.DataFrame({"r_peak_sample": [0, 252, 253, 503], "rr_interval_ms": [1006.0, 4.0, 1000.0, 1000.0]})
    protocol = BaseProtocol(name="collision")
    protocol.rpeak_data["Study"] = {"S": {"P": rpeaks}}
    with pytest.raises(ValueError, match="reconstructed R-peak samples are not strictly increasing"):
        protocol.compute_hrv_results("x", sampling_rate_hz=250, hrv_extraction_algo=HrvExtraction("time"))


@pytest.mark.parametrize("bad_rr", [0.0, -1000.0])
def test_non_positive_rr_intervals_raise_in_direct_calls(bad_rr):
    samples = 1000 + 250 * np.arange(10)
    rpeaks = _rpeaks(samples, 250)
    rpeaks.loc[4, "rr_interval_ms"] = bad_rr
    with pytest.raises(ValueError, match="strictly increasing"):
        RPeakOutlierCorrectionHrvLipponen2019().correct_outlier(rpeaks=rpeaks, sampling_rate_hz=250)


def test_unused_last_rr_interval_may_be_missing_but_infinite_values_raise():
    samples = 1000 + 250 * np.arange(20)
    reference = RPeakOutlierCorrectionHrvLipponen2019().correct_outlier(
        rpeaks=_rpeaks(samples, 250), sampling_rate_hz=250
    )
    rpeaks = _rpeaks(samples, 250)
    rpeaks.loc[len(rpeaks) - 1, "rr_interval_ms"] = np.nan
    result = RPeakOutlierCorrectionHrvLipponen2019().correct_outlier(rpeaks=rpeaks, sampling_rate_hz=250)
    pd.testing.assert_frame_equal(result.points_, reference.points_)

    for column, row, value in (
        ("rr_interval_ms", 5, np.inf),
        ("r_peak_sample", 0, np.nan),
        ("r_peak_sample", 0, np.inf),
        ("r_peak_sample", 0, -np.inf),
    ):
        broken = _rpeaks(samples, 250).astype({"r_peak_sample": float})
        broken.loc[row, column] = value
        with pytest.raises(ValueError, match="present and finite"):
            RPeakOutlierCorrectionHrvLipponen2019().correct_outlier(rpeaks=broken, sampling_rate_hz=250)


@pytest.mark.parametrize("gap_rows", [[5], [0, 5], [5, 6], [17, 18]])
def test_missing_rr_interval_splits_into_segments(gap_rows):
    # a missing RR interval spans a gap: both sides are corrected separately, each from its measured first R-peak
    fs = 250
    samples = 1000 + 250 * np.arange(20)
    samples[6:] += 1000  # 4 s gap between R-peak 5 and 6
    rpeaks = _rpeaks(samples, fs)
    rpeaks.loc[gap_rows, "rr_interval_ms"] = np.nan
    result = RPeakOutlierCorrectionHrvLipponen2019().correct_outlier(rpeaks=rpeaks, sampling_rate_hz=fs).points_
    assert list(result.columns) == ["r_peak_sample", "rr_interval_ms"]
    # a regular rhythm keeps its sample positions, also directly after each gap
    np.testing.assert_array_equal(result["r_peak_sample"], np.delete(samples, []))
    expected_rr = np.append(np.diff(samples) / fs * 1000, np.nan)
    expected_rr[gap_rows] = np.nan
    np.testing.assert_array_equal(result["rr_interval_ms"], expected_rr)


def test_output_rr_interval_matches_corrected_samples_without_gaps():
    fs = 250
    samples = 1000 + 250 * np.arange(20)
    result = RPeakOutlierCorrectionHrvLipponen2019().correct_outlier(rpeaks=_rpeaks(samples, fs), sampling_rate_hz=fs)
    rr = result.points_["rr_interval_ms"].to_numpy()
    np.testing.assert_allclose(rr[:-1], np.diff(result.points_["r_peak_sample"]) / fs * 1000)
    assert np.isnan(rr[-1])
