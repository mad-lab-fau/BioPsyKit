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
