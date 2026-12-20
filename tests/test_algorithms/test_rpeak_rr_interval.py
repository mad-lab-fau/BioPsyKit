"""Numerical regression tests for the forward RR interval and terminal estimate."""

import numpy as np
import pandas as pd
import pytest

from biopsykit.signals.ecg.event_extraction import RPeakExtractionNeurokit


@pytest.mark.parametrize(
    "samples, expected", [([1, 3, 5, 7, 9], [1000] * 5), ([1, 3, 7, 13], [1000, 2000, 3000, 2000])]
)
def test_terminal_rr_uses_only_observed_intervals(samples, expected):
    index = pd.timedelta_range("0s", periods=max(samples) + 1, freq="500ms", name="time")
    ecg = pd.DataFrame({"ecg_quality": 1.0, "r_peak_indicator": 0}, index=index)
    ecg.iloc[samples, ecg.columns.get_loc("r_peak_indicator")] = 1
    original = ecg.copy(deep=True)
    peaks = pd.DataFrame({"r_peak_sample": samples})

    result = RPeakExtractionNeurokit._extract_r_peaks(ecg, peaks, sampling_rate_hz=2)

    np.testing.assert_allclose(result["rr_interval_ms"], expected)
    np.testing.assert_array_equal(result["r_peak_time"], index[samples])
    np.testing.assert_array_equal(result["r_peak_sample"], samples)
    pd.testing.assert_frame_equal(ecg, original)
    assert result.index.name == "heartbeat_id"
