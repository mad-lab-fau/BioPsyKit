"""Check the reviewed terminal detection and the absence of global NumPy shims."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from biopsykit.signals.ecg.event_extraction import QPeakExtractionMartinez2004Neurokit
from biopsykit.signals.ecg.hrv_extraction import HrvExtraction
from biopsykit.signals.ecg.segmentation import HeartbeatSegmentationNeurokit


def test_terminal_q_peak_is_within_the_heartbeat_and_precedes_r():
    path = Path(__file__).parent.parent / "test_data" / "pep" / "pep_test_ecg.csv"
    ecg = pd.read_csv(path, index_col=0)
    heartbeats = HeartbeatSegmentationNeurokit().extract(ecg=ecg, sampling_rate_hz=1000).heartbeat_list_
    points = (
        QPeakExtractionMartinez2004Neurokit(handle_missing_events="raise")
        .extract(ecg=ecg, heartbeats=heartbeats, sampling_rate_hz=1000)
        .points_
    )
    last = heartbeats.iloc[-1]
    q = points.iloc[-1]["q_peak_sample"]
    assert q == 9572
    assert last["start_sample"] <= q < last["r_peak_sample"] < last["end_sample"]
    assert ecg.iloc[int(q), 0] < ecg.iloc[int(last["r_peak_sample"]), 0]


def test_frequency_hrv_runs_without_injecting_a_numpy_alias():
    original_trapz = getattr(np, "trapz", None)
    rr = 800 + 40 * np.sin(np.arange(400) / 6)
    samples = np.r_[0, np.cumsum(rr[:-1])].astype(int)
    points = pd.DataFrame({"r_peak_sample": samples})
    result = HrvExtraction("frequency").extract(rpeaks=points, sampling_rate_hz=1000).hrv_extracted_
    assert not result.empty
    # Reference values from the dependency audit (NumPy 2.5.4, NeuroKit 0.2.13) for this exact synthetic input.
    assert result["HRV_HF"].iloc[0] == pytest.approx(5.609277150112332e-07, rel=1e-6, abs=0)
    assert result["HRV_LFHF"].iloc[0] == pytest.approx(402.1727250528795, rel=1e-6, abs=0)
    assert getattr(np, "trapz", None) is original_trapz
