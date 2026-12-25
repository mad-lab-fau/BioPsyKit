"""Respiration rate of signals with too few respiration cycles."""

import numpy as np
import pytest

from biopsykit.signals.rsp import RspProcessor


@pytest.mark.parametrize(
    "signal",
    [
        np.ones(100),
        np.zeros(100),
        np.array([]),
        # a single breath: one peak, hence no cycle
        np.sin(np.linspace(0, 2 * np.pi, 100)),
        # two peaks, but no trough between them
        np.concatenate([np.zeros(20), [1.0], np.zeros(20), [1.0], np.zeros(20)]),
    ],
)
def test_rsp_compute_rate_without_cycles_is_nan(signal):
    """Return NaN if no rate can be computed."""
    assert np.isnan(RspProcessor.rsp_compute_rate(signal, 10))


@pytest.mark.parametrize("seconds", [14, 40])
def test_rsp_compute_rate_with_cycles(seconds):
    """Keep computing the rate from two or more cycles."""
    # 0.25 Hz = 15 breaths per minute
    time = np.arange(0, seconds, 0.1)
    assert RspProcessor.rsp_compute_rate(np.sin(2 * np.pi * 0.25 * time), 10) == pytest.approx(15)
