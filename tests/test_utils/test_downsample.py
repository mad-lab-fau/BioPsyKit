"""Time-axis and sampling-grid regressions for signal downsampling."""

import numpy as np
import pandas as pd
import pytest

from biopsykit.utils.array_handling import downsample


@pytest.mark.parametrize("fs_out", [25, 30])
@pytest.mark.parametrize("as_frame", [False, True])
def test_channels_are_processed_independently(fs_out, as_frame):
    time = np.arange(203) / 100
    values = np.column_stack([np.sin(2 * np.pi * time), np.cos(4 * np.pi * time), time])
    data = pd.DataFrame(values) if as_frame else values.copy()
    result = downsample(data, 100, fs_out)
    expected = np.column_stack([downsample(values[:, channel], 100, fs_out) for channel in range(3)])
    np.testing.assert_allclose(result, expected)
    np.testing.assert_array_equal(np.asarray(data), values)


def test_noninteger_grid_uses_requested_sampling_rate(monkeypatch):
    # A ramp and identity filtering make the sampling coordinates directly observable.
    monkeypatch.setattr("biopsykit.utils.array_handling.signal.filtfilt", lambda *, x, **kwargs: x)
    result = downsample(np.arange(201, dtype=float), 100, 30)
    np.testing.assert_allclose(result, np.arange(60) * 100 / 30)


@pytest.mark.parametrize(
    "fs_in, fs_out", [(0, 30), (100, 0), (-1, 1), (100, -1), (np.nan, 30), (100, np.inf), (100, 101), (True, 1)]
)
def test_invalid_rates_raise_clear_error(fs_in, fs_out):
    with pytest.raises(ValueError, match="sampling rates"):
        downsample(np.arange(100, dtype=float), fs_in, fs_out)


def test_equal_rate_is_an_independent_copy():
    data = np.arange(12, dtype=float).reshape(4, 3)
    result = downsample(data, 100, 100)
    np.testing.assert_array_equal(result, data)
    assert not np.shares_memory(result, data)
