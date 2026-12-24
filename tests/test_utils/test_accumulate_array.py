"""Window handling of :func:`~biopsykit.utils.array_handling.accumulate_array`."""

import numpy as np
import pandas as pd
import pytest

from biopsykit.utils.array_handling import accumulate_array


@pytest.mark.parametrize("n_samples", [5, 10, 20])
def test_full_windows_add_no_extra_window(n_samples):
    data = np.arange(n_samples, dtype=float)
    result = accumulate_array(data, 10, 2)
    np.testing.assert_array_equal(result, data.reshape(-1, 5).sum(axis=1))


def test_incomplete_last_window_is_kept():
    result = accumulate_array(np.arange(12, dtype=float), 10, 2)
    np.testing.assert_array_equal(result, [10.0, 35.0, 21.0])


def test_dataframe_with_full_windows():
    index = pd.date_range("2024-01-01", periods=20, freq="100ms", tz="UTC")
    data = pd.DataFrame({"acc": np.ones(20)}, index=index)
    result = accumulate_array(data, 10, 1)
    assert list(result.columns) == ["acc"]
    np.testing.assert_array_equal(result["acc"], [10.0, 10.0])
    assert result.index[0] == index[0]
    assert result.index[-1] == index[10]


@pytest.mark.parametrize("data", [np.array([]), pd.DataFrame({"acc": []}, index=pd.DatetimeIndex([]))])
def test_empty_input_raises(data):
    with pytest.raises(ValueError, match="empty"):
        accumulate_array(data, 10, 2)
