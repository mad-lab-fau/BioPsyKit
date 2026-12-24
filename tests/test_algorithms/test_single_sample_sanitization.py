"""Single-sample and short Series inputs keep their shape through sanitization and preprocessing."""

import math

import numpy as np
import pandas as pd
import pytest

from biopsykit.signals.ecg.preprocessing import EcgPreprocessingNeurokit
from biopsykit.signals.icg.preprocessing import IcgPreprocessingBandpass
from biopsykit.utils.array_handling import sanitize_input_series
from biopsykit.utils.exceptions import EcgProcessingError, InsufficientSignalDurationError


def _ecg_frame(values, index=None):
    values = np.asarray(values, dtype=float)
    index = pd.RangeIndex(len(values), name="sample") if index is None else index
    return pd.DataFrame({"ecg": values}, index=index)


def test_sanitize_input_series_keeps_one_row_and_rejects_bad_column_counts():
    """Keep index, name, and dtype for one row, keep leading/trailing NaN, and reject other column counts."""
    df = pd.DataFrame({"ecg": [1.0]}, index=pd.Index([5], name="sample"))
    out = sanitize_input_series(df, "ecg")
    assert isinstance(out, pd.Series)
    assert out.name == "ecg"
    assert out.dtype == df["ecg"].dtype
    pd.testing.assert_index_equal(out.index, df.index)
    assert out.iloc[0] == 1.0

    nan_df = pd.DataFrame({"ecg": [np.nan, 1.0, 2.0, np.nan]})
    pd.testing.assert_series_equal(sanitize_input_series(nan_df, "ecg"), nan_df["ecg"])

    with pytest.raises(ValueError, match="exactly one column"):
        sanitize_input_series(pd.DataFrame({"a": [1.0], "b": [2.0]}), "x")
    with pytest.raises(ValueError, match="exactly one column"):
        sanitize_input_series(pd.DataFrame(index=[0, 1]), "x")


@pytest.mark.parametrize("method", ["neurokit", "biosppy"])
@pytest.mark.parametrize("sampling_rate_hz", [100, 256, 1000])
def test_ecg_minimum_length_boundary(method, sampling_rate_hz):
    """One sample below the minimum raises; exactly the minimum gives finite output with the input index."""
    min_duration_s = EcgPreprocessingNeurokit.MIN_DURATION_S[method]
    min_samples = math.ceil(min_duration_s * sampling_rate_hz)
    algo = EcgPreprocessingNeurokit(method=method)

    too_short = _ecg_frame(np.ones(min_samples - 1))
    with pytest.raises(InsufficientSignalDurationError):
        algo.clean(ecg=too_short, sampling_rate_hz=sampling_rate_hz)
    with pytest.raises(ValueError, match="requires at least"):  # InsufficientSignalDurationError is a ValueError
        algo.clean(ecg=too_short, sampling_rate_hz=sampling_rate_hz)

    t = np.arange(min_samples) / sampling_rate_hz
    at_min = _ecg_frame(np.sin(2 * np.pi * 1.2 * t))
    out = algo.clean(ecg=at_min, sampling_rate_hz=sampling_rate_hz).ecg_clean_
    assert len(out) == min_samples
    pd.testing.assert_index_equal(out.index, at_min.index)
    assert np.isfinite(out["ecg"].to_numpy()).all()


@pytest.mark.parametrize(
    ("method", "rate_below_min"),
    [("neurokit", 40), ("biosppy", 90)],
)
def test_ecg_rate_below_method_minimum_raises(method, rate_below_min):
    """A sampling rate below the method minimum is a configuration error."""
    t = np.arange(1000) / rate_below_min
    ecg = _ecg_frame(np.sin(2 * np.pi * 1.2 * t))
    with pytest.raises(EcgProcessingError):
        EcgPreprocessingNeurokit(method=method).clean(ecg=ecg, sampling_rate_hz=rate_below_min)


@pytest.mark.parametrize("method", ["neurokit", "biosppy"])
@pytest.mark.parametrize("invalid_rate", [0, -1, np.nan])
def test_ecg_invalid_sampling_rate_raises(method, invalid_rate):
    """Invalid sampling rates raise EcgProcessingError, also for empty or one-sample input."""
    algo = EcgPreprocessingNeurokit(method=method)
    with pytest.raises(EcgProcessingError):
        algo.clean(ecg=_ecg_frame(np.ones(1000)), sampling_rate_hz=invalid_rate)
    with pytest.raises(EcgProcessingError):
        algo.clean(ecg=_ecg_frame(np.ones(0)), sampling_rate_hz=invalid_rate)
    with pytest.raises(EcgProcessingError):
        algo.clean(ecg=_ecg_frame(np.ones(1)), sampling_rate_hz=invalid_rate)


@pytest.mark.parametrize("method", ["neurokit", "biosppy"])
@pytest.mark.parametrize("n_samples", [1, 5, 1000])
def test_ecg_all_nan_gives_all_nan(method, n_samples):
    """All-NaN input of any length, also below the minimum duration, gives all-NaN output without calling NeuroKit."""
    ecg = _ecg_frame(np.full(n_samples, np.nan))
    out = EcgPreprocessingNeurokit(method=method).clean(ecg=ecg, sampling_rate_hz=100).ecg_clean_
    assert out["ecg"].isna().all()
    pd.testing.assert_index_equal(out.index, ecg.index)


def test_ecg_empty_input_returns_empty():
    """Empty input with a valid rate returns an empty frame."""
    out = EcgPreprocessingNeurokit().clean(ecg=_ecg_frame(np.ones(0)), sampling_rate_hz=100).ecg_clean_
    assert out.empty
    assert list(out.columns) == ["ecg"]


def test_icg_short_signals_give_nan_and_long_signal_is_filtered():
    """ICG: zero, one, and several short samples give NaN output for all filter methods; long input is filtered."""
    t = np.arange(1000) / 100.0
    for method in ["butterworth", "elliptic", "savgol"]:
        for n in [0, 1, 3]:
            icg_df = pd.DataFrame({"icg_der": np.ones(n)}, index=pd.RangeIndex(n, name="sample"))
            icg_algo = IcgPreprocessingBandpass(method=method).clean(icg=icg_df, sampling_rate_hz=100)
            assert list(icg_algo.icg_clean_.columns) == ["icg_der"]
            pd.testing.assert_index_equal(icg_algo.icg_clean_.index, icg_df.index)
            assert icg_algo.icg_clean_["icg_der"].isna().all()

        icg_long = pd.DataFrame({"icg_der": np.sin(2 * np.pi * 1.0 * t)})
        icg_algo = IcgPreprocessingBandpass(method=method).clean(icg=icg_long, sampling_rate_hz=100)
        pd.testing.assert_index_equal(icg_algo.icg_clean_.index, icg_long.index)
        assert np.isfinite(icg_algo.icg_clean_["icg_der"].to_numpy()).all()
