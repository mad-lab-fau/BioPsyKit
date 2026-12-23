"""Single-sample and short Series inputs keep their shape through sanitization and preprocessing."""

import numpy as np
import pandas as pd
import pytest

from biopsykit.signals.ecg.preprocessing import EcgPreprocessingNeurokit
from biopsykit.signals.icg.preprocessing import IcgPreprocessingBandpass
from biopsykit.utils.array_handling import sanitize_input_series


def test_single_sample_series_sanitization_and_preprocessing():
    """Keep one-row frames as Series and define short-signal behavior for the ECG and ICG preprocessing boundaries."""
    # Sanitization keeps index, name, and dtype for one row
    df = pd.DataFrame({"ecg": [1.0]}, index=pd.Index([5], name="sample"))
    out = sanitize_input_series(df, "ecg")
    assert isinstance(out, pd.Series)
    assert out.name == "ecg"
    assert out.dtype == df["ecg"].dtype
    pd.testing.assert_index_equal(out.index, df.index)
    assert out.iloc[0] == 1.0

    # Leading and trailing NaN are kept (not dropped)
    nan_df = pd.DataFrame({"ecg": [np.nan, 1.0, 2.0, np.nan]})
    pd.testing.assert_series_equal(sanitize_input_series(nan_df, "ecg"), nan_df["ecg"])

    # Invalid column counts are rejected
    with pytest.raises(ValueError):
        sanitize_input_series(pd.DataFrame({"a": [1.0], "b": [2.0]}), "x")
    with pytest.raises(ValueError):
        sanitize_input_series(pd.DataFrame(index=[0, 1]), "x")

    # ECG: zero and one sample give NaN output with the input index
    for n in [0, 1]:
        ecg_df = pd.DataFrame({"ecg": np.ones(n)}, index=pd.RangeIndex(n, name="sample"))
        ecg_algo = EcgPreprocessingNeurokit().clean(ecg=ecg_df, sampling_rate_hz=100)
        assert list(ecg_algo.ecg_clean_.columns) == ["ecg"]
        pd.testing.assert_index_equal(ecg_algo.ecg_clean_.index, ecg_df.index)
        assert ecg_algo.ecg_clean_["ecg"].isna().all()

    # ECG: a long signal is filtered and keeps the input index
    t = np.arange(1000) / 100.0
    ecg_long = pd.DataFrame({"ecg": np.sin(2 * np.pi * 1.2 * t)})
    ecg_algo = EcgPreprocessingNeurokit().clean(ecg=ecg_long, sampling_rate_hz=100)
    assert len(ecg_algo.ecg_clean_) == len(ecg_long)
    pd.testing.assert_index_equal(ecg_algo.ecg_clean_.index, ecg_long.index)
    assert np.isfinite(ecg_algo.ecg_clean_["ecg"].to_numpy()).all()

    # ICG: zero, one, and several short samples give NaN output for all filter methods
    for method in ["butterworth", "elliptic", "savgol"]:
        for n in [0, 1, 3]:
            icg_df = pd.DataFrame({"icg_der": np.ones(n)}, index=pd.RangeIndex(n, name="sample"))
            icg_algo = IcgPreprocessingBandpass(method=method).clean(icg=icg_df, sampling_rate_hz=100)
            assert list(icg_algo.icg_clean_.columns) == ["icg_der"]
            pd.testing.assert_index_equal(icg_algo.icg_clean_.index, icg_df.index)
            assert icg_algo.icg_clean_["icg_der"].isna().all()

        # ICG: a long signal is filtered and keeps the input index
        icg_long = pd.DataFrame({"icg_der": np.sin(2 * np.pi * 1.0 * t)})
        icg_algo = IcgPreprocessingBandpass(method=method).clean(icg=icg_long, sampling_rate_hz=100)
        pd.testing.assert_index_equal(icg_algo.icg_clean_.index, icg_long.index)
        assert np.isfinite(icg_algo.icg_clean_["icg_der"].to_numpy()).all()
