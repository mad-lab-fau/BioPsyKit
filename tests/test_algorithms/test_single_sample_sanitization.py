"""Single-sample and short Series inputs keep their shape through sanitization and preprocessing."""

import datetime
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import signal

from biopsykit.signals.ecg.preprocessing import EcgPreprocessingNeurokit
from biopsykit.signals.icg.preprocessing import IcgPreprocessingBandpass
from biopsykit.signals.icg.preprocessing._preprocessing import _filter_output_dtype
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


ICG_METHODS = ["butterworth", "elliptic", "savgol"]
ICG_RATES = [100, 250, 1000]


def _icg_frame(values):
    return pd.DataFrame({"icg_der": values}, index=pd.RangeIndex(len(values), name="sample"))


def _reference_filter(method, values, rate=100):
    """Direct SciPy call as in the previous implementation (finite input only)."""
    if method == "savgol":
        return signal.savgol_filter(values, window_length=61, polyorder=3)
    if method == "butterworth":
        sos = signal.butter(N=4, Wn=[0.5, 25], btype="bandpass", output="sos", fs=rate)
    else:
        sos = signal.ellip(N=2, rp=1.0, rs=80.0, Wn=[0.75, 40], btype="bandpass", output="sos", fs=rate, analog=False)
    return signal.sosfiltfilt(sos, values)


def _expected_dtype(method, numpy_dtype):
    """Output dtype of the finite filter path of ``method`` for input of ``numpy_dtype`` (SciPy behaviour)."""
    return _reference_filter(method, np.zeros(128, dtype=numpy_dtype)).dtype


@pytest.mark.parametrize("method", ICG_METHODS)
@pytest.mark.parametrize("rate", ICG_RATES)
def test_icg_one_sample_below_minimum_raises(method, rate):
    """ICG: one sample below ceil(1 s * rate) raises InsufficientSignalDurationError (a ValueError)."""
    n = rate - 1
    with pytest.raises(InsufficientSignalDurationError, match=rf"{n} samples.*{method}.*{rate} samples"):
        IcgPreprocessingBandpass(method=method).clean(icg=_icg_frame(np.ones(n)), sampling_rate_hz=rate)
    with pytest.raises(ValueError, match="requires at least"):
        IcgPreprocessingBandpass(method=method).clean(icg=_icg_frame(np.ones(1)), sampling_rate_hz=rate)


@pytest.mark.parametrize("method", ICG_METHODS)
@pytest.mark.parametrize("rate", ICG_RATES)
def test_icg_exactly_minimum_gives_finite_output(method, rate):
    """ICG: exactly ceil(1 s * rate) samples are filtered."""
    t = np.arange(rate) / rate
    icg_df = _icg_frame(np.sin(2 * np.pi * 1.0 * t))
    out = IcgPreprocessingBandpass(method=method).clean(icg=icg_df, sampling_rate_hz=rate).icg_clean_
    pd.testing.assert_index_equal(out.index, icg_df.index)
    assert list(out.columns) == ["icg_der"]
    assert np.isfinite(out["icg_der"].to_numpy()).all()


@pytest.mark.parametrize("method", ICG_METHODS)
def test_icg_non_integer_rate_uses_ceil(method):
    """ICG: the minimum length is ceil(1 s * rate) for non-integer rates."""
    with pytest.raises(InsufficientSignalDurationError):
        IcgPreprocessingBandpass(method=method).clean(icg=_icg_frame(np.ones(100)), sampling_rate_hz=100.5)
    out = IcgPreprocessingBandpass(method=method).clean(icg=_icg_frame(np.ones(101)), sampling_rate_hz=100.5)
    assert np.isfinite(out.icg_clean_["icg_der"].to_numpy()).all()


@pytest.mark.parametrize("method", ICG_METHODS)
@pytest.mark.parametrize("n", [0, 1, 500])
def test_icg_rate_below_minimum_raises(method, n):
    """ICG: a sampling rate below 100 Hz raises a ValueError naming the method, also for empty/one-sample input."""
    with pytest.raises(ValueError, match=rf"too low.*'{method}'.*minimum is 100 Hz"):
        IcgPreprocessingBandpass(method=method).clean(icg=_icg_frame(np.ones(n)), sampling_rate_hz=99.9)


@pytest.mark.parametrize("method", ICG_METHODS)
@pytest.mark.parametrize(
    "rate",
    [
        0,
        -1,
        np.nan,
        np.inf,
        True,
        np.bool_(True),
        "100",
        None,
        np.timedelta64(100, "ns"),
        np.datetime64("2020-01-01"),
        datetime.timedelta(seconds=100),
        datetime.date(2020, 1, 1),
    ],
)
@pytest.mark.parametrize("n", [0, 1, 500])
def test_icg_invalid_rate_raises(method, rate, n):
    """ICG: invalid sampling rates raise a ValueError, also for empty and one-sample input."""
    with pytest.raises(ValueError, match="Invalid ICG sampling rate"):
        IcgPreprocessingBandpass(method=method).clean(icg=_icg_frame(np.ones(n)), sampling_rate_hz=rate)


@pytest.mark.parametrize("method", ICG_METHODS)
@pytest.mark.parametrize("n", [1, 5, 99, 100, 1000])
def test_icg_all_nan_gives_all_nan(method, n):
    """ICG: entirely NaN input gives all-NaN output with the input index and dtype for any length."""
    for dtype in [np.float64, np.float32]:
        icg_df = _icg_frame(np.full(n, np.nan, dtype=dtype))
        out = IcgPreprocessingBandpass(method=method).clean(icg=icg_df, sampling_rate_hz=100).icg_clean_
        pd.testing.assert_index_equal(out.index, icg_df.index)
        assert list(out.columns) == ["icg_der"]
        assert out["icg_der"].isna().all()
        assert out["icg_der"].dtype == _expected_dtype(method, dtype)  # dtype of the finite filter path
        if n >= 100:
            if method != "savgol":
                # sosfiltfilt is NaN-safe on all supported versions; savgol_filter is not (see clean docstring)
                sos = (
                    signal.butter(N=4, Wn=[0.5, 25], btype="bandpass", output="sos", fs=100)
                    if method == "butterworth"
                    else signal.ellip(N=2, rp=1.0, rs=80.0, Wn=[0.75, 40], btype="bandpass", output="sos", fs=100)
                )
                exp = signal.sosfiltfilt(sos, icg_df["icg_der"])
                assert out["icg_der"].to_numpy().dtype == exp.dtype
                assert out["icg_der"].to_numpy().tobytes() == exp.tobytes()


@pytest.mark.parametrize("method", ICG_METHODS)
def test_icg_empty_input_returns_empty(method):
    """ICG: empty input with a valid rate returns an empty frame (as for ECG)."""
    out = IcgPreprocessingBandpass(method=method).clean(icg=_icg_frame(np.ones(0)), sampling_rate_hz=100).icg_clean_
    assert out.empty
    assert list(out.columns) == ["icg_der"]


def test_icg_invalid_method_raises_before_empty_shortcut():
    """ICG: an invalid method raises for empty, one-sample and long input."""
    for n in [0, 1, 500]:
        with pytest.raises(ValueError, match="Filter type can only be"):
            IcgPreprocessingBandpass(method="invalid").clean(icg=_icg_frame(np.ones(n)), sampling_rate_hz=100)


def test_icg_constants():
    """ICG: the fixed minimums are class-level constants."""
    assert IcgPreprocessingBandpass.MIN_DURATION_S == 1.0
    assert IcgPreprocessingBandpass.MIN_SAMPLING_RATE_HZ == 100.0


@pytest.mark.parametrize("rate", ICG_RATES)
def test_icg_long_signal_equals_direct_scipy_filter(rate):
    """ICG: signals long enough give exactly the SciPy filter output (bit-for-bit as before the minimums)."""
    path = Path(__file__).parent.parent.joinpath("test_data/pep/pep_test_icg.csv")
    icg = pd.read_csv(path, index_col=0)
    ref = icg["icg_der"].to_numpy()
    sos_but = signal.butter(N=4, Wn=[0.5, 25], btype="bandpass", output="sos", fs=rate)
    sos_ell = signal.ellip(N=2, rp=1.0, rs=80.0, Wn=[0.75, 40], btype="bandpass", output="sos", fs=rate, analog=False)
    expected = {
        "butterworth": signal.sosfiltfilt(sos_but, ref),
        "elliptic": signal.sosfiltfilt(sos_ell, ref),
        "savgol": signal.savgol_filter(ref, window_length=61, polyorder=3),
    }
    for method, exp in expected.items():
        out = IcgPreprocessingBandpass(method=method).clean(icg=icg, sampling_rate_hz=rate).icg_clean_
        np.testing.assert_array_equal(out["icg_der"].to_numpy(), exp)


def _savgol_expected_nan_mask(nan_positions, n):
    """NaN mask of savgol (window 61, interp): interior window [i-30, i+30]; edges from the first/last 61 samples."""
    mask = np.zeros(n, dtype=bool)
    for k in nan_positions:
        mask[max(k - 30, 30) : min(k + 30, n - 31) + 1] = True
        if k < 61:
            mask[:30] = True
        if k >= n - 61:
            mask[n - 30 :] = True
    return mask


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "nan_positions",
    [[0], [29], [30], [50], [60], [61], [100], [138], [139], [140], [199], [10, 100, 190], [20, 21, 22, 120, 121]],
)
def test_icg_savgol_partly_nan_local_propagation(nan_positions, dtype):
    """ICG savgol: only outputs that depend on a NaN are NaN; all others equal the filter result on finite data."""
    n = 200
    rng = np.random.default_rng(0)
    finite = rng.normal(size=n).astype(dtype)
    data = finite.copy()
    data[nan_positions] = np.nan
    icg_df = _icg_frame(data)
    out = IcgPreprocessingBandpass(method="savgol").clean(icg=icg_df, sampling_rate_hz=100).icg_clean_
    pd.testing.assert_index_equal(out.index, icg_df.index)
    assert list(out.columns) == ["icg_der"]
    res = out["icg_der"].to_numpy()
    assert res.dtype == dtype
    expected_mask = _savgol_expected_nan_mask(nan_positions, n)
    np.testing.assert_array_equal(np.isnan(res), expected_mask)
    ref = signal.savgol_filter(finite, window_length=61, polyorder=3)
    # outputs whose inputs are all finite: bit-identical to savgol_filter on data without NaN at those inputs
    np.testing.assert_array_equal(res[~expected_mask], ref[~expected_mask])


def test_icg_savgol_single_nan_pins_81_outputs():
    """ICG savgol: a single NaN at sample 50 of 200 gives NaN for outputs 0..80 and finite values elsewhere."""
    data = np.sin(np.arange(200) / 10.0)
    data[50] = np.nan
    out = IcgPreprocessingBandpass(method="savgol").clean(icg=_icg_frame(data), sampling_rate_hz=100).icg_clean_
    res = out["icg_der"].to_numpy()
    assert np.isnan(res).sum() == 81
    assert np.isnan(res[:81]).all()
    assert np.isfinite(res[81:]).all()


@pytest.mark.parametrize("method", ["butterworth", "elliptic"])
def test_icg_sos_methods_spread_nan_to_whole_output(method):
    """ICG butterworth/elliptic: a NaN sample gives NaN for the whole output (unchanged behaviour)."""
    data = np.sin(np.arange(200) / 10.0)
    data[50] = np.nan
    out = IcgPreprocessingBandpass(method=method).clean(icg=_icg_frame(data), sampling_rate_hz=100).icg_clean_
    assert out["icg_der"].isna().all()


@pytest.mark.parametrize("method", ICG_METHODS)
@pytest.mark.parametrize("n", [61, 200])
@pytest.mark.parametrize("nullable, numpy_dtype", [("Float32", np.float32), ("Float64", np.float64)])
def test_icg_nullable_all_na_gives_all_nan(method, n, nullable, numpy_dtype):
    """ICG: all-NA input with nullable Float32/Float64 does not raise and gives all-NaN output."""
    icg_df = pd.DataFrame({"icg_der": pd.Series([pd.NA] * n, dtype=nullable)}, index=pd.RangeIndex(n, name="sample"))
    out = IcgPreprocessingBandpass(method=method).clean(icg=icg_df, sampling_rate_hz=100).icg_clean_
    pd.testing.assert_index_equal(out.index, icg_df.index)
    assert out["icg_der"].isna().all()
    assert out["icg_der"].dtype == _expected_dtype(method, numpy_dtype)  # dtype of the finite filter path


@pytest.mark.parametrize("nullable, numpy_dtype", [("Float32", np.float32), ("Float64", np.float64)])
@pytest.mark.parametrize("method", ICG_METHODS)
def test_icg_nullable_partly_na_and_finite_match_numpy_dtypes(method, nullable, numpy_dtype):
    """ICG: nullable Float32/Float64 give the same results as the corresponding NumPy dtypes (NA = NaN)."""
    rng = np.random.default_rng(3)
    values = rng.normal(size=200).astype(numpy_dtype)
    for na_positions in [[], [5, 100]]:
        np_data = values.copy()
        np_data[na_positions] = np.nan
        nullable_series = pd.Series(np_data, dtype=nullable)
        nullable_series[na_positions] = pd.NA
        out_np = IcgPreprocessingBandpass(method=method).clean(icg=_icg_frame(np_data), sampling_rate_hz=100)
        out_nu = IcgPreprocessingBandpass(method=method).clean(
            icg=pd.DataFrame({"icg_der": nullable_series}), sampling_rate_hz=100
        )
        res_np, res_nu = out_np.icg_clean_["icg_der"], out_nu.icg_clean_["icg_der"]
        assert res_nu.dtype == res_np.dtype
        np.testing.assert_array_equal(res_nu.to_numpy(), res_np.to_numpy())


def _dtype_variants():
    """Input dtypes beyond plain float32/float64: (id, constructor of a Series from a float64 array)."""
    return {
        "float16": lambda v: pd.Series(v.astype(np.float16)),
        ">f4": lambda v: pd.Series(v.astype(">f4")),
        ">f8": lambda v: pd.Series(v.astype(">f8")),
        "Sparse[float32]": lambda v: pd.Series(pd.arrays.SparseArray(v.astype(np.float32))),
        "Sparse[float64]": lambda v: pd.Series(pd.arrays.SparseArray(v.astype(np.float64))),
        "Float32": lambda v: pd.Series(v).astype("Float32"),
        "Float64": lambda v: pd.Series(v).astype("Float64"),
    }


def _numpy_equivalent(name, series):
    """Dense NumPy float array (as the filters see it) for a test series; NA/NaN as NaN."""
    dtype = {"float16": np.float16, ">f4": np.dtype(">f4"), ">f8": np.dtype(">f8")}.get(name)
    if dtype is None:
        dtype = np.float32 if "32" in name else np.float64
    return series.to_numpy(dtype=dtype, na_value=np.nan)


@pytest.mark.parametrize("method", ICG_METHODS)
@pytest.mark.parametrize("name", list(_dtype_variants()))
@pytest.mark.parametrize("kind", ["finite", "partly", "allnan", "allnan_short"])
def test_icg_dtype_variants(method, name, kind):
    """ICG: float16, big-endian, nullable and sparse float input give the finite-path dtype and identical values."""
    rng = np.random.default_rng(5)
    n = 61 if kind == "allnan_short" else 200
    base = rng.normal(size=n)
    if kind in ("partly", "allnan", "allnan_short"):
        base = base.copy()
        base[[5, 100] if kind == "partly" else slice(None)] = np.nan
    series = _dtype_variants()[name](base)
    dense = _numpy_equivalent(name, series)
    out = IcgPreprocessingBandpass(method=method).clean(icg=pd.DataFrame({"icg_der": series}), sampling_rate_hz=100)
    res = out.icg_clean_["icg_der"]
    pd.testing.assert_index_equal(res.index, series.index)
    assert res.dtype == _expected_dtype(method, dense.dtype)
    res = res.to_numpy()
    if kind == "finite":
        np.testing.assert_array_equal(res, _reference_filter(method, dense))
    elif kind.startswith("allnan"):
        assert np.isnan(res).all()
    elif method == "savgol":
        # partly NaN: finite outputs equal the filter on the NaN-free values (first-in-order reference positions)
        mask = _savgol_expected_nan_mask([5, 100], n)
        np.testing.assert_array_equal(np.isnan(res), mask)
        filled = dense.copy()
        filled[np.isnan(filled)] = 0
        ref = _reference_filter("savgol", filled)
        np.testing.assert_array_equal(res[~mask], ref[~mask])
    else:
        assert np.isnan(res).all()


@pytest.mark.parametrize("method", ICG_METHODS)
@pytest.mark.parametrize(
    "dtype",
    [np.float16, np.float32, np.float64, np.dtype(">f4"), np.dtype(">f8"), np.longdouble, np.int8, np.uint16, np.int64],
)
def test_icg_output_dtype_rule_matches_scipy_finite_path(method, dtype):
    """ICG: the fixed output dtype rule equals the dtype of the actual SciPy finite path (on the dense float array)."""
    dtype = np.dtype(dtype)
    dense_dtype = dtype if dtype.kind == "f" else np.dtype(np.float64)  # integers are converted to float64
    try:
        actual = _reference_filter(method, np.zeros(128, dtype=dense_dtype)).dtype
    except RuntimeError:
        pytest.skip(f"SciPy cannot filter {dtype} with {method} on this platform")
    assert _filter_output_dtype(method, dense_dtype) == actual


def test_icg_output_dtype_rule_values():
    """ICG: savgol gives float32 only for native float32, everything else float64; sos methods always float64."""
    assert _filter_output_dtype("savgol", np.dtype(np.float32)) == np.float32
    for dtype in [np.float16, np.dtype(">f4"), np.float64, np.longdouble]:
        assert _filter_output_dtype("savgol", np.dtype(dtype)) == np.float64
    for method in ["butterworth", "elliptic"]:
        for dtype in [np.float32, np.float64, np.float16]:
            assert _filter_output_dtype(method, np.dtype(dtype)) == np.float64


@pytest.mark.parametrize(
    "method, dtype, rate",
    [
        ("savgol", np.longdouble, 100),
        ("butterworth", np.float64, 1e9),
        ("elliptic", np.float64, 1e9),
        ("savgol", np.float32, 100),
    ],
)
def test_icg_all_nan_one_sample_returns_nan(method, dtype, rate):
    """ICG: one all-NaN sample returns NaN without designing or probing a filter (also extreme dtypes and rates)."""
    icg_df = _icg_frame(np.full(1, np.nan, dtype=dtype))
    out = IcgPreprocessingBandpass(method=method).clean(icg=icg_df, sampling_rate_hz=rate).icg_clean_
    assert len(out) == 1
    assert out["icg_der"].isna().all()


INT_SERIES = {
    "uint16": lambda: pd.Series(np.arange(200, dtype=np.uint16)),
    "int16": lambda: pd.Series((np.arange(200) * 300 - 30000).astype(np.int16)),
    "Int16": lambda: pd.Series((np.arange(200) * 300 - 30000).astype(np.int16)).astype("Int16"),
}


@pytest.mark.parametrize("method", ICG_METHODS)
@pytest.mark.parametrize("name", list(INT_SERIES))
def test_icg_integer_input_is_filtered_as_float64(name, method):
    """ICG: integer input equals filtering the same values as float64 (no overflow in the edge padding)."""
    series = INT_SERIES[name]()
    out = IcgPreprocessingBandpass(method=method).clean(icg=pd.DataFrame({"icg_der": series}), sampling_rate_hz=100)
    res = out.icg_clean_["icg_der"].to_numpy()
    expected = _reference_filter(method, series.to_numpy(dtype=np.float64))
    assert res.dtype == np.float64
    np.testing.assert_array_equal(res, expected)
    assert np.isfinite(res).all()
    assert np.abs(res).max() <= 2 * np.abs(series.to_numpy(dtype=np.float64)).max()  # no overflow artefacts


def test_icg_integer_overflow_regression_values():
    """ICG: pin the first outputs of np.arange(200, dtype=uint16) at 100 Hz (main gave -15928.208 / -23508.343)."""
    df = pd.DataFrame({"icg_der": INT_SERIES["uint16"]()})
    but = IcgPreprocessingBandpass(method="butterworth").clean(icg=df, sampling_rate_hz=100).icg_clean_
    ell = IcgPreprocessingBandpass(method="elliptic").clean(icg=df, sampling_rate_hz=100).icg_clean_
    np.testing.assert_allclose(but["icg_der"].iloc[0], -0.467, atol=1e-3)
    np.testing.assert_allclose(ell["icg_der"].iloc[0], -2.998, atol=1e-3)


@pytest.mark.parametrize("method", ICG_METHODS)
@pytest.mark.parametrize("int_dtype", [np.int16, np.int64])
def test_icg_small_signed_integers_equal_direct_scipy_on_integers(method, int_dtype):
    """ICG: small signed integers (no overflow) give the same result as SciPy on the integer array (as before)."""
    values = np.random.default_rng(0).integers(-50, 50, 200).astype(int_dtype)
    out = IcgPreprocessingBandpass(method=method).clean(icg=_icg_frame(values), sampling_rate_hz=100).icg_clean_
    np.testing.assert_array_equal(out["icg_der"].to_numpy(), _reference_filter(method, values))
