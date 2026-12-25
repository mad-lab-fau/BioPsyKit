import sys
import warnings

import numpy as np
import pandas as pd
import pytest
from tpcp import clone

pytest.importorskip("mne")

from biopsykit.example_data import _get_data  # noqa: E402
from biopsykit.signals.eeg import DEFAULT_FREQ_BANDS, EegBandPower, EegProcessor  # noqa: E402
from biopsykit.utils.exceptions import InsufficientSignalDurationError  # noqa: E402

FS = 250.0
BANDS = list(DEFAULT_FREQ_BANDS)


def _make_data(freq_hz=10.0, duration_s=10.0, tz="America/New_York", n_channels=2, start="2024-06-01 12:00:00"):
    n = int(duration_s * FS)
    t = np.arange(n) / FS
    index = pd.date_range(start, periods=n, freq="4ms", tz=tz)
    sig = np.sin(2 * np.pi * freq_hz * t)
    return pd.DataFrame({f"ch{i}": sig * (i + 1) for i in range(n_channels)}, index=index)


def _legacy(data, **kwargs):
    proc = EegProcessor(data, sampling_rate=FS)
    proc.relative_band_energy(**kwargs)
    return proc.eeg_result["Data"]


class TestWindowCoordinates:
    def test_windows_follow_welch_settings(self):
        # n_fft=256, n_overlap=int(0.9*250)=225 -> step 31 samples = 0.124 s
        data = _make_data()
        algo = EegBandPower().extract(data, sampling_rate_hz=FS)
        w = algo.windows_
        assert len(w) == 73  # 1 + (2500 - 256) // 31
        assert w["start_sample"].iloc[:3].tolist() == [0, 31, 62]
        assert (w["end_sample"] - w["start_sample"] == 256).all()
        assert w["end_sample"].iloc[-1] <= len(data)
        t0 = data.index[0]
        assert w["start"].iloc[0] == t0
        assert w["start"].iloc[1] - w["start"].iloc[0] == pd.Timedelta(seconds=31 / FS)
        assert w["end"].iloc[0] == t0 + pd.Timedelta(seconds=255 / FS)
        assert w["center"].iloc[0] == t0 + pd.Timedelta(seconds=127.5 / FS)
        assert w["start"].iloc[-1] == t0 + pd.Timedelta(seconds=72 * 31 / FS)
        # the last window ends before the last sample: samples after the last full window are not analyzed
        assert w["end"].iloc[-1] == t0 + pd.Timedelta(seconds=(72 * 31 + 255) / FS)
        assert w["end"].iloc[-1] < data.index[-1]

    def test_legacy_timestamps_differ(self):
        data = _make_data()
        new = EegBandPower().extract(data, sampling_rate_hz=FS).band_power_
        old = _legacy(data)
        assert len(new) == len(old)
        assert old.index[0] == data.index[0]  # legacy: first window "at" the first sample
        assert new.index[0] > old.index[0]
        assert old.index[-1] == data.index[-1]  # legacy: last window "at" the last sample
        assert new.index[-1] < old.index[-1]

    @pytest.mark.parametrize("tz", ["America/New_York", "UTC", "Europe/Berlin", "Asia/Kolkata", None])
    def test_timezone_preserved(self, tz):
        data = _make_data(tz=tz)
        algo = EegBandPower().extract(data, sampling_rate_hz=FS)
        assert algo.band_power_.index.tz == data.index.tz
        for col in ("start", "center", "end"):
            assert algo.windows_[col].dt.tz == data.index.tz
        assert algo.band_power_.index.equals(pd.DatetimeIndex(algo.windows_["center"]))
        assert algo.band_power_.index.name == "time"
        assert algo.windows_.index.name == "window"

    def test_legacy_timezone_is_always_berlin(self):
        assert str(_legacy(_make_data(tz="America/New_York")).index.tz) == "Europe/Berlin"

    def test_timestamps_across_dst_change(self):
        # 2024-03-31 01:59:50 +01:00 -> clock jumps at 02:00 CET -> 03:00 CEST; samples are 4 ms apart in absolute time
        data = _make_data(tz="UTC", duration_s=10, start="2024-03-31 00:59:55")
        data.index = data.index.tz_convert("Europe/Berlin")
        algo = EegBandPower().extract(data, sampling_rate_hz=FS)
        assert algo.windows_["start"].iloc[0] == data.index[0]
        assert algo.windows_["center"].iloc[-1].utcoffset() == pd.Timedelta(hours=2)
        diffs = algo.windows_["start"].diff().dropna().unique()
        assert list(diffs) == [pd.Timedelta(seconds=31 / FS)]

    def test_coordinates_use_actual_timestamps(self):
        # a shifted start (with microseconds) is reflected exactly
        data = _make_data(start="2024-06-01 12:00:00.123456")
        algo = EegBandPower().extract(data, sampling_rate_hz=FS)
        assert algo.windows_["start"].iloc[0] == pd.Timestamp("2024-06-01 12:00:00.123456", tz="America/New_York")

    def test_index_rate_differs_from_declared_rate(self):
        # Samples 1/256 s apart (like eeg_muse_example.csv), but declared as 250 Hz. The sampling rate is the
        # responsibility of the caller and is not compared with the index: the windows are 256 samples = 1.0 s long
        # and 31 samples = 0.121094 s apart in the index, no error and no warning.
        n = 2560
        index = pd.DatetimeIndex(
            pd.Timestamp("2024-06-01 12:00:00", tz="Europe/Berlin") + pd.to_timedelta(np.arange(n) / 256, unit="s")
        )
        data = pd.DataFrame({"a": np.sin(2 * np.pi * 10 * np.arange(n) / 256)}, index=index)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            algo = EegBandPower().extract(data, sampling_rate_hz=FS)
        w = algo.windows_
        np.testing.assert_array_equal(w["start"].to_numpy(), index[w["start_sample"]].to_numpy())
        np.testing.assert_array_equal(w["end"].to_numpy(), index[w["end_sample"] - 1].to_numpy())
        assert (w["end"] - w["start"] == pd.Timedelta(seconds=255 / 256)).all()
        assert w["start"].diff().dropna().eq(pd.Timedelta(seconds=31 / 256)).all()
        # frequencies are scaled by 250/256: the 10 Hz sine is analyzed as 9.77 Hz (still alpha)
        assert (algo.band_power_.idxmax(axis=1) == "alpha").all()

    def test_millisecond_rounded_timestamps(self):
        # 256 Hz timestamps rounded to the millisecond: steps of 3 or 4 ms (as in eeg_muse_example.csv)
        n = 1024
        index = (
            pd.Timestamp("2024-06-01 12:00:00", tz="UTC")
            + pd.to_timedelta(np.round(np.arange(n) / 256 * 1000), unit="ms")
        ).as_unit("ms")
        assert set(np.diff(index.asi8)) == {3, 4}
        data = pd.DataFrame({"a": np.random.default_rng(1).normal(size=n)}, index=index)
        w = EegBandPower().extract(data, sampling_rate_hz=256.0).windows_
        np.testing.assert_array_equal(w["start"].to_numpy(), index[w["start_sample"]].to_numpy())
        np.testing.assert_array_equal(w["end"].to_numpy(), index[w["end_sample"] - 1].to_numpy())
        expected_center = w["start"] + (w["end"] - w["start"]) / 2
        pd.testing.assert_series_equal(w["center"], expected_center, check_names=False)

    @pytest.mark.parametrize("unit", ["ns", "us", "ms"])
    @pytest.mark.parametrize("tz", [None, "Europe/Berlin"])
    def test_center_is_exact_midpoint_for_all_resolutions(self, unit, tz):
        # 4 samples at 1 kHz span 3 ms (0..3 ms): the exact center is 1.5 ms, not 1 ms
        index = pd.date_range("2024-01-01", periods=16, freq="1ms", tz=tz).as_unit(unit)
        data = pd.DataFrame({"a": np.random.default_rng(0).normal(size=16)}, index=index)
        algo = EegBandPower(n_fft=4, n_per_seg=4, n_overlap=2, fmin=0).extract(data, sampling_rate_hz=1000.0)
        w = algo.windows_
        t0 = index[0]
        assert (w["end"] - w["start"] == pd.Timedelta(milliseconds=3)).all()
        assert w["center"].iloc[0] == t0 + pd.Timedelta(microseconds=1500)
        assert w["center"].iloc[1] == t0 + pd.Timedelta(microseconds=3500)
        assert algo.band_power_.index.equals(pd.DatetimeIndex(w["center"]))

    def test_gap_is_not_flagged(self):
        # documented behavior: 1 s removed from the middle; windows spanning the gap are computed from the
        # consecutive samples and their coordinates show the longer time span
        data = _make_data()
        gap = data.drop(data.index[1000:1250])
        algo = EegBandPower().extract(gap, sampling_rate_hz=FS)
        span = algo.windows_["end"] - algo.windows_["start"]
        assert (span > pd.Timedelta(seconds=255 / FS)).sum() == 8
        assert span.max() == pd.Timedelta(seconds=255 / FS + 1.0)
        assert algo.band_power_.notna().all(axis=None)

    def test_custom_window_settings(self):
        data = _make_data()
        algo = EegBandPower(n_fft=512, n_per_seg=500, n_overlap=250).extract(data, sampling_rate_hz=FS)
        w = algo.windows_
        assert len(w) == 1 + (2500 - 500) // 250
        assert w["start_sample"].tolist() == [0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000]
        assert (w["end_sample"] - w["start_sample"] == 500).all()
        assert algo.freqs_[1] - algo.freqs_[0] == pytest.approx(FS / 512)


class TestPower:
    @pytest.mark.parametrize(("freq", "band"), [(6.0, "theta"), (10.0, "alpha"), (20.0, "beta"), (35.0, "gamma")])
    def test_dominant_band(self, freq, band):
        res = EegBandPower().extract(_make_data(freq_hz=freq), sampling_rate_hz=FS).band_power_
        assert list(res.columns) == BANDS
        assert (res.idxmax(axis=1) == band).all()
        assert res[band].min() > 0.95
        np.testing.assert_allclose(res.sum(axis=1), 1.0)

    def test_absolute_power(self):
        data = _make_data(freq_hz=10)
        rel = EegBandPower().extract(data, sampling_rate_hz=FS).band_power_
        ab = EegBandPower(relative=False).extract(data, sampling_rate_hz=FS).band_power_
        assert (ab.sum(axis=1) > 0).all()
        pd.testing.assert_frame_equal(ab.div(ab.sum(axis=1), axis=0), rel)

    @pytest.mark.parametrize("freq_bands", [None, {"low": [1, 4], "high": (4, 20)}])
    def test_parity_with_legacy_synthetic(self, freq_bands):
        data = _make_data(freq_hz=9.3, n_channels=3)
        data = data + np.random.default_rng(0).normal(size=data.shape)
        old = _legacy(data, freq_bands=freq_bands)
        new = EegBandPower(freq_bands=freq_bands).extract(data, sampling_rate_hz=FS).band_power_
        assert list(new.columns) == list(old.columns)
        np.testing.assert_array_equal(new.to_numpy(), old.to_numpy())

    def test_parity_with_legacy_example_data(self):
        from biopsykit.io.eeg import load_eeg_raw_muse

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data, fs = load_eeg_raw_muse(_get_data("eeg_muse_example.csv"))
        old = EegProcessor(data, sampling_rate=fs)
        old.relative_band_energy()
        old = old.eeg_result["Data"]
        algo = EegBandPower().extract(data, sampling_rate_hz=fs)
        np.testing.assert_array_equal(algo.band_power_.to_numpy(), old.to_numpy())
        assert algo.band_power_.index.tz == data.index.tz
        assert algo.windows_["end"].iloc[-1] <= data.index[-1]

    def test_band_edges_are_half_open(self):
        # 8 Hz is the 8.0 Hz bin (n_fft=250 at 250 Hz -> 1 Hz resolution): belongs to alpha [8, 13), not theta [4, 8)
        data = _make_data(freq_hz=8.0, duration_s=6)
        algo = EegBandPower(n_fft=250).extract(data, sampling_rate_hz=FS)
        assert 8.0 in algo.freqs_ and 7.0 in algo.freqs_
        assert (algo.band_power_["alpha"] > algo.band_power_["theta"]).all()


class TestMissingAndInvalid:
    def test_nan_only_affects_overlapping_windows(self):
        data = _make_data(n_channels=2)
        ref = EegBandPower().extract(data, sampling_rate_hz=FS)
        bad = data.copy()
        bad.iloc[1000, 1] = np.nan
        res = EegBandPower().extract(bad, sampling_rate_hz=FS)
        w = ref.windows_
        hit = (w["start_sample"] <= 1000) & (1000 < w["end_sample"])
        assert hit.sum() > 0
        assert res.band_power_[hit.to_numpy()].isna().all(axis=None)
        np.testing.assert_array_equal(
            res.band_power_[~hit.to_numpy()].to_numpy(), ref.band_power_[~hit.to_numpy()].to_numpy()
        )
        pd.testing.assert_frame_equal(res.windows_, ref.windows_)

    @pytest.mark.parametrize("tz", [None, "America/New_York"])
    def test_nat_only_affects_overlapping_windows(self, tz):
        data = _make_data(tz=tz)
        ref = EegBandPower().extract(data, sampling_rate_hz=FS)
        bad = data.copy()
        index = bad.index.to_series().reset_index(drop=True)
        index.iloc[1000] = pd.NaT
        bad.index = pd.DatetimeIndex(index)
        res = EegBandPower().extract(bad, sampling_rate_hz=FS)
        w = ref.windows_
        hit = ((w["start_sample"] <= 1000) & (1000 < w["end_sample"])).to_numpy()
        assert hit.sum() == 8
        assert res.band_power_[hit].isna().all(axis=None)
        for col in ("start", "center", "end"):
            assert res.windows_[col][hit].isna().all()
            assert res.windows_[col].dt.tz == data.index.tz
            pd.testing.assert_series_equal(res.windows_[col][~hit], w[col][~hit])
        assert res.band_power_.index.isna().sum() == 8
        np.testing.assert_array_equal(res.band_power_[~hit].to_numpy(), ref.band_power_[~hit].to_numpy())
        pd.testing.assert_frame_equal(res.windows_[["start_sample", "end_sample"]], w[["start_sample", "end_sample"]])

    def test_nat_ignored_for_ordering_but_unordered_raises(self):
        data = _make_data()
        index = data.index.to_series().reset_index(drop=True)
        index.iloc[10] = pd.NaT
        index.iloc[500], index.iloc[501] = index.iloc[501], index.iloc[500]
        data.index = pd.DatetimeIndex(index)
        with pytest.raises(ValueError, match="strictly increasing"):
            EegBandPower().extract(data, sampling_rate_hz=FS)

    def test_nullable_dtype(self):
        data = _make_data()
        ref = EegBandPower().extract(data, sampling_rate_hz=FS)
        nullable = data.astype("Float64")
        pd.testing.assert_frame_equal(
            EegBandPower().extract(nullable, sampling_rate_hz=FS).band_power_, ref.band_power_
        )
        nullable.iloc[1000, 0] = pd.NA
        ref_nan = data.copy()
        ref_nan.iloc[1000, 0] = np.nan
        res = EegBandPower().extract(nullable, sampling_rate_hz=FS).band_power_
        pd.testing.assert_frame_equal(res, EegBandPower().extract(ref_nan, sampling_rate_hz=FS).band_power_)
        assert res.isna().all(axis=1).sum() == 8

    def test_missing_mne_backend(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "mne", None)
        monkeypatch.setitem(sys.modules, "mne.time_frequency", None)
        with pytest.raises(ImportError, match=r"biopsykit\[mne\]"):
            EegBandPower().extract(_make_data(), sampling_rate_hz=FS)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"relative": "no"}, "relative"),
            ({"relative": 1}, "relative"),
            ({"n_overlap": 225.7}, "n_overlap"),
            ({"n_per_seg": True}, "n_per_seg"),
            ({"n_per_seg": 128.0, "n_overlap": 10}, "n_per_seg"),
            ({"n_fft": 256.0}, "n_fft"),
            ({"n_fft": None}, "n_fft"),
        ],
    )
    def test_parameter_types(self, kwargs, match):
        with pytest.raises(TypeError, match=match):
            EegBandPower(**kwargs).extract(_make_data(), sampling_rate_hz=FS)

    def test_numpy_integer_and_bool_parameters(self):
        algo = EegBandPower(relative=np.bool_(False), n_fft=np.int64(256), n_overlap=np.int64(225))
        assert len(algo.extract(_make_data(), sampling_rate_hz=FS).band_power_) == 73

    def test_all_nan_channel_gives_nan(self):
        data = _make_data()
        data["ch0"] = np.nan
        res = EegBandPower().extract(data, sampling_rate_hz=FS).band_power_
        assert res.isna().all(axis=None)
        assert len(res) == 73

    def test_inf_raises(self):
        data = _make_data()
        data.iloc[10, 0] = np.inf
        with pytest.raises(ValueError, match="infinite"):
            EegBandPower().extract(data, sampling_rate_hz=FS)

    def test_too_short_raises(self):
        with pytest.raises(InsufficientSignalDurationError, match="255 samples.*256"):
            EegBandPower().extract(_make_data().iloc[:255], sampling_rate_hz=FS)

    def test_exactly_one_window(self):
        res = EegBandPower().extract(_make_data().iloc[:256], sampling_rate_hz=FS)
        assert len(res.windows_) == 1

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"freq_bands": {}}, "at least one band"),
            ({"freq_bands": {"a": (8, 4)}}, "fmin < fmax"),
            ({"freq_bands": {"a": (1, 2, 3)}}, "fmin, fmax"),
            ({"n_overlap": 256}, "n_overlap"),
            ({"n_per_seg": 300}, "n_per_seg"),
        ],
    )
    def test_invalid_parameters(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            EegBandPower(**kwargs).extract(_make_data(), sampling_rate_hz=FS)

    @pytest.mark.parametrize("fs", [0, -1, np.nan, None])
    def test_invalid_sampling_rate(self, fs):
        with pytest.raises(ValueError, match="sampling_rate_hz"):
            EegBandPower().extract(_make_data(), sampling_rate_hz=fs)

    def test_invalid_index(self):
        data = _make_data()
        with pytest.raises(ValueError, match="DatetimeIndex"):
            EegBandPower().extract(data.reset_index(drop=True), sampling_rate_hz=FS)
        with pytest.raises(ValueError, match="strictly increasing"):
            EegBandPower().extract(data.iloc[::-1], sampling_rate_hz=FS)

    def test_no_channels(self):
        with pytest.raises(ValueError, match="channel"):
            EegBandPower().extract(_make_data().iloc[:, :0], sampling_rate_hz=FS)


class TestAlgorithmContract:
    def test_returns_self_and_does_not_modify_parameters(self):
        bands = {"alpha": [8, 13]}
        algo = EegBandPower(freq_bands=bands)
        data = _make_data()
        data_copy = data.copy()
        assert algo.extract(data, sampling_rate_hz=FS) is algo
        assert algo.freq_bands == {"alpha": [8, 13]}
        assert algo.n_overlap is None
        assert algo.fmax is None
        pd.testing.assert_frame_equal(data, data_copy)

    def test_clone_and_repeatable(self):
        algo = EegBandPower(freq_bands={"alpha": (8, 13)}, relative=False, n_per_seg=128, n_overlap=100)
        cloned = clone(algo)
        assert cloned.get_params() == algo.get_params()
        data = _make_data()
        pd.testing.assert_frame_equal(
            algo.extract(data, sampling_rate_hz=FS).band_power_, cloned.extract(data, sampling_rate_hz=FS).band_power_
        )

    def test_legacy_processor_output_unchanged(self):
        # pins the legacy (compatibility) behavior of EegProcessor.relative_band_energy
        data = _make_data()
        old = _legacy(data)
        assert len(old) == 73
        assert old.index[0] == data.index[0].tz_convert("Europe/Berlin")
        assert old.index[-1] == data.index[-1].tz_convert("Europe/Berlin")
        assert str(old.index.tz) == "Europe/Berlin"
        assert list(old.columns) == BANDS
