"""Tests for B-point stationarization and MAD-based outlier detection shared by the ICG correction algorithms."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import median_abs_deviation

from biopsykit.signals.icg.outlier_correction import (
    BaseBPointOutlierCorrection,
    OutlierCorrectionForouzanfar2018,
    OutlierCorrectionLinearInterpolation,
)


def _detect(values, index=None) -> list:
    data = pd.DataFrame({"statio_data": values}, index=index)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        outliers = BaseBPointOutlierCorrection.detect_b_point_outlier(data)
    assert list(outliers.columns) == ["outliers"]
    assert outliers["outliers"].all()
    return outliers.index.tolist()


class TestDetectBPointOutlier:
    def test_negative_and_positive_extremes(self):
        assert _detect([-100.0, -1.0, 0.0, 1.0, 100.0]) == [0, 4]

    def test_only_negative_extreme(self):
        assert _detect([-100.0, -1.0, 0.0, 1.0, 0.5]) == [0]

    def test_isolated_nan_does_not_disable_detection(self):
        # the missing value is returned (to be imputed) and the finite extremes are still detected
        assert _detect([-100.0, -1.0, 0.0, 1.0, 100.0, np.nan]) == [0, 4, 5]

    def test_isolated_nan_without_extremes(self):
        assert _detect([-1.0, np.nan, 0.0, 1.0, 0.5]) == [1]

    def test_all_nan(self):
        assert _detect([np.nan, np.nan, np.nan]) == [0, 1, 2]

    def test_empty(self):
        assert _detect(np.array([], dtype=float)) == []

    def test_threshold_uses_scaled_mad(self):
        # median 0, MAD 1 => scaled MAD 1.4826 and threshold 3 * 1.4826 = 4.4478 (Forouzanfar et al., 2018);
        # deviations of 3.5 would be outliers with the unscaled MAD
        assert _detect([0.0, 0.0, 1.0, -1.0, 3.5, -3.5, 0.0]) == []
        assert _detect([0.0, 0.0, 1.0, -1.0, 4.4, -4.4, 0.0]) == []
        assert _detect([0.0, 0.0, 1.0, -1.0, 4.5, -4.5, 0.0]) == [4, 5]

    def test_threshold_is_strict(self):
        values = np.array([-2.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 2.0])
        threshold = 3 * median_abs_deviation(values, scale="normal")
        # a deviation of exactly the threshold (that does not change median and MAD) is no outlier
        values_at_threshold = np.append(values, [threshold, -threshold])
        assert median_abs_deviation(values_at_threshold, scale="normal") == median_abs_deviation(values, scale="normal")
        assert _detect(values_at_threshold) == []
        assert _detect(np.append(values, [np.nextafter(threshold, np.inf), -threshold])) == [9]

    def test_zero_mad(self):
        # at least half of the values equal the median => every deviating value is an outlier
        assert _detect([1.0, 1.0, 1.0, 2.0, 0.0]) == [3, 4]

    def test_constant(self):
        assert _detect([1.0, 1.0, 1.0]) == []

    @pytest.mark.parametrize("inf_value", [np.inf, -np.inf])
    def test_infinite_values_raise(self, inf_value):
        with pytest.raises(ValueError, match=r"infinite values for heartbeat\(s\) \[30\]"):
            _detect([0.0, 1.0, inf_value, -1.0], index=[10, 20, 30, 40])

    def test_index_labels_are_kept(self):
        assert _detect([-100.0, -1.0, np.nan, 1.0, 0.0], index=[10, 20, 30, 40, 50]) == [10, 30]

    def test_nullable_float_dtype(self):
        values = pd.array([-100.0, -1.0, 0.0, None, 1.0, 100.0], dtype="Float64")
        assert _detect(values) == [0, 3, 5]


# Synthetic B-point/C-point series: regular C-points every 800 samples (fs = 1000 Hz) and B-points 100 samples before
# the C-points with a small deterministic jitter of at most 3 samples.
N_BEATS = 40
SAMPLING_RATE_HZ = 1000
C_POINTS = 300 + 800 * np.arange(N_BEATS)
B_POINTS_CLEAN = C_POINTS - 100 + np.round(3 * np.sin(1.3 * np.arange(N_BEATS))).astype(int)
B_POINTS_CLEAN.setflags(write=False)


def test_stationarization_in_seconds_filters_by_beat_at_variable_heart_rate():
    # PEPbench v0.2.0 uses the beat-based filter from BioPsyKit v0.13.1 (issue #96).
    # Modulate the B-to-C interval at 0.1 Hz for three minutes at 60 bpm, then three minutes at 120 bpm.
    time_s = np.concatenate((np.arange(180), np.arange(180, 360, 0.5)))
    sinusoid = np.sin(2 * np.pi * 0.1 * time_s)
    interval_samples = np.rint((0.1 + 0.02 * sinusoid) * SAMPLING_RATE_HZ).astype(int)
    c_samples = ((time_s + 1) * SAMPLING_RATE_HZ).astype(int)
    index = pd.Index(10 + 2 * np.arange(len(time_s)), name="heartbeat_id")
    b_points = pd.DataFrame({"b_point_sample": c_samples - interval_samples}, index=index)
    c_points = pd.DataFrame({"c_point_sample": c_samples}, index=index)

    result = BaseBPointOutlierCorrection.stationarize_b_points(b_points, c_points, SAMPLING_RATE_HZ)

    pd.testing.assert_index_equal(result.index, index)
    interval_s = interval_samples / SAMPLING_RATE_HZ
    np.testing.assert_allclose(result["baseline"] + result["statio_data"], interval_s)
    # The forward-backward Butterworth gain is 1 / (1 + (tan(pi*f) / tan(pi*0.1))**8) at f cycles per beat.
    # Project onto the 0.1 Hz sinusoid over the middle minute of each stage to exclude edge and transition effects.
    for start_s, expected_gain in [(60, 0.5), (240, 0.9968223244)]:  # 0.1 and 0.05 cycles per beat
        middle = (time_s >= start_s) & (time_s < start_s + 60)
        weights = sinusoid[middle]
        gain = np.dot(weights, result.loc[middle, "baseline"]) / np.dot(weights, interval_s[middle])
        assert gain == pytest.approx(expected_gain, abs=1e-6)


def _synthetic_points(shift: dict[int, int], missing: tuple[int, ...] = ()):
    b_points = pd.Series(B_POINTS_CLEAN.copy(), dtype="Int64")
    for beat, delta in shift.items():
        b_points[beat] += delta
    for beat in missing:
        b_points[beat] = pd.NA
    index = pd.Index(np.arange(N_BEATS), name="heartbeat_id")
    nan_reason = pd.Series([pd.NA] * N_BEATS, dtype="object", index=index)
    b_points = pd.DataFrame({"b_point_sample": b_points.array, "nan_reason": nan_reason}, index=index)
    c_points = pd.DataFrame(
        {"c_point_sample": pd.array(C_POINTS, dtype="Int64"), "nan_reason": nan_reason.copy()}, index=index
    )
    return b_points, c_points


@pytest.mark.parametrize("algo_cls", [OutlierCorrectionLinearInterpolation, OutlierCorrectionForouzanfar2018])
class TestSyntheticOutlierCorrection:
    @pytest.mark.parametrize(
        ("shift", "missing"),
        [
            ({20: 40}, ()),  # B-point 40 ms too late (negative stationarized residual), not corrected before #95
            ({20: -40}, ()),  # B-point 40 ms too early (positive stationarized residual)
            ({20: 40}, (10,)),  # too late B-point and a missing B-point
        ],
    )
    def test_extreme_is_corrected(self, algo_cls, shift, missing):
        b_points, c_points = _synthetic_points(shift, missing)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = (
                algo_cls()
                .correct_outlier(b_points=b_points, c_points=c_points, sampling_rate_hz=SAMPLING_RATE_HZ)
                .points_
            )

        assert result.index.equals(b_points.index)
        # nothing is dropped: missing B-points are imputed and all B-points end up close to the clean series
        assert result["b_point_sample"].notna().all()
        deviation = (result["b_point_sample"].astype(float) - B_POINTS_CLEAN).abs()
        assert deviation.max() <= 4
        # only the shifted and the missing B-points are changed
        changed = result.index[(result["b_point_sample"] != b_points["b_point_sample"]).fillna(True)].tolist()
        assert changed == sorted([*shift, *missing])
        assert not [w for w in caught if "did not converge" in str(w.message)]

    def test_clean_series_is_unchanged(self, algo_cls):
        b_points, c_points = _synthetic_points({})
        result = (
            algo_cls().correct_outlier(b_points=b_points, c_points=c_points, sampling_rate_hz=SAMPLING_RATE_HZ).points_
        )
        np.testing.assert_array_equal(result["b_point_sample"].to_numpy(dtype=float), B_POINTS_CLEAN)

    @pytest.mark.parametrize(
        ("flagged", "expected_ids"),
        [([20], r"\[20\]"), (list(range(5, 17)), r"\[5, 6, 7, 8, 9, 10, 11, 12, 13, 14, \.\.\.\]")],
    )
    def test_warns_if_not_converged(self, algo_cls, monkeypatch, flagged, expected_ids):
        b_points, c_points = _synthetic_points({20: 40})
        max_cycles = {OutlierCorrectionLinearInterpolation: 199, OutlierCorrectionForouzanfar2018: 29}[algo_cls]

        def _always_outlier(stationary_data):
            return pd.DataFrame({"outliers": True}, index=stationary_data.index[flagged])

        monkeypatch.setattr(algo_cls, "detect_b_point_outlier", staticmethod(_always_outlier))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="(?!.*did not converge)")
            with pytest.warns(
                UserWarning,
                match=rf"did not converge: stopped after {max_cycles} correction cycles with {len(flagged)} outlier\(s\) "
                rf"still detected \(heartbeats: {expected_ids}\)",
            ):
                result = (
                    algo_cls()
                    .correct_outlier(b_points=b_points, c_points=c_points, sampling_rate_hz=SAMPLING_RATE_HZ)
                    .points_
                )
        assert result["b_point_sample"].notna().all()
