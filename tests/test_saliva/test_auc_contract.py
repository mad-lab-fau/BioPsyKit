"""Multianalyte AUC must forward options and validate its time coordinates."""

import numpy as np
import pandas as pd
import pytest

from biopsykit.saliva import auc, slope


def saliva_data():
    index = pd.MultiIndex.from_product([["participant"], ["S1", "S2", "S3"]], names=["participant", "sample"])
    return pd.DataFrame({"cortisol": [1.0, 3.0, 5.0], "amylase": [2.0, 6.0, 10.0]}, index=index)


def test_multianalyte_auc_post_equals_individual_calls():
    data = saliva_data()
    original = data.copy(deep=True)
    together = auc(data, saliva_type=["cortisol", "amylase"], sample_times=[-10, 0, 10], compute_auc_post=True)
    for analyte in together:
        single = auc(data[[analyte]], saliva_type=analyte, sample_times=[-10, 0, 10], compute_auc_post=True)
        pd.testing.assert_frame_equal(together[analyte], single)
        assert f"{analyte}_auc_i_post" in single
    assert together["cortisol"].iloc[0].to_dict() == {
        "cortisol_auc_g": 60.0,
        "cortisol_auc_i": 40.0,
        "cortisol_auc_i_post": 10.0,
    }
    assert together["amylase"].iloc[0].to_dict() == {
        "amylase_auc_g": 120.0,
        "amylase_auc_i": 80.0,
        "amylase_auc_i_post": 20.0,
    }
    pd.testing.assert_frame_equal(data, original)


def multi_subject_data(cortisol, time=None):
    index = pd.MultiIndex.from_product(
        [["s1", "s2", "s3"][: len(cortisol) // 3], ["S1", "S2", "S3"]], names=["participant", "sample"]
    )
    data = pd.DataFrame({"cortisol": cortisol}, index=index)
    if time is not None:
        data["time"] = time
    return data


@pytest.mark.parametrize(
    ("times", "match"),
    [([-30, -20, -10], "nonnegative"), ([-10, 0, np.inf], "infinite")],
)
def test_invalid_post_interval_or_infinite_times_raise_clearly(times, match):
    with pytest.raises(ValueError, match=match):
        auc(saliva_data()[["cortisol"]], sample_times=times, compute_auc_post=True)


def test_infinite_times_raise_in_2d_sample_times():
    data = multi_subject_data([1, 3, 5, 2, 4, 8])
    times = np.array([[-10, 0, 10], [-10, 0, np.inf]])
    with pytest.raises(ValueError, match="infinite"):
        auc(data, saliva_type="cortisol", sample_times=times)


def test_non_increasing_times_with_missing_values_raise():
    with pytest.raises(ValueError, match="increasing"):
        auc(saliva_data()[["cortisol"]], sample_times=[0, np.nan, -10])
    with pytest.raises(ValueError, match="increasing"):
        auc(
            multi_subject_data([1, 3, 5, 2, 4, 8]),
            saliva_type="cortisol",
            sample_times=[[-10, 0, 10], [0, np.nan, -10]],
        )
    result = auc(saliva_data()[["cortisol"]], sample_times=[-10, np.nan, 10])
    assert result.shape == (1, 2)


def test_infinite_times_raise_in_slope():
    with pytest.raises(ValueError, match="infinite"):
        slope(saliva_data()[["cortisol"]], sample_idx=[0, 2], sample_times=[-10, 0, np.inf])


def test_missing_sample_time_gives_nan_not_error():
    result = auc(saliva_data()[["cortisol"]], sample_times=[-10, np.nan, 10], compute_auc_post=True)
    assert result.shape == (1, 3)
    assert result.isna().all().all()


def test_missing_sample_time_in_slope_still_returns_values():
    result = slope(saliva_data()[["cortisol"]], sample_idx=[0, 2], sample_times=[-10, np.nan, 10])
    assert result.iloc[0, 0] == pytest.approx(0.2)


def test_per_subject_missing_time_only_affects_that_subject():
    data = multi_subject_data([1, 3, 5, 2, 4, 8], time=[-10, 0, 10, -10, np.nan, 10])
    result = auc(data, saliva_type="cortisol")
    np.testing.assert_allclose(result.to_numpy(), [[60.0, 40.0], [np.nan, np.nan]])


def test_missing_values_give_nan_for_affected_features_only():
    data = multi_subject_data([1, 3, 5, 2, np.nan, 8, np.nan, 4, 6])
    result = auc(data, saliva_type="cortisol", sample_times=[-10, 0, 10], compute_auc_post=True)
    expected = np.array([[60.0, 40.0, 10.0], [np.nan, np.nan, np.nan], [np.nan, np.nan, 10.0]])
    np.testing.assert_allclose(result.to_numpy(), expected)

    slopes = slope(data, saliva_type="cortisol", sample_idx=[0, 2], sample_times=[-10, 0, 10])
    np.testing.assert_allclose(slopes.to_numpy().ravel(), [0.2, 0.3, np.nan])


def test_shared_time_column_with_nan_matches_sample_times_argument():
    data = multi_subject_data([1, 3, 5, 2, 4, 8], time=[-10, np.nan, 10] * 2)
    from_column = auc(data, saliva_type="cortisol", compute_auc_post=True)
    from_argument = auc(
        data[["cortisol"]], saliva_type="cortisol", sample_times=[-10, np.nan, 10], compute_auc_post=True
    )
    assert "cortisol_auc_i_post" in from_column
    assert from_column["cortisol_auc_i_post"].isna().all()
    pd.testing.assert_frame_equal(from_column, from_argument)


def test_remove_s0_with_missing_s0_time():
    index = pd.MultiIndex.from_product([["s1"], ["S0", "S1", "S2", "S3"]], names=["participant", "sample"])
    data = pd.DataFrame({"cortisol": [1.0, 3.0, 5.0, 7.0]}, index=index)
    result = auc(data, sample_times=[np.nan, -10, 0, 10], remove_s0=True, compute_auc_post=True)
    assert result.iloc[0].to_dict() == {"cortisol_auc_g": 100.0, "cortisol_auc_i": 40.0, "cortisol_auc_i_post": 10.0}


def test_missing_time_inside_post_window_gives_nan_auc_i_post():
    index = pd.MultiIndex.from_product([["s1"], ["S1", "S2", "S3", "S4"]], names=["participant", "sample"])
    data = pd.DataFrame({"cortisol": [1.0, 3.0, 5.0, 7.0]}, index=index)
    result = auc(data, sample_times=[-10, 0, np.nan, 20], compute_auc_post=True)
    assert np.isnan(result["cortisol_auc_i_post"].iloc[0])
