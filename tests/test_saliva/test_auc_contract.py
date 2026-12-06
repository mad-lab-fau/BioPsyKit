"""Multianalyte AUC must forward options and validate its time coordinates."""

import numpy as np
import pandas as pd
import pytest

from biopsykit.saliva import auc


def saliva_data():
    index = pd.MultiIndex.from_product([["subject"], ["S1", "S2", "S3"]], names=["subject", "sample"])
    return pd.DataFrame({"cortisol": [1.0, 3.0, 5.0], "amylase": [2.0, 6.0, 10.0]}, index=index)


def test_multianalyte_auc_post_equals_individual_calls():
    data = saliva_data()
    original = data.copy(deep=True)
    together = auc(data, saliva_type=["cortisol", "amylase"], sample_times=[-10, 0, 10], compute_auc_post=True)
    for analyte in together:
        single = auc(data[[analyte]], saliva_type=analyte, sample_times=[-10, 0, 10], compute_auc_post=True)
        pd.testing.assert_frame_equal(together[analyte], single)
        assert f"{analyte}_auc_i_post" in single
    pd.testing.assert_frame_equal(data, original)


@pytest.mark.parametrize("times", [[-30, -20, -10], [-10, np.nan, 10], [-10, np.inf, 10]])
def test_invalid_post_interval_or_time_values_raise_clearly(times):
    with pytest.raises(ValueError, match="finite|post|nonnegative"):
        auc(saliva_data()[["cortisol"]], sample_times=times, compute_auc_post=True)
