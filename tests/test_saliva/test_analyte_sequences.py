"""Saliva analyte sequences and explicit column-pattern pairing (issue #113)."""

from collections import UserList

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from biopsykit import saliva
from biopsykit.saliva import utils
from biopsykit.utils.dtypes import is_saliva_raw_dataframe
from biopsykit.utils.exceptions import ValidationError


@pytest.fixture
def wide_data():
    return pd.DataFrame({"cortisol1": [1], "cortisol10": [2], "amylase1": [3], "amylase10": [4]})


@pytest.fixture
def raw_data():
    return pd.DataFrame(
        {
            "cortisol": [1, 3, 5, 2, 4, 8, 2, 9],
            "amylase": [11, 14, 16, 13, 30, 21, 22, 40],
            "time": [0, 10, 20, 40] * 2,
            "condition": ["b"] * 4 + ["a"] * 4,
        },
        index=pd.MultiIndex.from_product(
            [["s1", "s2"], ["pre", "during", "post", "followup"]], names=["participant", "sample"]
        ),
    )


@pytest.mark.parametrize("sequence", [list, tuple, UserList])
@pytest.mark.parametrize("analytes", [("cortisol",), ("amylase", "cortisol")])
def test_column_suggestions_and_inferred_patterns(wide_data, sequence, analytes):
    requested = sequence(analytes)
    suggestions = utils.get_saliva_column_suggestions(wide_data, requested)
    extracted = utils.extract_saliva_columns(wide_data, requested)
    assert list(suggestions) == list(extracted) == list(analytes)
    for analyte in analytes:
        assert suggestions[analyte] == [rf"^{analyte}(\d+)$"]
        assert_frame_equal(extracted[analyte], wide_data[[f"{analyte}1", f"{analyte}10"]])


@pytest.mark.parametrize("sequence", [list, tuple, UserList])
def test_explicit_pattern_pairing(wide_data, sequence):
    result = utils.extract_saliva_columns(wide_data, ("amylase", "cortisol"), sequence([r"^amylase10$", None]))
    assert list(result) == ["amylase", "cortisol"]
    assert_frame_equal(result["amylase"], wide_data[["amylase10"]])
    assert_frame_equal(result["cortisol"], wide_data[["cortisol1", "cortisol10"]])


@pytest.mark.parametrize("analytes", ["cortisol", ("cortisol",), ["cortisol"]])
@pytest.mark.parametrize("patterns", [r"^cortisol10$", [r"^cortisol10$"], (r"^cortisol10$",)])
def test_single_pattern_for_one_analyte(wide_data, analytes, patterns):
    result = utils.extract_saliva_columns(wide_data, analytes, patterns)
    if isinstance(analytes, str):
        assert isinstance(result, pd.DataFrame)
    else:
        assert list(result) == ["cortisol"]
        result = result["cortisol"]
    assert_frame_equal(result, wide_data[["cortisol10"]])


@pytest.mark.parametrize(
    ("analytes", "patterns"),
    [
        (("cortisol", "amylase"), r"^cortisol\d+$"),
        (("cortisol", "amylase"), ("cortisol",)),
        (("cortisol", "amylase"), ("cortisol", "amylase", "il6")),
        (("cortisol",), ()),
        ("cortisol", ()),
        ("cortisol", ("cortisol", "amylase")),
    ],
)
def test_pattern_count_mismatch_raises(wide_data, analytes, patterns):
    with pytest.raises(ValueError, match="must have same length"):
        utils.extract_saliva_columns(wide_data, analytes, patterns)


@pytest.mark.parametrize("sequence", [list, tuple, UserList])
@pytest.mark.parametrize("analytes", [("cortisol",), ("amylase", "cortisol")])
@pytest.mark.parametrize(
    ("function", "kwargs"),
    [
        (saliva.initial_value, {"remove_first": True}),
        (saliva.max_value, {"remove_first": True}),
        (saliva.max_increase, {"remove_first": True, "percent": True}),
        (saliva.auc, {"remove_first": True, "compute_auc_post": True}),
        (saliva.slope, {"sample_idx": (0, 2)}),
        (saliva.standard_features, {"group_cols": ["condition"]}),
        (saliva.mean_se, {"group_cols": ["condition", "sample"]}),
    ],
)
def test_feature_sequence_matches_individual_analytes(raw_data, sequence, analytes, function, kwargs):
    requested = sequence(analytes)
    assert is_saliva_raw_dataframe(raw_data, requested)
    result = function(raw_data, saliva_type=requested, order="time", **kwargs)
    assert list(result) == list(analytes)
    for analyte in analytes:
        expected = function(raw_data, saliva_type=analyte, order="time", **kwargs)
        assert_frame_equal(result[analyte], expected)


def test_missing_analyte_rejected_by_validator_and_features(raw_data):
    analytes = ("cortisol", "missing")
    assert is_saliva_raw_dataframe(raw_data, analytes, raise_exception=False) is False
    with pytest.raises(ValidationError, match="missing"):
        saliva.max_value(raw_data, saliva_type=analytes)
