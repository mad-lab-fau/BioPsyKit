import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from biopsykit import saliva
from biopsykit.saliva.utils import extract_saliva_columns, get_saliva_column_suggestions


def test_suggestion_sequences_match_list():
    data = pd.DataFrame({"cortisol1": [1], "amylase1": [2]})
    assert get_saliva_column_suggestions(data, ("cortisol", "amylase")) == get_saliva_column_suggestions(
        data, ["cortisol", "amylase"]
    )


def test_extract_tuple_patterns():
    data = pd.DataFrame({"cortisol1": [1], "amylase1": [2]})
    result = extract_saliva_columns(data, ("cortisol", "amylase"), (r"^cortisol\d+$", r"^amylase\d+$"))
    assert list(result["cortisol"].columns) == ["cortisol1"]
    assert list(result["amylase"].columns) == ["amylase1"]


@pytest.mark.parametrize("patterns", [(r"cortisol\d+",), r"cortisol\d+"])
def test_multiple_analytes_reject_unpaired_patterns(patterns):
    with pytest.raises(ValueError, match="same length"):
        extract_saliva_columns(pd.DataFrame(), ("cortisol", "amylase"), patterns)


@pytest.mark.parametrize(
    "name",
    [
        "max_value",
        "initial_value",
        "max_increase",
        "auc",
        "slope",
        "standard_features",
        "mean_se",
    ],
)
def test_feature_functions_accept_tuple_analytes(name):
    index = pd.MultiIndex.from_product([["S1", "S2"], ["S0", "S1", "S2"]], names=["subject", "sample"])
    data = pd.DataFrame(
        {
            "cortisol": [1, 2, 3, 2, 3, 4],
            "amylase": [3, 4, 5, 4, 5, 6],
            "time": [0, 10, 20] * 2,
        },
        index=index,
    )
    function = getattr(saliva, name)
    kwargs = {"sample_idx": (0, -1)} if name == "slope" else {}
    expected = function(data, saliva_type=["cortisol", "amylase"], **kwargs)
    actual = function(data, saliva_type=("cortisol", "amylase"), **kwargs)
    assert actual.keys() == expected.keys()
    for key in expected:
        assert_frame_equal(actual[key], expected[key])
