import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from biopsykit.questionnaires import sssq, sssq_g
from biopsykit.questionnaires.utils import compute_scores, get_supported_questionnaires
from biopsykit.utils.exceptions import ValidationError, ValueRangeError


@pytest.fixture
def item_contrasts():
    # Each row has a single item at 5 and all remaining items at 1.
    items = pd.DataFrame(
        np.ones((24, 24)) + 4 * np.eye(24),
        index=pd.Index(range(1, 25), name="changed_item"),
        columns=[f"item_{i}" for i in range(1, 25)],
    )
    return items


def test_sssq_english_item_mapping(item_contrasts):
    result = sssq(item_contrasts)
    assert_frame_equal(result, sssq(item_contrasts, language="english"))
    assert_frame_equal(result, sssq(item_contrasts, language=None))

    expected = pd.DataFrame(1.0, index=item_contrasts.index, columns=["SSSQ_Distress", "SSSQ_Engagement", "SSSQ_Worry"])
    expected.loc[[1, 3, 4, 6, 7, 8, 9, 10], "SSSQ_Distress"] = 1.5
    expected.loc[[2, 5, 11, 12, 13, 17, 21, 22], "SSSQ_Engagement"] = 1.5
    expected.loc[[14, 15, 16, 18, 19, 20, 23, 24], "SSSQ_Worry"] = 1.5
    assert_frame_equal(result, expected)


def test_sssq_g_item_mapping_and_total(item_contrasts):
    result = sssq_g(item_contrasts)
    assert_frame_equal(result, sssq(item_contrasts, language="german"))

    expected = pd.DataFrame(
        1.0,
        index=item_contrasts.index,
        columns=[
            "SSSQ_G_Distress",
            "SSSQ_G_Worry",
            "SSSQ_G_Confidence",
            "SSSQ_G_NegativeAffect",
            "SSSQ_G_Motivation",
            "SSSQ_G_SelfEvaluation",
        ],
    )
    expected.loc[[1, 6, 7, 8, 9], "SSSQ_G_Distress"] = 1.8
    expected.loc[[18, 19, 20, 23, 24], "SSSQ_G_Worry"] = 1.8
    expected.loc[[2, 5, 17, 21, 22], "SSSQ_G_Confidence"] = 1.8
    expected.loc[[3, 4, 10], "SSSQ_G_NegativeAffect"] = 7 / 3
    expected.loc[[11, 12, 13], "SSSQ_G_Motivation"] = 7 / 3
    expected.loc[[14, 15, 16], "SSSQ_G_SelfEvaluation"] = 7 / 3
    # Baseline total after reversal is (16 * 1 + 8 * 5) / 24.
    # A change in one reversed item reduces the total by 4 / 24.
    expected["SSSQ_G_Total"] = 60 / 24
    expected.loc[[2, 5, 11, 12, 13, 17, 21, 22], "SSSQ_G_Total"] = 52 / 24
    assert_frame_equal(result, expected)


@pytest.mark.parametrize("scorer", [sssq, sssq_g])
def test_sssq_columns_and_missing_rows(scorer, item_contrasts):
    data = item_contrasts.assign(unrelated=100)
    data.loc[25] = np.nan
    selected = scorer(data, columns=item_contrasts.columns)
    assert_frame_equal(selected.loc[item_contrasts.index], scorer(item_contrasts))
    assert selected.loc[25].isna().all()


@pytest.mark.parametrize(("scorer", "prefix"), [(sssq, "SSSQ"), (sssq_g, "SSSQ_G")])
@pytest.mark.parametrize("subscales", [{"Custom": [1, 2]}, {"Custom": ["item_1", "item_2"]}])
def test_sssq_custom_subscales(scorer, prefix, subscales):
    data = pd.DataFrame({"item_1": [1.0, 3.0], "item_2": [5.0, np.nan]})
    result = scorer(data, subscales=subscales)
    assert_frame_equal(result, pd.DataFrame({f"{prefix}_Custom": [3.0, 3.0]}))


@pytest.mark.parametrize("scorer", [sssq, sssq_g])
def test_sssq_validation(scorer, item_contrasts):
    with pytest.raises(ValidationError):
        scorer(item_contrasts.iloc[:, :-1])
    invalid = item_contrasts.copy()
    invalid.iloc[0, 0] = 6
    with pytest.raises(ValueRangeError):
        scorer(invalid)


def test_sssq_unsupported_language(item_contrasts):
    with pytest.raises(ValueError, match="questionnaire_version"):
        sssq(item_contrasts, language="unsupported")


def test_sssq_compute_scores_both_versions(item_contrasts):
    columns = item_contrasts.columns
    result = compute_scores(item_contrasts, {"sssq": columns, "sssq_g": columns})
    assert_frame_equal(result, sssq(item_contrasts).join(sssq_g(item_contrasts)))
    supported = get_supported_questionnaires()
    assert "sssq" in supported
    assert "sssq_g" in supported
