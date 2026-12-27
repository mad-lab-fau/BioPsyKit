"""Tests for :class:`~biopsykit.stats.StatsPipeline`: result columns, p-value correction, brackets, LaTeX export."""

import numpy as np
import pandas as pd
import pingouin as pg
import pytest

from biopsykit.stats import StatsPipeline
from biopsykit.stats.regression import stepwise_backwards_linear_regression

LEGACY_NAMES = {"p_unc": "p-unc", "p_corr": "p-corr", "U_val": "U-val"}


@pytest.fixture
def data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for subject in range(24):
        condition = "Control" if subject % 2 else "Intervention"
        offset = rng.normal(0, 1)
        for i, time in enumerate(["t0", "t1", "t2"]):
            for feature in ["auc", "max"]:
                value = 10 + offset + i * (1.2 if condition == "Control" else 0.4) + rng.normal(0, 0.7)
                rows.append((f"Vp{subject:02d}", condition, time, feature, value))
    data = pd.DataFrame(rows, columns=["subject", "condition", "time", "feature", "value"])
    return data.set_index(["subject", "condition", "time", "feature"])


def _between_pipeline(data: pd.DataFrame, **params) -> StatsPipeline:
    pipeline = StatsPipeline(
        steps=[("test", "pairwise_tests")],
        params={"dv": "value", "groupby": "feature", "between": "condition", **params},
    )
    pipeline.apply(data.xs("t2", level="time"))
    return pipeline


def _mixed_pipeline(data: pd.DataFrame, **params) -> StatsPipeline:
    pipeline = StatsPipeline(
        steps=[("prep", "normality"), ("prep", "equal_var"), ("test", "mixed_anova"), ("posthoc", "pairwise_tests")],
        params={
            "dv": "value",
            "groupby": "feature",
            "between": "condition",
            "within": "time",
            "subject": "subject",
            **params,
        },
    )
    pipeline.apply(data)
    return pipeline


def test_between_results(data):
    result = _between_pipeline(data).results["pairwise_tests"]
    np.testing.assert_allclose(result["T"], [4.297, 3.642], atol=5e-4)
    np.testing.assert_allclose(result["hedges"], [1.694, 1.436], atol=5e-4)
    expected = data.xs("t2", level="time").xs("auc", level="feature")["value"]
    expected = pg.ttest(expected.xs("Control", level="condition"), expected.xs("Intervention", level="condition"))
    assert result.loc["auc", "p_unc"].iloc[0] == pytest.approx(expected["p_val"].iloc[0])


@pytest.mark.parametrize(("levels", "n_tests"), [(False, 1), (True, 2)])
def test_multicomp_adds_corrected_p_values(data, levels, n_tests):
    """A missing correction must never pass silently."""
    result = _between_pipeline(data, multicomp={"levels": levels, "method": "bonf"}).results["pairwise_tests"]
    np.testing.assert_allclose(result["p_corr"], np.minimum(result["p_unc"] * n_tests, 1))


def test_brackets_use_corrected_p_values(data):
    pipeline = _mixed_pipeline(data, padjust="bonf")
    box_pairs, pvalues = pipeline.sig_brackets("posthoc", stats_effect_type="within")
    assert box_pairs == [("t0", "t1"), ("t0", "t2"), ("t0", "t1"), ("t0", "t2"), ("t1", "t2")]
    posthoc = pipeline.results["pairwise_tests"]
    corrected = posthoc.loc[posthoc["Contrast"] == "time", "p_corr"]
    np.testing.assert_allclose(pvalues, corrected[corrected < 0.05])


@pytest.mark.parametrize("effect", ["between", "within", "interaction"])
def test_brackets_in_subplots_match_combined_brackets(data, effect):
    pipeline = _mixed_pipeline(data)
    box_pairs, pvalues = pipeline.sig_brackets("posthoc", stats_effect_type=effect)
    pairs_dict, pvalues_dict = pipeline.sig_brackets(
        "posthoc", stats_effect_type=effect, subplots=True, features=["auc", "max"]
    )
    assert len(box_pairs) > 0
    assert pairs_dict["auc"] + pairs_dict["max"] == box_pairs
    np.testing.assert_allclose(pvalues_dict["auc"] + pvalues_dict["max"], pvalues)


def test_latex_export(data):
    pipeline = _between_pipeline(data)
    rows = pipeline.stats_to_latex("pairwise_tests")
    assert rows.iloc[0] == "$t(22) = 4.297, p < 0.001, g = 1.694$"
    assert pipeline.stats_to_latex("pairwise_tests", index=("max", 0)) == "$t(22) = 3.642, p = 0.001, g = 1.436$"
    table = pipeline.results_to_latex_table("pairwise_tests")
    assert r"{$t(22)$} & {p} & {Hedges' g}" in table
    assert r"\textit{auc} & 4.297 & <0.001$^{***}$ & 1.694" in table


def test_latex_export_non_parametric(data):
    pipeline = _between_pipeline(data, parametric=False)
    assert pipeline.stats_to_latex("pairwise_tests").iloc[0] == "$U = 129, p = 0.001, g = 1.694$"
    assert r"{U} & {p} & {Hedges' g}" in pipeline.results_to_latex_table("pairwise_tests")


@pytest.mark.parametrize("parametric", [True, False])
def test_results_with_column_names_of_old_pingouin_versions(data, parametric):
    """Results that were exported with pingouin < 0.6 (e.g., ``p-unc``) can still be passed to the pipeline."""
    pipeline = _between_pipeline(data, parametric=parametric)
    result = pipeline.results["pairwise_tests"]
    legacy = result.rename(columns=LEGACY_NAMES)
    assert "p-unc" in legacy.columns
    columns = list(legacy.columns)

    pd.testing.assert_series_equal(pipeline.stats_to_latex(data=legacy), pipeline.stats_to_latex(data=result))
    assert pipeline.stats_to_latex(data=legacy.iloc[0]) == pipeline.stats_to_latex(data=result.iloc[0])
    assert pipeline.results_to_latex_table("pairwise_tests", data=legacy) == pipeline.results_to_latex_table(
        "pairwise_tests"
    )
    assert pipeline.sig_brackets(legacy, stats_effect_type="between") == pipeline.sig_brackets(
        result, stats_effect_type="between"
    )
    pd.testing.assert_frame_equal(pipeline.multicomp(legacy), pipeline.multicomp(result.copy()))
    assert list(legacy.columns) == columns


def test_round_accepts_old_column_names():
    pipeline = StatsPipeline([("test", "anova")], {"dv": "value", "between": "condition"}, round={"p-unc": 2, "F": 1})
    assert pipeline.round == {"p_unc": 2, "F": 1}


def test_friedman_and_pairwise_ttests_alias(data):
    pipeline = StatsPipeline(
        steps=[("test", "friedman")],
        params={"dv": "value", "groupby": "feature", "within": "time", "subject": "subject"},
    )
    assert (pipeline.apply(data)["friedman"]["p_unc"] < 0.001).all()

    params = {"dv": "value", "groupby": "feature", "between": "condition"}
    data = data.xs("t2", level="time")
    old_name = StatsPipeline([("test", "pairwise_ttests")], params.copy()).apply(data)["pairwise_ttests"]
    pd.testing.assert_frame_equal(
        old_name, StatsPipeline([("test", "pairwise_tests")], params.copy()).apply(data)["pairwise_tests"]
    )


def test_stepwise_regression_removes_unrelated_predictors():
    rng = np.random.default_rng(1)
    predictors = pd.DataFrame(rng.normal(size=(40, 4)), columns=list("wxyz"))
    dv = 2 * predictors["w"] + predictors["x"] + rng.normal(size=40)
    model = stepwise_backwards_linear_regression(predictors, dv)
    assert {"w", "x"} <= set(model.index)
    assert model.loc["w", "coef"] == pytest.approx(2, abs=0.5)
