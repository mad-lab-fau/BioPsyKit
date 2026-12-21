"""Tests for formatting numbers in statistical LaTeX exports."""

import pandas as pd
import pytest

from biopsykit.stats.stats import StatsPipeline


@pytest.fixture
def statistics_result() -> pd.DataFrame:
    """Supply a deterministic pairwise test result without fitting a model."""
    return pd.DataFrame(
        {"T": [1.23456], "dof": [12.0], "p-unc": [0.00009], "hedges": [0.56789]},
        index=pd.Index(["example"], name="outcome"),
    )


def test_custom_number_format_in_latex_statement(statistics_result):
    """Use the requested format for statistics and effect sizes in LaTeX statements."""
    pipe = StatsPipeline(steps=[], params={})

    default = pipe.stats_to_latex(data=statistics_result.iloc[0])
    formatted = pipe.stats_to_latex(data=statistics_result, number_format=".1f")

    assert default == "$t(12) = 1.235, p < 0.001, g = 0.568$"
    assert formatted.loc["example"] == "$t(12) = 1.2, p < 0.001, g = 0.6$"


def test_custom_number_format_in_latex_table(statistics_result):
    """Use the custom format in table cells while preserving significance markers."""
    pipe = StatsPipeline(steps=[], params={})

    default = pipe.results_to_latex_table("pairwise_tests", data=statistics_result)
    formatted = pipe.results_to_latex_table("pairwise_tests", data=statistics_result, number_format=".1f")

    assert "1.235" in default
    assert "0.568" in default
    assert "1.2" in formatted
    assert "0.6" in formatted
    assert "1.235" not in formatted
    assert "0.568" not in formatted
    assert "<0.001$^{***}$" in formatted


def test_scientific_number_format_in_latex(statistics_result):
    """Render exponents in LaTeX math mode and keep e notation for siunitx cells."""
    pipe = StatsPipeline(steps=[], params={})
    statistics_result.loc["example", "T"] = 0.0000123456

    statement = pipe.stats_to_latex(data=statistics_result.iloc[0], number_format=".3g")
    table = pipe.results_to_latex_table("pairwise_tests", data=statistics_result, number_format=".2e")

    assert statement == r"$t(12) = 1.23\times 10^{-5}, p < 0.001, g = 0.568$"
    assert "1.23e-05" in table

    statement = pipe.stats_to_latex(data=statistics_result.iloc[0], number_format=".2e")

    assert statement == r"$t(12) = 1.23\times 10^{-5}, p < 0.001, g = 5.68\times 10^{-1}$"


@pytest.mark.parametrize("number_format", [".1%", ",.1f", "_>10.2f"])
def test_invalid_latex_number_format(statistics_result, number_format):
    """Reject formats that can inject non-numeric markup into LaTeX."""
    pipe = StatsPipeline(steps=[], params={})

    with pytest.raises(ValueError, match="number_format must use"):
        pipe.stats_to_latex(data=statistics_result.iloc[0], number_format=number_format)
    with pytest.raises(ValueError, match="number_format must use"):
        pipe.results_to_latex_table("pairwise_tests", data=statistics_result, number_format=number_format)
