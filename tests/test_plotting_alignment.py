"""Plot coordinates must retain category/value identity and the requested axes."""

from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from biopsykit.plotting import feature_boxplot, lineplot, multi_feature_boxplot


@pytest.mark.parametrize("order", [None, ["B", "A"], ["A", "B"], ["B"]])
def test_lineplot_pairs_values_with_categories(order):
    data = pd.DataFrame({"phase": ["B", "B", "A", "A"], "value": [18.0, 22.0, 9.0, 11.0]})
    original = data.copy(deep=True)
    fig, ax = lineplot(data, x="phase", y="value", order=order)
    expected_levels = ["B", "A"] if order is None else order
    expected_positions = np.arange(len(expected_levels))
    means = {"A": 10.0, "B": 20.0}
    errors = {"A": 1.0, "B": 2.0}
    expected_means = np.array([means[level] for level in expected_levels])
    expected_errors = np.array([errors[level] for level in expected_levels])
    line, (lower, upper), _ = ax.containers[0].lines
    np.testing.assert_allclose(line.get_xdata(), expected_positions)
    np.testing.assert_allclose(line.get_ydata(orig=False), expected_means)
    np.testing.assert_allclose(lower.get_ydata(orig=False), expected_means - expected_errors)
    np.testing.assert_allclose(upper.get_ydata(orig=False), expected_means + expected_errors)
    np.testing.assert_allclose(ax.get_xticks(), expected_positions)
    assert [label.get_text() for label in ax.get_xticklabels()] == expected_levels
    pd.testing.assert_frame_equal(data, original)
    plt.close(fig)


def test_numeric_lineplot_pairs_values_with_positions():
    data = pd.DataFrame({"time": [10, 10, 0, 0], "value": [20.0, 20.0, 10.0, 10.0]})
    fig, ax = lineplot(data, x="time", y="value")
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [10, 0])
    np.testing.assert_allclose(ax.lines[0].get_ydata(orig=False), [20, 10])
    np.testing.assert_allclose(ax.get_xticks(), [10, 0])
    assert [label.get_text() for label in ax.get_xticklabels()] == ["10", "0"]
    plt.close(fig)


def test_lineplot_keeps_missing_hue_categories_aligned():
    data = pd.DataFrame(
        {"phase": ["B", "B", "A", "A", "B", "B"], "value": [20, 20, 10, 10, 30, 30], "group": ["one"] * 4 + ["two"] * 2}
    )
    fig, ax = lineplot(data, x="phase", y="value", hue="group")
    lines = [container.lines[0] for container in ax.containers]
    np.testing.assert_allclose(lines[0].get_xdata(), [0, 1])
    np.testing.assert_allclose(lines[1].get_xdata(), [0.01, 1.01])
    np.testing.assert_allclose(np.asarray(lines[0].get_ydata(), dtype=float), [20, 10])
    np.testing.assert_allclose(np.asarray(lines[1].get_ydata(), dtype=float), [30, np.nan], equal_nan=True)
    plt.close(fig)


def test_preaggregated_lineplot_uses_category_column():
    data = pd.DataFrame({"phase": ["B", "A"], "mean": [20.0, 10.0], "se": [0.5, 0.3]})
    fig, ax = lineplot(data, x="phase", y="mean", order=["A", "B"])
    line, (lower, upper), _ = ax.containers[0].lines
    np.testing.assert_allclose(line.get_xdata(), [0, 1])
    np.testing.assert_allclose(line.get_ydata(orig=False), [10, 20])
    np.testing.assert_allclose(lower.get_ydata(orig=False), [9.7, 19.5])
    np.testing.assert_allclose(upper.get_ydata(orig=False), [10.3, 20.5])
    assert [label.get_text() for label in ax.get_xticklabels()] == ["A", "B"]
    plt.close(fig)


@pytest.mark.parametrize("features", [["first"], ["first", "second"]])
def test_multi_feature_boxplot_returns_axes_list(features):
    data = pd.DataFrame(
        {"feature": ["first"] * 4 + ["second"] * 4, "value": range(8), "phase": ["A", "A", "B", "B"] * 2}
    ).set_index("feature", append=True)
    fig, axs = multi_feature_boxplot(data, x="phase", y="value", features=features, group="feature")
    assert isinstance(axs, list)
    assert len(axs) == len(features)
    assert all(ax.figure is fig for ax in axs)
    fig.canvas.draw()
    plt.close(fig)


@pytest.mark.parametrize("multiple", [False, True])
def test_plotting_does_not_consume_callers_statistics_configuration(multiple):
    data = pd.DataFrame({"feature": ["value"] * 4, "value": [1, 2, 3, 4], "phase": ["A", "A", "B", "B"]}).set_index(
        "feature", append=True
    )
    stats = {"pairs": [], "pvalues": []}
    original = deepcopy(stats)
    if multiple:
        fig, _ = multi_feature_boxplot(
            data, x="phase", y="value", features=["value"], group="feature", stats_kwargs=stats
        )
    else:
        fig, _ = feature_boxplot(data, x="phase", y="value", stats_kwargs=stats)
    assert stats == original
    plt.close(fig)
