"""Plot coordinates must retain category/value identity and the requested axes."""

from copy import deepcopy
from decimal import Decimal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from biopsykit.plotting import feature_boxplot, lineplot, multi_feature_boxplot


@pytest.mark.parametrize(
    ("kwargs", "expected_levels"),
    [
        ({}, ["A", "B"]),
        ({"order": None}, ["A", "B"]),
        ({"order": ["B", "A"]}, ["B", "A"]),
        ({"order": ["A", "B"]}, ["A", "B"]),
        ({"order": ["B"]}, ["B"]),
    ],
)
def test_lineplot_pairs_values_with_categories(kwargs, expected_levels):
    data = pd.DataFrame({"phase": ["B", "B", "A", "A"], "value": [18.0, 22.0, 9.0, 11.0]})
    original = data.copy(deep=True)
    fig, ax = lineplot(data, x="phase", y="value", **kwargs)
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


@pytest.mark.parametrize("categories", [["A", "B"], ["B", "A"], ["A", "unused", "B"]])
def test_lineplot_respects_declared_categorical_order(categories):
    data = pd.DataFrame(
        {
            "phase": pd.Categorical(["B", "B", "A", "A"], categories=categories, ordered=True),
            "value": [18.0, 22.0, 9.0, 11.0],
        }
    )
    fig, ax = lineplot(data, x="phase", y="value")
    expected_levels = [level for level in categories if level != "unused"]
    means = {"A": 10.0, "B": 20.0}
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [means[level] for level in expected_levels])
    assert [label.get_text() for label in ax.get_xticklabels()] == expected_levels
    plt.close(fig)


def test_lineplot_custom_labels_keep_default_category_mapping():
    data = pd.DataFrame({"phase": ["B", "B", "A", "A"], "value": [18.0, 22.0, 9.0, 11.0]})
    fig, ax = lineplot(data, x="phase", y="value", xticklabels=["Baseline", "Followup"])
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [0, 1])
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [10, 20])
    assert [label.get_text() for label in ax.get_xticklabels()] == ["Baseline", "Followup"]
    plt.close(fig)


def test_numeric_lineplot_pairs_values_with_positions():
    data = pd.DataFrame({"time": [10, 10, 0, 0], "value": [20.0, 20.0, 10.0, 10.0]})
    fig, ax = lineplot(data, x="time", y="value")
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [10, 0])
    np.testing.assert_allclose(ax.lines[0].get_ydata(orig=False), [20, 10])
    np.testing.assert_allclose(ax.get_xticks(), [10, 0])
    assert [label.get_text() for label in ax.get_xticklabels()] == ["10", "0"]
    plt.close(fig)


@pytest.mark.parametrize("dtype", ["float32", "Float32"])
@pytest.mark.parametrize("preaggregated", [False, True])
@pytest.mark.parametrize("categorical_x", [False, True])
@pytest.mark.parametrize(
    ("order", "means", "errors"),
    [([0.0, 0.1], [20.0, 10.0], [2.0, 1.0]), ([0.1, 0.2], [10.0, np.nan], [1.0, np.nan])],
)
def test_lineplot_explicit_floating_order_matches_source_precision(
    dtype, preaggregated, categorical_x, order, means, errors
):
    if preaggregated:
        data = pd.DataFrame({"time": pd.Series([0.0, 0.1], dtype=dtype), "mean": [20.0, 10.0], "se": [2.0, 1.0]})
        y = "mean"
    else:
        data = pd.DataFrame({"time": pd.Series([0.0, 0.0, 0.1, 0.1], dtype=dtype), "value": [18, 22, 9, 11]})
        y = "value"
    if categorical_x:
        data["time"] = pd.Categorical(data["time"])
    fig, ax = lineplot(data, x="time", y=y, order=order)
    line, (lower, upper), _ = ax.containers[0].lines
    np.testing.assert_array_equal(line.get_xdata(), order)
    np.testing.assert_allclose(line.get_ydata(), means)
    np.testing.assert_allclose(lower.get_ydata(), np.asarray(means) - errors)
    np.testing.assert_allclose(upper.get_ydata(), np.asarray(means) + errors)
    assert [label.get_text() for label in ax.get_xticklabels()] == [str(level) for level in order]
    plt.close(fig)


@pytest.mark.parametrize("dtype", ["float32", "Float32"])
@pytest.mark.parametrize("preaggregated", [False, True])
@pytest.mark.parametrize("order_name", ["order", "hue_order"])
def test_lineplot_rejects_order_levels_collapsing_at_source_precision(dtype, preaggregated, order_name):
    if preaggregated:
        data = pd.DataFrame({"time": pd.Series([0.1, 0.2], dtype=dtype), "mean": [20.0, 10.0], "se": [2.0, 1.0]})
        y = "mean"
    else:
        data = pd.DataFrame({"time": pd.Series([0.1, 0.1, 0.2, 0.2], dtype=dtype), "value": [18, 22, 9, 11]})
        y = "value"
    kwargs = {order_name: [0.1, 0.100000001, 0.2]}
    if order_name == "hue_order":
        data["group"] = data["time"]
        kwargs["hue"] = "group"
    figures_before = plt.get_fignums()
    with pytest.raises(ValueError, match=rf"{order_name}.*collapse.*precision"):
        lineplot(data, x="time", y=y, **kwargs)
    assert plt.get_fignums() == figures_before


@pytest.mark.parametrize("preaggregated", [False, True])
@pytest.mark.parametrize(
    ("levels", "missing_count"),
    [
        ([np.nan, 10, 0, 20], 1),
        ([10, np.nan, 0, np.nan], 2),
        ([np.nan] * 4, 4),
        (["B", "A", "C", None], 1),
        (pd.to_datetime(["2026-01-01", "2026-01-02", None, "2026-01-04"]), 1),
    ],
)
def test_lineplot_rejects_missing_x_values_before_creating_figure(preaggregated, levels, missing_count):
    if preaggregated:
        data = pd.DataFrame({"time": levels, "mean": [18.0, 22.0, 9.0, 11.0], "se": [1.0] * 4})
        y = "mean"
    else:
        data = pd.DataFrame({"time": levels, "value": [18.0, 22.0, 9.0, 11.0]})
        y = "value"
    figures_before = plt.get_fignums()
    with pytest.raises(ValueError, match=rf"lineplot: {missing_count} row.*'time'; x values must not be missing"):
        lineplot(data, x="time", y=y)
    assert plt.get_fignums() == figures_before


def test_lineplot_rejects_missing_x_index_before_creating_figure():
    data = pd.DataFrame({"value": [10, 20]}, index=pd.Index([0.0, np.nan], name="time"))
    figures_before = plt.get_fignums()
    with pytest.raises(ValueError, match="lineplot: 1 row has.*'time'; x values must not be missing"):
        lineplot(data, x="time", y="value")
    assert plt.get_fignums() == figures_before


@pytest.mark.parametrize("preaggregated", [False, True])
@pytest.mark.parametrize("categorical_hue", [False, True])
@pytest.mark.parametrize(("groups", "missing_count"), [(["one", "one", None, None], 2), ([None] * 4, 4)])
def test_lineplot_rejects_missing_hue_values_before_creating_figure(
    preaggregated, categorical_hue, groups, missing_count
):
    if preaggregated:
        data = pd.DataFrame({"time": [0, 1, 0, 1], "mean": [10.0, 20.0, 30.0, 40.0], "se": [1.0] * 4})
        y = "mean"
    else:
        data = pd.DataFrame({"time": [0, 1, 0, 1], "value": [10.0, 20.0, 30.0, 40.0]})
        y = "value"
    data["group"] = pd.Categorical(groups, categories=["one", "two"]) if categorical_hue else groups
    figures_before = plt.get_fignums()
    with pytest.raises(ValueError, match=rf"lineplot: {missing_count} rows.*'group'; hue values must not be missing"):
        lineplot(data, x="time", y=y, hue="group")
    assert plt.get_fignums() == figures_before


@pytest.mark.parametrize("dtype", ["float64", "Float64", "Int64"])
def test_lineplot_preserves_missing_measurement_behavior(dtype):
    data = pd.DataFrame(
        {"time": [0, 0, 0, 10, 10, 20, 20], "value": pd.Series([18, 22, np.nan, 9, 11, np.nan, np.nan], dtype=dtype)}
    )
    fig, ax = lineplot(data, x="time", y="value")
    line, (lower, upper), _ = ax.containers[0].lines
    means = np.array([20.0, 10.0, np.nan])
    errors = np.array([np.sqrt(8 / 3), 1.0, np.nan])
    np.testing.assert_allclose(line.get_xdata(), [0, 10, 20])
    np.testing.assert_allclose(line.get_ydata(), means)
    np.testing.assert_allclose(lower.get_ydata(), means - errors)
    np.testing.assert_allclose(upper.get_ydata(), means + errors)
    plt.close(fig)


@pytest.mark.parametrize(("levels", "order"), [([], None), (["A"], []), ([], ["A"]), (["A"], [np.nan])])
def test_lineplot_rejects_empty_x_levels(levels, order):
    data = pd.DataFrame({"phase": levels, "value": [1.0] * len(levels)})
    with pytest.raises(ValueError, match="No x categories to plot for 'phase'"):
        lineplot(data, x="phase", y="value", order=order)


@pytest.mark.parametrize("dtype", ["float64", "Float64", "Int64"])
@pytest.mark.parametrize("categorical_hue", [False, True])
def test_lineplot_keeps_missing_hue_categories_aligned(dtype, categorical_hue):
    data = pd.DataFrame(
        {
            "phase": ["B", "B", "A", "A", "B", "B"],
            "value": pd.Series([18, 22, 9, 11, 27, 33], dtype=dtype),
            "group": ["one"] * 4 + ["two"] * 2,
        }
    )
    if categorical_hue:
        data["group"] = pd.Categorical(data["group"], categories=["one", "unused", "two"])
    fig, ax = lineplot(data, x="phase", y="value", hue="group")
    assert [container.get_label() for container in ax.containers] == ["one", "two"]
    first, second = [container.lines for container in ax.containers]
    np.testing.assert_allclose(first[0].get_xdata(), [0, 1])
    np.testing.assert_allclose(second[0].get_xdata(), [0.01, 1.01])
    np.testing.assert_allclose(first[0].get_ydata(), [10, 20])
    np.testing.assert_allclose(second[0].get_ydata(), [np.nan, 30])
    np.testing.assert_allclose(first[1][0].get_ydata(), [9, 18])
    np.testing.assert_allclose(first[1][1].get_ydata(), [11, 22])
    np.testing.assert_allclose(second[1][0].get_ydata(), [np.nan, 27])
    np.testing.assert_allclose(second[1][1].get_ydata(), [np.nan, 33])
    plt.close(fig)


def test_lineplot_explicit_hue_order_rejects_unobserved_categories():
    data = pd.DataFrame(
        {
            "phase": ["A", "B", "A", "B"],
            "value": [10, 20, 30, 40],
            "group": pd.Categorical(["one", "one", "two", "two"], categories=["one", "unused", "two", "other_unused"]),
        }
    )
    with pytest.raises(ValueError, match="hue_order.*unused.*other_unused"):
        lineplot(data, x="phase", y="value", hue="group", hue_order=["two", "unused", "one", "other_unused"])

    fig, ax = lineplot(data, x="phase", y="value", hue="group", hue_order=["two", "one"])
    assert [container.get_label() for container in ax.containers] == ["two", "one"]
    np.testing.assert_allclose(ax.containers[0].lines[0].get_ydata(), [30, 40])
    np.testing.assert_allclose(ax.containers[1].lines[0].get_ydata(), [10, 20])
    plt.close(fig)


@pytest.mark.parametrize("dtype", ["float32", "Float32"])
@pytest.mark.parametrize("categorical_hue", [False, True])
def test_lineplot_explicit_hue_order_matches_source_precision(dtype, categorical_hue):
    data = pd.DataFrame(
        {
            "phase": ["A", "B", "A", "B"],
            "value": [10, 20, 30, 40],
            "group": pd.Series([0.1, 0.1, 0.2, 0.2], dtype=dtype),
        }
    )
    if categorical_hue:
        data["group"] = pd.Categorical(data["group"])
    fig, ax = lineplot(data, x="phase", y="value", hue="group", hue_order=[0.2, 0.1])
    assert [container.get_label() for container in ax.containers] == ["0.2", "0.1"]
    np.testing.assert_allclose(ax.containers[0].lines[0].get_ydata(), [30, 40])
    np.testing.assert_allclose(ax.containers[1].lines[0].get_ydata(), [10, 20])
    plt.close(fig)


@pytest.mark.parametrize(
    ("values", "levels", "expected_errors"),
    [
        ([18, 22, 9, 11], ["B", "B", "A", "A"], [1.0, 2.0]),
        ([18.0, 22.0, np.nan, 9.0, 11.0], ["B", "B", "B", "A", "A"], [1.0, np.sqrt(8 / 3)]),
    ],
)
def test_lineplot_accepts_raw_object_numeric_values(values, levels, expected_errors):
    data = pd.DataFrame({"phase": levels, "value": pd.Series(values, dtype=object)})
    fig, ax = lineplot(data, x="phase", y="value")
    line, (lower, upper), _ = ax.containers[0].lines
    means = np.array([10.0, 20.0])
    np.testing.assert_allclose(line.get_ydata(), means)
    np.testing.assert_allclose(lower.get_ydata(), means - expected_errors)
    np.testing.assert_allclose(upper.get_ydata(), means + expected_errors)
    plt.close(fig)


@pytest.mark.parametrize(
    ("means", "errors"),
    [
        (pd.Series([10, 20], dtype=object), pd.Series([1, 2], dtype=object)),
        (pd.Series([10.0, 20.0, np.nan], dtype=object), pd.Series([1.0, 2.0, np.nan], dtype=object)),
        (
            pd.Series([Decimal("10"), Decimal("20")], dtype=object),
            pd.Series([Decimal("1"), Decimal("2")], dtype=object),
        ),
        (pd.Series(pd.Categorical([10, 20])), pd.Series(pd.Categorical([1, 2]))),
    ],
    ids=["object-ints", "object-floats-with-nan", "decimal", "numeric-categorical"],
)
def test_lineplot_accepts_preaggregated_numeric_values(means, errors):
    data = pd.DataFrame({"phase": ["A", "B", "C"][: len(means)], "mean": means, "se": errors})
    fig, ax = lineplot(data, x="phase", y="mean")
    line, (lower, upper), _ = ax.containers[0].lines
    expected_means = np.array([10.0, 20.0, np.nan])[: len(means)]
    expected_errors = np.array([1.0, 2.0, np.nan])[: len(errors)]
    np.testing.assert_allclose(line.get_ydata(), expected_means)
    np.testing.assert_allclose(lower.get_ydata(), expected_means - expected_errors)
    np.testing.assert_allclose(upper.get_ydata(), expected_means + expected_errors)
    plt.close(fig)


@pytest.mark.parametrize(
    "temporal_values",
    [
        pd.date_range("2026-01-01", periods=2),
        pd.date_range("2026-01-01", periods=2, tz="UTC"),
        pd.to_timedelta([10, 20], unit="s"),
        pd.period_range("2026-01-01", periods=2, freq="D"),
    ],
    ids=["datetime", "datetime-tz", "timedelta", "period"],
)
@pytest.mark.parametrize("column", ["value", "mean", "se"])
@pytest.mark.parametrize("categorical", [False, True])
def test_lineplot_rejects_temporal_measurement_columns(temporal_values, column, categorical):
    data = pd.DataFrame({"phase": ["A", "B"]})
    if column == "value":
        y = "value"
    else:
        data["mean"] = [10.0, 20.0]
        data["se"] = [1.0, 2.0]
        y = "mean"
    data[column] = pd.Categorical(temporal_values) if categorical else pd.Series(temporal_values)
    figures_before = plt.get_fignums()
    with pytest.raises(TypeError, match=f"numeric measurement.*'{column}'.*temporal dtype"):
        lineplot(data, x="phase", y=y)
    assert plt.get_fignums() == figures_before


@pytest.mark.parametrize("kwargs", [{}, {"order": ["A", "B"]}])
def test_preaggregated_lineplot_uses_category_column(kwargs):
    data = pd.DataFrame({"phase": ["B", "A"], "mean": [20.0, 10.0], "se": [0.5, 0.3]})
    fig, ax = lineplot(data, x="phase", y="mean", **kwargs)
    line, (lower, upper), _ = ax.containers[0].lines
    np.testing.assert_allclose(line.get_xdata(), [0, 1])
    np.testing.assert_allclose(line.get_ydata(orig=False), [10, 20])
    np.testing.assert_allclose(lower.get_ydata(orig=False), [9.7, 19.5])
    np.testing.assert_allclose(upper.get_ydata(orig=False), [10.3, 20.5])
    assert [label.get_text() for label in ax.get_xticklabels()] == ["A", "B"]
    plt.close(fig)


@pytest.mark.parametrize(
    ("mean_dtype", "se_dtype"),
    [("Float64", "Float64"), ("Int64", "Int64"), ("float64", "Float64"), ("float64", "Int64")],
)
def test_preaggregated_nullable_lineplot_with_missing_hue_categories(mean_dtype, se_dtype):
    data = pd.DataFrame(
        {
            "phase": ["B", "A", "B"],
            "mean": pd.Series([20, 10, 30], dtype=mean_dtype),
            "se": pd.Series([2, 1, 3], dtype=se_dtype),
            "group": ["one", "one", "two"],
        }
    )
    fig, ax = lineplot(data, x="phase", y="mean", hue="group")
    first, second = [container.lines for container in ax.containers]
    np.testing.assert_allclose(first[0].get_xdata(), [0, 1])
    np.testing.assert_allclose(second[0].get_xdata(), [0.01, 1.01])
    np.testing.assert_allclose(first[0].get_ydata(), [10, 20])
    np.testing.assert_allclose(second[0].get_ydata(), [np.nan, 30])
    np.testing.assert_allclose(first[1][0].get_ydata(), [9, 18])
    np.testing.assert_allclose(first[1][1].get_ydata(), [11, 22])
    np.testing.assert_allclose(second[1][0].get_ydata(), [np.nan, 27])
    np.testing.assert_allclose(second[1][1].get_ydata(), [np.nan, 33])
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


@pytest.mark.parametrize("as_list", [False, True])
def test_multi_feature_boxplot_reuses_supplied_axes(as_list):
    data = pd.DataFrame(
        {"feature": ["first"] * 4 + ["second"] * 4, "value": range(8), "phase": ["A", "A", "B", "B"] * 2}
    ).set_index("feature", append=True)
    fig, axs = plt.subplots(ncols=2)
    if as_list:
        axs = axs.tolist()
    result_fig, result_axs = multi_feature_boxplot(
        data, x="phase", y="value", features=["first", "second"], group="feature", axs=axs
    )
    assert result_fig is fig
    assert result_axs is axs
    assert all(ax.patches for ax in axs)
    plt.close(fig)


def test_single_feature_boxplot_reuses_statistics_configuration():
    data = pd.DataFrame({"feature": ["value"] * 4, "value": [1, 2, 3, 4], "phase": ["A", "A", "B", "B"]}).set_index(
        "feature", append=True
    )
    stats = {"pairs": [("A", "B")], "pvalues": [0.02], "verbose": 0}
    original = deepcopy(stats)
    for _ in range(2):
        fig, ax = feature_boxplot(data, x="phase", y="value", stats_kwargs=stats)
        fig.canvas.draw()
        assert [text.get_text() for text in ax.texts] == ["*"]
        assert stats == original
        plt.close(fig)


def test_multi_feature_boxplot_reuses_nested_statistics_configuration():
    data = pd.DataFrame(
        {
            "feature": ["first"] * 8 + ["second"] * 8,
            "value": range(16),
            "phase": (["A"] * 4 + ["B"] * 4) * 2,
            "condition": ["control", "control", "treatment", "treatment"] * 4,
        }
    ).set_index("feature", append=True)
    stats = {
        "pairs": {
            "first": [(("A", "control"), ("A", "treatment"))],
            "second": [(("B", "control"), ("B", "treatment"))],
        },
        "pvalues": {"first": [0.0005], "second": [0.02]},
        "verbose": 0,
    }
    original = deepcopy(stats)
    for _ in range(2):
        fig, axs = multi_feature_boxplot(
            data,
            x="phase",
            y="value",
            features=["first", "second"],
            group="feature",
            hue="condition",
            stats_kwargs=stats,
        )
        fig.canvas.draw()
        assert [[text.get_text() for text in ax.texts] for ax in axs] == [["***"], ["*"]]
        assert stats == original
        plt.close(fig)


def _boxplot_data():
    return pd.DataFrame(
        {
            "feature": ["first"] * 8 + ["second"] * 8,
            "value": range(16),
            "phase": (["A"] * 4 + ["B"] * 4) * 2,
            "condition": ["control", "control", "treatment", "treatment"] * 4,
        }
    ).set_index("feature", append=True)


def _artist_counts(ax):
    return (len(ax.patches), len(ax.lines), len(ax.texts), len(ax.collections), len(ax.containers))


@pytest.mark.parametrize(
    ("stats", "message"),
    [
        ({"pairs": [("A", "Z")], "pvalues": [0.01]}, "Invalid statistical annotation"),
        ({"pairs": [("A", "B")], "pvalues": [0.01, 0.02]}, "does not match the number of box pairs"),
        ({"pairs": [("A", "B")], "pvalues": []}, "does not match the number of box pairs"),
        ({"pairs": [], "pvalues": [0.01]}, "does not match the number of box pairs"),
        ({"pairs": [("A", "B")], "pvalues": [1.5]}, "between 0 and 1"),
        ({"pairs": [("A", "B")], "pvalues": [-0.1]}, "between 0 and 1"),
        ({"pairs": [("A", "B")], "pvalues": [np.inf]}, "between 0 and 1"),
        ({"pairs": [("A", "B")], "pvalues": ["small"]}, "list of numbers"),
        ({"pairs": [("A", "B")], "pvalues": [True]}, "list of numbers"),
        ({"pairs": [("A", "B", "A")], "pvalues": [0.01]}, "exactly two boxes"),
        ({"pairs": "AB", "pvalues": [0.01]}, "list of box pairs"),
        ({"pairs": [("A", "B")], "test": "not-a-test"}, "not supported"),
        ({"pairs": [("A", "B")], "test": "Mann-Whitney"}, "not supported"),
        ({"pairs": [("A", "B")], "test": "Mann-Whitney", "pvalues": [0.01]}, "not supported"),
        ({"pairs": [("A", "B")], "perform_stat_test": True, "pvalues": [0.01]}, "not supported"),
        ({"pairs": [("A", "B")]}, "'pvalues' are required"),
        ({"pairs": [("A", "B")], "pvalues": None}, "'pvalues' are required"),
        ({"pairs": [("A", "B")], "pvalues": 0.01}, "one-dimensional"),
        ({"pairs": [("A", "B")], "pvalues": [np.nan]}, r"Missing \(NaN or None\).*\(\'A\', \'B\'\)"),
        ({"pairs": [("A", "B"), ("B", "A")], "pvalues": [0.01, None]}, r"Missing \(NaN or None\).*'B', 'A'"),
    ],
)
def test_feature_boxplot_rejects_invalid_statistics_without_drawing(stats, message):
    data = _boxplot_data().xs("first", level="feature", drop_level=False)
    fig, ax = plt.subplots()
    before = _artist_counts(ax)
    original = deepcopy(stats)
    with pytest.raises(ValueError, match=message):
        feature_boxplot(data, x="phase", y="value", ax=ax, stats_kwargs=stats)
    assert _artist_counts(ax) == before == (0, 0, 0, 0, 0)
    assert stats == original
    assert fig.legends == []
    plt.close(fig)


def test_feature_boxplot_invalid_statistics_do_not_leave_new_figure():
    data = _boxplot_data()
    plt.close("all")
    with pytest.raises(ValueError, match="between 0 and 1"):
        feature_boxplot(data, x="phase", y="value", stats_kwargs={"pairs": [("A", "B")], "pvalues": [2]})
    assert plt.get_fignums() == []


def test_feature_boxplot_validates_hue_pairs_before_drawing():
    data = _boxplot_data().xs("first", level="feature", drop_level=False)
    stats = {"pairs": [(("A", "control"), ("A", "missing"))], "pvalues": [0.01]}
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="Invalid statistical annotation"):
        feature_boxplot(data, x="phase", y="value", hue="condition", ax=ax, stats_kwargs=stats)
    assert _artist_counts(ax) == (0, 0, 0, 0, 0)
    plt.close(fig)


@pytest.mark.parametrize(
    ("stats", "message"),
    [
        ({"pairs": {"second": [(("A", "control"), ("A", "missing"))]}, "pvalues": {"second": [0.01]}}, "for 'second'"),
        (
            {"pairs": {"second": [(("A", "control"), ("A", "treatment"))]}, "pvalues": {"second": [0.01, 0.02]}},
            "for 'second'",
        ),
        ({"pairs": {"first": []}, "pvalues": {"first": [0.01]}}, "for 'first'"),
        (
            {"pairs": {"second": [(("A", "control"), ("A", "treatment"))]}, "pvalues": {"second": [1.2]}},
            "between 0 and 1",
        ),
        (
            {"pairs": {"second": [(("A", "control"), ("A", "treatment"))]}, "pvalues": {"second": [float("-inf")]}},
            "between 0 and 1",
        ),
    ],
)
def test_multi_feature_boxplot_validates_all_features_before_drawing(stats, message):
    data = _boxplot_data()
    fig, axs = plt.subplots(ncols=2)
    original = deepcopy(stats)
    with pytest.raises(ValueError, match=message):
        multi_feature_boxplot(
            data,
            x="phase",
            y="value",
            features=["first", "second"],
            group="feature",
            hue="condition",
            axs=list(axs),
            stats_kwargs=stats,
        )
    assert [_artist_counts(ax) for ax in axs] == [(0, 0, 0, 0, 0)] * 2
    assert fig.legends == []
    assert stats == original
    plt.close(fig)


def test_multi_feature_boxplot_invalid_statistics_do_not_leave_new_figure():
    plt.close("all")
    with pytest.raises(ValueError, match="for 'second'"):
        multi_feature_boxplot(
            _boxplot_data(),
            x="phase",
            y="value",
            features=["first", "second"],
            group="feature",
            hue="condition",
            stats_kwargs={"pairs": {"second": [("A", "Z")]}, "pvalues": {"second": [0.01]}},
        )
    assert plt.get_fignums() == []


@pytest.mark.parametrize("n_axes", [1, 3])
def test_multi_feature_boxplot_rejects_mismatching_number_of_axes(n_axes):
    fig, axs = plt.subplots(ncols=n_axes, squeeze=False)
    axs = axs.ravel().tolist()
    with pytest.raises(ValueError, match=rf"Number of axes \({n_axes}\) does not match .* \(2\)"):
        multi_feature_boxplot(
            _boxplot_data(), x="phase", y="value", features=["first", "second"], group="feature", axs=axs
        )
    assert [_artist_counts(ax) for ax in axs] == [(0, 0, 0, 0, 0)] * n_axes
    plt.close(fig)


def test_multi_feature_boxplot_rejects_invalid_axes_and_features():
    data = _boxplot_data()
    fig, ax = plt.subplots()
    for axs, message in [(ax, "list of axes"), (["not an axes"], "only contain matplotlib axes")]:
        with pytest.raises(ValueError, match=message):
            multi_feature_boxplot(data, x="phase", y="value", features=["first"], group="feature", axs=axs)
    fig2, ax2 = plt.subplots()
    with pytest.raises(ValueError, match="same figure"):
        multi_feature_boxplot(data, x="phase", y="value", features=["first", "second"], group="feature", axs=[ax, ax2])
    with pytest.raises(ValueError, match="at least one feature"):
        multi_feature_boxplot(data, x="phase", y="value", features=[], group="feature", axs=[ax])
    assert _artist_counts(ax) == _artist_counts(ax2) == (0, 0, 0, 0, 0)
    plt.close(fig)
    plt.close(fig2)


def test_multi_feature_boxplot_validates_features_and_order_before_drawing():
    data = _boxplot_data()
    fig, axs = plt.subplots(ncols=2)
    with pytest.raises(ValueError, match="Empty dataframe for 'unknown'"):
        multi_feature_boxplot(data, x="phase", y="value", features=["first", "unknown"], group="feature", axs=list(axs))
    with pytest.raises(
        ValueError, match="no entry for feature 'second'|does not contain an entry for feature 'second'"
    ):
        multi_feature_boxplot(
            data,
            x="phase",
            y="value",
            features=["first", "second"],
            group="feature",
            order={"first": ["A", "B"]},
            axs=list(axs),
        )
    assert [_artist_counts(ax) for ax in axs] == [(0, 0, 0, 0, 0)] * 2
    plt.close(fig)


def test_multi_feature_boxplot_per_feature_statistics_stay_aligned_with_axes():
    data = _boxplot_data()
    stats = {
        "pairs": {"first": [(("A", "control"), ("A", "treatment"))], "second": []},
        "pvalues": {"first": [0.0005], "second": []},
        "verbose": 0,
    }
    fig, axs = multi_feature_boxplot(
        data,
        x="phase",
        y="value",
        features=["first", "second"],
        group="feature",
        hue="condition",
        stats_kwargs=stats,
    )
    fig.canvas.draw()
    assert [[text.get_text() for text in ax.texts] for ax in axs] == [["***"], []]
    plt.close(fig)


def _prefix_data(features=("hr", "hrv")):
    n = len(features)
    return pd.DataFrame(
        {
            "feature": [f for f in features for _ in range(8)],
            "value": range(8 * n),
            "phase": (["A"] * 4 + ["B"] * 4) * n,
            "condition": ["control", "control", "treatment", "treatment"] * 2 * n,
        }
    ).set_index("feature", append=True)


_PAIR_A = (("A", "control"), ("A", "treatment"))
_PAIR_B = (("B", "control"), ("B", "treatment"))


@pytest.mark.parametrize("reverse_pvalues", [False, True])
@pytest.mark.parametrize("reverse_pairs", [False, True])
@pytest.mark.parametrize("features", [["hr", "hrv"], ["hrv", "hr"]])
def test_multi_feature_boxplot_matches_feature_keys_exactly(features, reverse_pairs, reverse_pvalues):
    pairs = {"hr": [_PAIR_A], "hrv": [_PAIR_B]}
    pvalues = {"hr": [0.0005], "hrv": [0.02]}
    if reverse_pairs:
        pairs = dict(reversed(pairs.items()))
    if reverse_pvalues:
        pvalues = dict(reversed(pvalues.items()))
    fig, axs = multi_feature_boxplot(
        _prefix_data(),
        x="phase",
        y="value",
        features=features,
        group="feature",
        hue="condition",
        stats_kwargs={"pairs": pairs, "pvalues": pvalues, "verbose": 0},
    )
    fig.canvas.draw()
    brackets = dict(zip(features, [[text.get_text() for text in ax.texts] for ax in axs], strict=True))
    assert brackets == {"hr": ["***"], "hrv": ["*"]}
    plt.close(fig)


def test_multi_feature_boxplot_keeps_prefix_feature_without_pairs_unannotated_and_ignores_extra_keys():
    stats = {
        "pairs": {"hrv": [_PAIR_B], "unplotted": [("x", "y")]},
        "pvalues": {"hrv": [0.02], "unplotted": [0.5, 0.6]},
        "verbose": 0,
    }
    original = deepcopy(stats)
    fig, axs = multi_feature_boxplot(
        _prefix_data(),
        x="phase",
        y="value",
        features=["hr", "hrv"],
        group="feature",
        hue="condition",
        stats_kwargs=stats,
    )
    fig.canvas.draw()
    assert [[text.get_text() for text in ax.texts] for ax in axs] == [[], ["*"]]
    assert stats == original
    plt.close(fig)


def test_multi_feature_boxplot_tuple_keys_group_features():
    stats = {"pairs": {("hr", "hrv"): [_PAIR_A]}, "pvalues": {("hr", "hrv"): [0.0005]}, "verbose": 0}
    fig, axs = multi_feature_boxplot(
        _prefix_data(),
        x="phase",
        y="value",
        features=["hr", "hrv"],
        group="feature",
        hue="condition",
        stats_kwargs=stats,
    )
    fig.canvas.draw()
    assert [[text.get_text() for text in ax.texts] for ax in axs] == [["***"], ["***"]]
    plt.close(fig)


@pytest.mark.parametrize(
    ("stats", "message"),
    [
        ({"pairs": {"hrv": [_PAIR_B]}, "pvalues": {"hr": [0.01]}}, "does not match the number of box pairs"),
        (
            {"pairs": {"hr": [_PAIR_A], "hrv": [_PAIR_B]}, "pvalues": {"hr": [0.01]}},
            "no entry for the box pairs stored under key 'hrv'",
        ),
        ({"pairs": {"hrv": [_PAIR_B]}}, "'pvalues' are required"),
        ({"pairs": {"hrv": [_PAIR_B]}, "pvalues": {"hrv": [np.nan]}}, "Missing"),
        ({"pairs": {"hrv": [_PAIR_B]}, "pvalues": {"hrv": [None]}}, "Missing"),
        ({"pairs": {"hrv": [_PAIR_B]}, "pvalues": {"hrv": [0.01]}, "test": "Mann-Whitney"}, "not supported"),
        ({"pairs": {"hrv": [_PAIR_B]}, "pvalues": {"hrv": [0.01]}, "perform_stat_test": True}, "not supported"),
        ({"pairs": [_PAIR_B], "pvalues": {"hrv": [0.01]}}, "must be a dict"),
        ({"pairs": {"hrv": [_PAIR_B]}, "pvalues": [0.01]}, "must be a dict"),
    ],
)
def test_multi_feature_boxplot_rejects_unusable_statistics_before_drawing(stats, message):
    fig, axs = plt.subplots(ncols=2)
    with pytest.raises(ValueError, match=message):
        multi_feature_boxplot(
            _prefix_data(),
            x="phase",
            y="value",
            features=["hr", "hrv"],
            group="feature",
            hue="condition",
            axs=list(axs),
            stats_kwargs=stats,
        )
    assert [_artist_counts(ax) for ax in axs] == [(0, 0, 0, 0, 0)] * 2
    plt.close(fig)


def test_multi_feature_boxplot_rejects_feature_without_values_before_drawing():
    data = _prefix_data()
    data.loc[data.index.get_level_values("feature") == "hrv", "value"] = np.nan
    fig, axs = plt.subplots(ncols=2)
    with pytest.raises(ValueError, match="No non-missing 'value' values for 'hrv'"):
        multi_feature_boxplot(data, x="phase", y="value", features=["hr", "hrv"], group="feature", axs=list(axs))
    assert [_artist_counts(ax) for ax in axs] == [(0, 0, 0, 0, 0)] * 2
    plt.close(fig)


def test_feature_boxplot_rejects_data_without_values_before_drawing():
    data = _boxplot_data().xs("first", level="feature", drop_level=False).assign(value=np.nan)
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="No non-missing 'value' values"):
        feature_boxplot(data, x="phase", y="value", ax=ax)
    assert _artist_counts(ax) == (0, 0, 0, 0, 0)
    plt.close(fig)


def test_multi_feature_boxplot_keeps_box_without_values_and_unobserved_combinations():
    data = _boxplot_data()
    data.loc[(data["phase"] == "B") & (data["condition"] == "treatment"), "value"] = np.nan
    fig, axs = multi_feature_boxplot(
        data,
        x="phase",
        y="value",
        features=["first", "second"],
        group="feature",
        hue="condition",
        hue_order=["control", "treatment", "unused"],
    )
    fig.canvas.draw()
    assert all(ax.patches for ax in axs)
    plt.close(fig)


def test_multi_feature_boxplot_rejects_duplicate_axes():
    fig, axs = plt.subplots(ncols=2)
    with pytest.raises(ValueError, match="more than once"):
        multi_feature_boxplot(
            _boxplot_data(), x="phase", y="value", features=["first", "second"], group="feature", axs=[axs[0], axs[0]]
        )
    assert [_artist_counts(ax) for ax in axs] == [(0, 0, 0, 0, 0)] * 2
    plt.close(fig)


def test_multi_feature_boxplot_rejects_axes_of_subfigures_and_different_figures():
    fig = plt.figure()
    axs = [sub.subplots() for sub in fig.subfigures(1, 2)]
    with pytest.raises(ValueError, match="subfigure"):
        multi_feature_boxplot(
            _boxplot_data(), x="phase", y="value", features=["first", "second"], group="feature", axs=axs
        )
    assert [_artist_counts(ax) for ax in axs] == [(0, 0, 0, 0, 0)] * 2
    plt.close(fig)

    fig1, ax1 = plt.subplots()
    fig2, ax2 = plt.subplots()
    with pytest.raises(ValueError, match="same figure"):
        multi_feature_boxplot(
            _boxplot_data(), x="phase", y="value", features=["first", "second"], group="feature", axs=[ax1, ax2]
        )
    plt.close(fig1)
    plt.close(fig2)


def test_multi_feature_boxplot_accepts_empty_lists_from_stats_pipeline_without_brackets():
    fig, axs = multi_feature_boxplot(
        _prefix_data(),
        x="phase",
        y="value",
        features=["hr", "hrv"],
        group="feature",
        hue="condition",
        stats_kwargs={"pairs": [], "pvalues": []},
    )
    fig.canvas.draw()
    assert [[text.get_text() for text in ax.texts] for ax in axs] == [[], []]
    plt.close(fig)
