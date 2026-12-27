"""Raw lineplot aggregation of Decimal and numeric categorical y values (aggregated by value, like floats)."""

from decimal import Decimal

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from biopsykit.plotting import lineplot

PHASES = ["B", "B", "A", "A", "C", "C", "C"]
FLOATS = [18.0, 22.5, 9.0, 11.0, 1.5, 2.5, 5.0]


def _coordinates(ax, container=0):
    line, (lower, upper), _ = ax.containers[container].lines
    return line.get_xdata(), line.get_ydata(orig=False), lower.get_ydata(orig=False), upper.get_ydata(orig=False)


def _decimal(values):
    return pd.Series([Decimal(str(v)) for v in values], dtype=object)


def _numeric_categorical(values, categories):
    return pd.Categorical(values, categories=categories)


def _raw_variants():
    return {
        "decimal": _decimal(FLOATS),
        "numeric-categorical-sorted": pd.Categorical(FLOATS),
        "numeric-categorical-reversed": _numeric_categorical(FLOATS, sorted(set(FLOATS), reverse=True)),
        "numeric-categorical-unused": _numeric_categorical(FLOATS, sorted({*FLOATS, 100.0, -3.0})),
        "ordered-categorical": pd.Categorical(FLOATS, categories=sorted(set(FLOATS), reverse=True), ordered=True),
        "int-categorical": pd.Categorical([int(v * 2) for v in FLOATS]),
        "decimal-categorical": pd.Categorical(_decimal(FLOATS)),
        "python-floats-object": pd.Series(FLOATS, dtype=object),
    }


@pytest.mark.parametrize("variant", list(_raw_variants()))
def test_raw_values_match_float_coordinates(variant):
    values = _raw_variants()[variant]
    data = pd.DataFrame({"phase": PHASES, "value": values})
    original = data.copy(deep=True)
    reference_values = FLOATS if variant != "int-categorical" else [int(v * 2) for v in FLOATS]
    reference = pd.DataFrame({"phase": PHASES, "value": np.asarray(reference_values, dtype=float)})
    fig, ax = lineplot(data, x="phase", y="value")
    fig_ref, ax_ref = lineplot(reference, x="phase", y="value")
    for actual, expected in zip(_coordinates(ax), _coordinates(ax_ref)):
        np.testing.assert_array_equal(actual, expected)
    pd.testing.assert_frame_equal(data, original)
    plt.close(fig)
    plt.close(fig_ref)


def test_decimal_mean_and_se_are_pinned():
    data = pd.DataFrame({"phase": ["A", "A", "B", "B"], "value": _decimal([9, 11, 18, 22])})
    fig, ax = lineplot(data, x="phase", y="value")
    _, mean, lower, upper = _coordinates(ax)
    np.testing.assert_allclose(mean, [10.0, 20.0])
    np.testing.assert_allclose(mean - lower, [1.0, 2.0])
    np.testing.assert_allclose(upper - mean, [1.0, 2.0])
    plt.close(fig)


def test_numeric_categorical_uses_values_not_codes():
    # Codes are 0 for 30, 1 for 20, 2 for 10; aggregating codes would give the means 0.5 and 1.5.
    data = pd.DataFrame(
        {"phase": ["A", "A", "B", "B"], "value": pd.Categorical([30, 20, 20, 10], categories=[30, 20, 10])}
    )
    fig, ax = lineplot(data, x="phase", y="value")
    _, mean, lower, upper = _coordinates(ax)
    np.testing.assert_allclose(mean, [25.0, 15.0])
    np.testing.assert_allclose(upper - mean, [5.0, 5.0])
    np.testing.assert_allclose(mean - lower, [5.0, 5.0])
    plt.close(fig)


@pytest.mark.parametrize("kind", ["decimal", "categorical"])
def test_missing_values_propagate_like_floats(kind):
    floats = [9.0, np.nan, 18.0, 22.0, np.nan, np.nan]
    phases = ["A", "A", "B", "B", "C", "C"]
    if kind == "decimal":
        values = pd.Series([Decimal("9"), Decimal("NaN"), Decimal("18"), Decimal("22"), None, pd.NA], dtype=object)
    else:
        values = pd.Categorical([9, None, 18, 22, None, None])
    fig, ax = lineplot(pd.DataFrame({"phase": phases, "value": values}), x="phase", y="value")
    fig_ref, ax_ref = lineplot(pd.DataFrame({"phase": phases, "value": floats}), x="phase", y="value")
    for actual, expected in zip(_coordinates(ax), _coordinates(ax_ref)):
        np.testing.assert_array_equal(actual, expected)
    _, mean, _, _ = _coordinates(ax)
    np.testing.assert_allclose(mean, [9.0, 20.0, np.nan])
    plt.close(fig)
    plt.close(fig_ref)


@pytest.mark.parametrize("kind", ["decimal", "categorical"])
def test_hue_order_and_x_alignment_are_preserved(kind):
    floats = [1.0, 3.0, 5.0, 9.0, 10.0, 30.0, 50.0, 70.0]
    data = pd.DataFrame(
        {
            "phase": ["A", "A", "B", "B", "A", "A", "B", "B"],
            "group": ["p"] * 4 + ["q"] * 4,
            "value": _decimal(floats) if kind == "decimal" else pd.Categorical(floats),
        }
    )
    reference = data.assign(value=floats)
    kwargs = {"x": "phase", "y": "value", "hue": "group", "hue_order": ["q", "p"], "order": ["B", "A"]}
    fig, ax = lineplot(data, **kwargs)
    fig_ref, ax_ref = lineplot(reference, **kwargs)
    assert [c.get_label() for c in ax.containers] == ["q", "p"]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["B", "A"]
    for i in range(2):
        for actual, expected in zip(_coordinates(ax, i), _coordinates(ax_ref, i)):
            np.testing.assert_array_equal(actual, expected)
    np.testing.assert_allclose(_coordinates(ax, 0)[1], [60.0, 20.0])
    np.testing.assert_allclose(_coordinates(ax, 1)[1], [7.0, 2.0])
    plt.close(fig)
    plt.close(fig_ref)


def test_numeric_x_axis_is_unchanged_with_decimal_y():
    data = pd.DataFrame({"time": [10, 10, 20, 20], "value": _decimal([1, 3, 5, 9])})
    fig, ax = lineplot(data, x="time", y="value")
    x, mean, _, _ = _coordinates(ax)
    np.testing.assert_allclose(x, [10, 20])
    np.testing.assert_allclose(mean, [2.0, 7.0])
    plt.close(fig)


@pytest.mark.parametrize(
    "mean",
    [_decimal([10, 20]), pd.Categorical([10, 20]), pd.Series([10, 20], dtype=object), pd.Series([10.0, 20.0])],
    ids=["decimal", "categorical", "object", "float"],
)
def test_preaggregated_paths_are_unchanged(mean):
    data = pd.DataFrame({"phase": ["A", "B"], "mean": mean, "se": pd.Series([1.0, 2.0])})
    original = data.copy(deep=True)
    fig, ax = lineplot(data, x="phase", y="mean")
    _, line, lower, upper = _coordinates(ax)
    np.testing.assert_allclose(line, [10.0, 20.0])
    np.testing.assert_allclose(upper - line, [1.0, 2.0])
    np.testing.assert_allclose(line - lower, [1.0, 2.0])
    pd.testing.assert_frame_equal(data, original)
    plt.close(fig)


@pytest.mark.parametrize(
    "values",
    [
        pd.Series([1.0, 2.0, 3.0, 4.0], dtype="Float64"),
        pd.Series([1, 2, 3, 4], dtype="Int64"),
        pd.Series([1, 2, 3, 4], dtype="int8"),
        pd.Series([1.0, 2.0, 3.0, 4.0], dtype="float32"),
    ],
)
def test_existing_numeric_dtypes_are_not_converted(values):
    data = pd.DataFrame({"phase": ["A", "A", "B", "B"], "value": values})
    fig, ax = lineplot(data, x="phase", y="value")
    _, mean, _, _ = _coordinates(ax)
    np.testing.assert_allclose(mean, [1.5, 3.5])
    plt.close(fig)


@pytest.mark.parametrize(
    ("values", "error", "match"),
    [
        (pd.Series([9, "x", 18, 22], dtype=object), TypeError, "'value'.*str"),
        (pd.Series(["9", "11", "18", "22"], dtype=object), TypeError, "'value'.*str"),
        (pd.Categorical(["a", "b", "a", "b"]), TypeError, "'value'.*str"),
        (pd.Categorical([9, "x", 18, 22]), TypeError, "'value'.*str"),
        (pd.Series([9, 1j, 18, 22], dtype=object), TypeError, "'value'.*complex"),
        (pd.Series([9, [1], 18, 22], dtype=object), TypeError, "'value'.*list"),
        (pd.Categorical([1 + 2j, 3 + 0j, 5 + 1j, 7 + 0j]), TypeError, "'value'.*categorical.*complex"),
        (pd.Categorical([True, False, True, True]), TypeError, "'value'.*categorical.*bool"),
        (pd.Categorical(pd.Series([True, False, True, True], dtype=object)), TypeError, "'value'.*bool"),
        (pd.Series([9, 11, 18, 10**400], dtype=object), ValueError, "'value'.*too large"),
        (_decimal([9, 11, 18, 22]).where([True, False, True, True], Decimal("Infinity")), ValueError, "infinite"),
        (_decimal([9, 11, 18, 22]).where([True, False, True, True], Decimal("-Infinity")), ValueError, "infinite"),
        (_decimal([9, 11, 18, 22]).where([True, False, True, True], Decimal("1e400")), ValueError, "too large"),
        (
            pd.Categorical(_decimal([9, 11, 18, 22]).where([True, False, True, True], Decimal("Infinity"))),
            ValueError,
            "infinite",
        ),
    ],
    ids=[
        "mixed-str",
        "numeric-strings",
        "str-categorical",
        "mixed-categorical",
        "complex",
        "list",
        "complex-categorical",
        "bool-categorical",
        "bool-object-categorical",
        "huge-int",
        "decimal-inf",
        "decimal-neg-inf",
        "decimal-overflow",
        "categorical-decimal-inf",
    ],
)
def test_invalid_raw_values_raise_before_creating_figure(values, error, match):
    data = pd.DataFrame({"phase": ["A", "A", "B", "B"], "value": values})
    figures_before = plt.get_fignums()
    with pytest.raises(error, match=match):
        lineplot(data, x="phase", y="value")
    assert plt.get_fignums() == figures_before


def test_no_observation_is_dropped_silently():
    # A mean over a different number of observations than supplied would change the SE.
    data = pd.DataFrame({"phase": ["A"] * 5, "value": _decimal([1, 2, 3, 4, 5])})
    fig, ax = lineplot(data, x="phase", y="value")
    _, mean, lower, upper = _coordinates(ax)
    np.testing.assert_allclose(mean, [3.0])
    np.testing.assert_allclose(upper - mean, [np.sqrt(2.5) / np.sqrt(5)])
    plt.close(fig)


def test_object_floats_equal_float64_input_where_main_differed():
    # Object columns used to be aggregated by pandas' object path; they now equal float64 input exactly.
    # On origin/main e16af60 the mean of phase A of this data was 15.263139659940608 (float64: ...594 with pandas 2).
    rng = np.random.default_rng(0)
    values = rng.normal(size=1000) * 1e3
    phases = np.repeat(list("ABCDE"), 200)
    as_float = pd.DataFrame({"phase": phases, "value": values})
    as_object = as_float.assign(value=pd.Series(values.tolist(), dtype=object))
    fig, ax = lineplot(as_object, x="phase", y="value")
    fig_ref, ax_ref = lineplot(as_float, x="phase", y="value")
    for actual, expected in zip(_coordinates(ax), _coordinates(ax_ref)):
        np.testing.assert_array_equal(actual, expected)
    assert _coordinates(ax)[1][0] == as_float.groupby("phase")["value"].mean()["A"]
    plt.close(fig)
    plt.close(fig_ref)


@pytest.mark.parametrize("value", [10**400, Decimal("1e400"), Decimal("9" * 400)])
def test_overflow_error_message_is_short(value):
    data = pd.DataFrame({"phase": ["A", "A", "B", "B"], "value": pd.Series([9, 11, 18, value], dtype=object)})
    with pytest.raises(ValueError, match="too large for a float") as excinfo:
        lineplot(data, x="phase", y="value")
    assert len(str(excinfo.value)) < 120
