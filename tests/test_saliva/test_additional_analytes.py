"""Support of CRP, progesterone, and estradiol next to the established saliva analytes (#38)."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from biopsykit.protocols import CAR, BaseProtocol
from biopsykit.protocols.plotting import saliva_feature_boxplot, saliva_multi_feature_boxplot, saliva_plot
from biopsykit.saliva import auc, max_increase, mean_se, slope, standard_features
from biopsykit.saliva.utils import (
    extract_saliva_columns,
    get_saliva_column_suggestions,
    saliva_feature_wide_to_long,
)

ANALYTES = {"crp": "CRP", "progesterone": "Progesterone", "estradiol": "Estradiol"}
SAMPLES = ["S1", "S2", "S10"]
TIMES = [0, 10, 30]


def _medians(ax):
    """Return the medians of the drawn boxes from left to right."""
    lines = [line for line in ax.lines if len(line.get_ydata()) == 2 and line.get_ydata()[0] == line.get_ydata()[1]]
    # the median line is as wide as the box, the whisker caps are narrower
    widths = [np.ptp(line.get_xdata()) for line in lines]
    medians = [line for line, width in zip(lines, widths, strict=True) if np.isclose(width, max(widths))]
    return [float(line.get_ydata()[0]) for line in sorted(medians, key=lambda line: np.mean(line.get_xdata()))]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _ticks_with_medians(ax):
    """Return each x tick label with the medians of the boxes drawn at this tick (from left to right)."""
    lines = [line for line in ax.lines if len(line.get_ydata()) == 2 and line.get_ydata()[0] == line.get_ydata()[1]]
    width = max(np.ptp(line.get_xdata()) for line in lines)
    boxes = sorted(
        (float(np.mean(line.get_xdata())), float(line.get_ydata()[0]))
        for line in lines
        if np.isclose(np.ptp(line.get_xdata()), width)
    )
    return [
        (label.get_text(), [median for x, median in boxes if abs(x - tick) < 0.5])
        for tick, label in zip(ax.get_xticks(), ax.get_xticklabels(), strict=True)
    ]


def _data(analyte, values=(1.0, 2.0, 3.0, 2.0, 4.0, 6.0)):
    index = pd.MultiIndex.from_product([["Vp01", "Vp02"], SAMPLES], names=["participant", "sample"])
    return pd.DataFrame({analyte: list(values), "time": TIMES * 2}, index=index)


def _features_long(analyte):
    data = pd.concat([_data(analyte)] * 2, keys=["A", "B"], names=["condition"])
    features = standard_features(data, analyte)
    return saliva_feature_wide_to_long(features, analyte)


@pytest.mark.parametrize(
    ("analyte", "columns", "pattern", "expected"),
    [
        ("crp", ["CRP1", "CRP2", "CRP10"], r"^CRP(\d+)$", None),
        ("crp", ["hs-CRP_1", "hs-CRP_10"], r"^hs\-CRP_(\d+)$", None),
        ("crp", ["C_reactive_protein_1"], r"^C_reactive_protein_(\d+)$", None),
        ("crp", ["crp_S1", "CRPS1", "CRPS_score1", "scrpt1", "CRP_AUC1"], r"^crp_S(\d+)$", ["crp_S1"]),
        ("progesterone", ["progesteroneS1", "progesteroneS10"], r"^progesteroneS(\d+)$", None),
        (
            "progesterone",
            ["Progesterone_1", "17-OH-progesterone_1", "17hydroxyprogesterone_1", "17_hydroxy_progesterone_1"],
            r"^Progesterone_(\d+)$",
            ["Progesterone_1"],
        ),
        (
            "estradiol",
            ["estradiol_1", "ethinylestradiol_1", "ethinyl-estradiol_1"],
            r"^estradiol_(\d+)$",
            ["estradiol_1"],
        ),
        ("estradiol", ["Oestradiol 1", "Oestradiol 12"], r"^Oestradiol\ (\d+)$", None),
        ("estradiol", ["17-Beta-Estradiol_1", "17-Beta-Estradiol_2"], r"^17\-Beta\-Estradiol_(\d+)$", None),
    ],
)
def test_column_suggestions(analyte, columns, pattern, expected):
    data = pd.DataFrame(columns=columns)
    assert get_saliva_column_suggestions(data, analyte) == [pattern]
    assert list(extract_saliva_columns(data, analyte).columns) == (expected or columns)


@pytest.mark.parametrize(
    ("analyte", "column"),
    [("estradiol", "17-beta-estradiol"), ("progesterone", "P4_1"), ("estradiol", "E2_1"), ("crp", "description1")],
)
def test_no_column_suggestion(analyte, column):
    assert get_saliva_column_suggestions(pd.DataFrame(columns=[column]), analyte) == []


def test_mixed_columns_are_separated_and_keep_values():
    data = pd.DataFrame(
        [[1.0, np.nan, 3.0, 4.0, 5.0]],
        columns=["crp10", "estradiol1", "progesterone1", "crp2", "cortisol1"],
    )
    result = extract_saliva_columns(data, ["crp", "estradiol", "progesterone", "cortisol"])
    assert list(result) == ["crp", "estradiol", "progesterone", "cortisol"]
    for analyte, frame in result.items():
        expected = [col for col in data.columns if col.startswith(analyte)]
        pd.testing.assert_frame_equal(frame, data[expected])


@pytest.mark.parametrize("analyte", ANALYTES)
def test_features_match_cortisol(analyte):
    values = (1.0, np.nan, 3.0, 2.0, 4.0, 6.0)
    for function, kwargs in [
        (auc, {}),
        (max_increase, {}),
        (slope, {"sample_idx": (0, 2)}),
        (standard_features, {}),
        (mean_se, {}),
    ]:
        result = function(_data(analyte, values), saliva_type=analyte, **kwargs)
        reference = function(_data("cortisol", values), saliva_type="cortisol", **kwargs)
        np.testing.assert_allclose(result.to_numpy(dtype=float), reference.to_numpy(dtype=float))
        pd.testing.assert_index_equal(result.index, reference.index)


@pytest.mark.parametrize("analyte", ANALYTES)
def test_saliva_plot_data_and_labels(analyte):
    _, ax = saliva_plot(_data(analyte), saliva_type=analyte)
    assert ax.get_ylabel() == ANALYTES[analyte]
    line = next(line for line in ax.lines if len(line.get_xdata()) == 3)
    np.testing.assert_allclose(line.get_xdata(), TIMES)
    np.testing.assert_allclose(line.get_ydata(), [1.5, 3.0, 4.5])

    _, ax = saliva_plot(_data(analyte), saliva_type=analyte, ylabel=f"{analyte} [custom]")
    assert ax.get_ylabel() == f"{analyte} [custom]"


@pytest.mark.parametrize("groups", [False, True])
def test_protocol_plot_combined_legend(groups):
    data = {"crp": _data("crp"), "estradiol": _data("estradiol")}
    if groups:
        data = {k: pd.concat([v, v], keys=["A", "B"], names=["condition"]) for k, v in data.items()}
        data = {k: v.rename(index={"Vp01": "Vp03", "Vp02": "Vp04"}, level=1) for k, v in data.items()}
    protocol = BaseProtocol("test")
    protocol.add_saliva_data(data, sample_times=TIMES)
    fig, ax = protocol.saliva_plot(["crp", "estradiol"])
    texts = [text.get_text() for text in fig.legends[0].get_texts()]
    assert texts == (["CRP: A - B", "Estradiol: A - B"] if groups else ["CRP", "Estradiol"])
    assert [a.get_ylabel() for a in fig.axes] == ["CRP", "Estradiol"]
    assert len(ax.figure.axes) == 2


@pytest.mark.parametrize("analyte", ANALYTES)
def test_car_plot_labels(analyte):
    car = CAR()
    car.add_saliva_data(_data(analyte), analyte, TIMES)
    _, ax = car.car_saliva_plot(analyte)
    assert ax.get_ylabel() == ANALYTES[analyte]
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [1.5, 3.0, 4.5])
    plt.close("all")

    _, ax = car.car_saliva_plot(analyte, ylabel="custom")
    assert ax.get_ylabel() == "custom"
    plt.close("all")

    car = CAR(car_saliva_plot_params={"ylabel": "configured"})
    car.add_saliva_data(_data(analyte), analyte, TIMES)
    assert car.car_saliva_plot(analyte)[1].get_ylabel() == "configured"


def test_car_plot_keeps_cortisol_label():
    car = CAR()
    car.add_saliva_data(_data("cortisol"), "cortisol", TIMES)
    assert car.car_saliva_plot()[1].get_ylabel() == "Cortisol [nmol/l]"


@pytest.mark.parametrize("analyte", ANALYTES)
def test_feature_boxplot_labels(analyte):
    name = ANALYTES[analyte]
    data = _features_long(analyte)

    _, ax = saliva_feature_boxplot(data, x="condition", saliva_type=analyte, feature="mean")
    assert ax.get_ylabel() == name
    # only the participant means (2 and 4) are plotted, not all features
    assert _medians(ax) == [3.0, 3.0]
    plt.close("all")
    prefiltered = data.xs("mean", level="saliva_feature", drop_level=False)
    for frame in [prefiltered, prefiltered.droplevel("saliva_feature")]:
        _, ax = saliva_feature_boxplot(frame, x="condition", saliva_type=analyte, feature="mean")
        assert _medians(ax) == [3.0, 3.0]
        plt.close("all")
    with pytest.raises(ValueError, match="not in 'data'"):
        saliva_feature_boxplot(data, x="condition", saliva_type=analyte, feature="auc_g")
    _, ax = saliva_feature_boxplot(data, x="condition", saliva_type=analyte, feature="mean", ylabel="custom")
    assert ax.get_ylabel() == "custom"

    features = {"mean": "mean", "shape": ["skew", "kurtosis"]}
    xticklabels = {"mean": ["m"], "shape": ["s", "k"]}
    _, axs = saliva_multi_feature_boxplot(data, analyte, features, hue="condition", xticklabels=xticklabels)
    assert [ax.get_ylabel() for ax in axs] == [name, name]


@pytest.mark.parametrize("analyte", ANALYTES)
def test_multi_feature_boxplot_auc_and_slope_labels(analyte):
    data = _data(analyte)
    data = pd.concat([data, data], keys=["A", "B"], names=["condition"])
    features = auc(data, saliva_type=analyte).join(slope(data, saliva_type=analyte, sample_idx=(0, 2)))
    long = saliva_feature_wide_to_long(features, analyte)
    _, axs = saliva_multi_feature_boxplot(
        long, analyte, {"auc": ["auc_g", "auc_i"], "slope": "slopeS1S10"}, hue="condition"
    )
    assert [ax.get_ylabel() for ax in axs] == [f"{ANALYTES[analyte]} AUC", f"{ANALYTES[analyte]} Change"]
    assert len(axs[1].patches) > 0


def test_feature_boxplot_several_features_order():
    data = _features_long("estradiol")
    _, ax = saliva_feature_boxplot(
        data, x="saliva_feature", hue="condition", saliva_type="estradiol", feature=["std", "mean"]
    )
    assert [t.get_text() for t in ax.get_xticklabels()] == [r"$\sigma(c)$", r"$\mu(c)$"]
    assert ax.get_ylabel() == "Estradiol"
    medians = _medians(ax)
    np.testing.assert_allclose([medians[0], medians[-1]], [1.5, 3.0])


def test_multi_feature_boxplot_labels_follow_the_features():
    data = _data("crp")
    data = pd.concat([data, data], keys=["A", "B"], names=["condition"])
    features = auc(data, saliva_type="crp").join(slope(data, saliva_type="crp", sample_idx=(0, 2)))
    long = saliva_feature_wide_to_long(features, "crp")
    groups = {"auc_and_slope": ["auc_g", "slopeS1S10"], "increment": "auc_i"}
    _, axs = saliva_multi_feature_boxplot(long, "crp", groups, hue="condition")
    assert [ax.get_ylabel() for ax in axs] == ["CRP", "CRP AUC"]
    plt.close("all")
    ylabels = {"auc_and_slope": "mixed", "increment": "custom"}
    _, axs = saliva_multi_feature_boxplot(long, "crp", groups, hue="condition", ylabels=ylabels)
    assert [ax.get_ylabel() for ax in axs] == ["mixed", "custom"]


def test_two_analyte_plot_keeps_each_series_on_its_axis():
    crp = (10.0, 20.0, 30.0, 20.0, 40.0, 60.0)
    data = {"estradiol": _data("estradiol"), "crp": _data("crp", crp)}
    ylabel = {"estradiol": "Estradiol [pg/ml]", "crp": "CRP [mg/l]"}
    fig, _ = saliva_plot(data, sample_times=dict.fromkeys(data, TIMES), ylabel=ylabel)
    assert [ax.get_ylabel() for ax in fig.axes] == ["Estradiol [pg/ml]", "CRP [mg/l]"]
    for ax, expected in zip(fig.axes, [[1.5, 3.0, 4.5], [15.0, 30.0, 45.0]], strict=True):
        assert len(ax.containers) == 1
        line = ax.containers[0][0]
        np.testing.assert_allclose(line.get_xdata(), TIMES)
        np.testing.assert_allclose(line.get_ydata(), expected)


@pytest.mark.parametrize(
    ("analyte", "column"),
    [
        ("progesterone", "17(OH)-progesterone_1"),
        ("progesterone", "17\u2011OH\u2011progesterone_1"),
        ("progesterone", "17-OH-progesterone_1"),
        ("progesterone", "17\u03b1-hydroxy-progesterone_1"),
        ("progesterone", "medroxy progesterone acetate 1"),
        ("estradiol", "ethinyl-17-beta-estradiol_1"),
        ("estradiol", "ethinyl\u2011estradiol_1"),
        ("estradiol", "17-alpha-estradiol"),
        ("estradiol", "17-alpha-estradiol_S1"),
        ("estradiol", "17\u03b1-estradiol_S1"),
        ("estradiol", "17a-estradiol_1"),
        ("estradiol", "estradiol_valerate_1"),
        ("estradiol", "estradiol_progesterone_ratio_1"),
        ("progesterone", "estradiol_progesterone_ratio_1"),
        ("estradiol", "estradiol/progesterone 1"),
        ("crp", "CRP_albumin_ratio_1"),
        ("crp", "CRP ratio 1"),
        ("crp", "delta_CRP_1"),
        ("crp", "\u0394CRP_1"),
        ("progesterone", "progesterone_change_1"),
        ("estradiol", "mean_estradiol_1"),
        ("estradiol", "estradiol_%_1"),
    ],
)
def test_derived_values_and_other_compounds_are_not_inferred(analyte, column):
    data = pd.DataFrame(columns=[column, f"{column}0"])
    assert get_saliva_column_suggestions(data, analyte) == []
    with pytest.raises(ValueError, match="No saliva columns"):
        extract_saliva_columns(data, analyte)
    assert list(extract_saliva_columns(data, analyte, col_pattern=".").columns) == list(data.columns)


@pytest.mark.parametrize(
    ("analyte", "template"),
    [
        ("estradiol", "17\u2011beta\u2011estradiol_{}"),
        ("estradiol", "17\u2013\u03b2\u2013Estradiol_{}"),
        ("estradiol", "17\u00df-estradiol_S{}"),
        ("estradiol", "17(beta)-estradiol_{}"),
        ("estradiol", "estradiol-17-beta_{}"),
        ("estradiol", "Estradiol 17\u03b2 T1 S{}"),
        ("estradiol", "estradiol_concentration_{}"),
        ("estradiol", "{}_estradiol"),
        ("progesterone", "day1_progesterone (ng/ml) {}"),
        ("crp", "hs\u2011CRP_{}"),
        ("crp", "C\u2010reactive protein {}"),
    ],
)
def test_separator_variants_and_sample_naming(analyte, template):
    columns = [template.format(i) for i in (1, 10, 17)]
    data = pd.DataFrame([[1.0, 2.0, 3.0]], columns=columns)
    assert len(get_saliva_column_suggestions(data, analyte)) == 1
    assert list(extract_saliva_columns(data, analyte).columns) == columns


def test_non_string_column_labels_are_ignored():
    data = pd.DataFrame(columns=["estradiol_S1", 1, "estradiol_S2", ("a", 2)])
    assert list(extract_saliva_columns(data, "estradiol").columns) == ["estradiol_S1", "estradiol_S2"]


@pytest.mark.parametrize("saliva_types", [["crp", "cortisol"], ["cortisol", "crp"]])
def test_inferred_columns_must_be_disjoint(saliva_types):
    # "_c_" is a cortisol spelling, so these columns match both analytes
    columns = ["hs_c_reactive_protein_1", "hs_c_reactive_protein_10"]
    data = pd.DataFrame([[9.0, 51.0]], columns=columns)
    with pytest.raises(ValueError, match="selected for both"):
        extract_saliva_columns(data, saliva_types)
    # one explicit pattern does not allow to infer the other analyte from the same columns
    with pytest.raises(ValueError, match="selected for both"):
        extract_saliva_columns(data, saliva_types, col_pattern=[r"^hs_c_reactive_protein_(\d+)$", None])
    # explicit selections are used as given
    result = extract_saliva_columns(data, saliva_types, col_pattern=["protein", "protein"])
    assert [list(frame.columns) for frame in result.values()] == [columns, columns]


MEAN, STD = r"$\mu(c)$", r"$\sigma(c)$"


def _features_long_two_conditions(analyte="estradiol"):
    """Participant means 2 and 4, std 1 and 2 in condition A; ten times as much in condition B."""
    values = np.array([1.0, 2.0, 3.0, 2.0, 4.0, 6.0])
    data = pd.concat([_data(analyte, values), _data(analyte, 10 * values)], keys=["A", "B"], names=["condition"])
    return saliva_feature_wide_to_long(standard_features(data, saliva_type=analyte), analyte)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, [(STD, [1.5, 15.0]), (MEAN, [3.0, 30.0])]),
        ({"order": None}, [(STD, [1.5, 15.0]), (MEAN, [3.0, 30.0])]),
        ({"order": ["mean", "std"]}, [(MEAN, [3.0, 30.0]), (STD, [1.5, 15.0])]),
        ({"order": ["std"]}, [(STD, [1.5, 15.0])]),
        ({"order": None, "xticklabels": None, "ylabel": None}, [(STD, [1.5, 15.0]), (MEAN, [3.0, 30.0])]),
        ({"order": ["mean", "std"], "xticklabels": ["m", "s"]}, [("m", [3.0, 30.0]), ("s", [1.5, 15.0])]),
    ],
)
def test_feature_boxplot_tick_labels_follow_the_order(kwargs, expected):
    _, ax = saliva_feature_boxplot(
        _features_long_two_conditions(),
        x="saliva_feature",
        hue="condition",
        saliva_type="estradiol",
        feature=["std", "mean"],
        **kwargs,
    )
    assert _ticks_with_medians(ax) == expected
    assert ax.get_ylabel() == "Estradiol"


@pytest.mark.parametrize(
    ("hue", "feature", "expected"),
    [
        ("participant", "mean", [("A", [2.0, 4.0]), ("B", [20.0, 40.0])]),
        ("saliva_feature", ["std", "mean"], [("A", [3.0, 1.5]), ("B", [30.0, 15.0])]),
    ],
)
def test_feature_boxplot_keeps_category_ticks(hue, feature, expected):
    _, ax = saliva_feature_boxplot(
        _features_long_two_conditions(), x="condition", hue=hue, saliva_type="estradiol", feature=feature
    )
    ticks = _ticks_with_medians(ax)
    if hue == "saliva_feature":
        # hue boxes are drawn in data order
        ticks = [(label, sorted(medians, reverse=True)) for label, medians in ticks]
    assert ticks == expected


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, [(STD, [1.5, 15.0]), (MEAN, [3.0, 30.0])]),
        ({"order": None, "xticklabels": None, "ylabels": None}, [(STD, [1.5, 15.0]), (MEAN, [3.0, 30.0])]),
        ({"order": {"g": ["mean", "std"]}}, [(MEAN, [3.0, 30.0]), (STD, [1.5, 15.0])]),
        ({"order": {"g": None}}, [(STD, [1.5, 15.0]), (MEAN, [3.0, 30.0])]),
        ({"order": ["std"]}, [(STD, [1.5, 15.0])]),
        ({"xticklabels": {"g": ["s", "m"]}}, [("s", [1.5, 15.0]), ("m", [3.0, 30.0])]),
    ],
)
def test_multi_feature_boxplot_tick_labels_follow_the_order(kwargs, expected):
    _, axs = saliva_multi_feature_boxplot(
        _features_long_two_conditions(), "estradiol", {"g": ["std", "mean"]}, hue="condition", **kwargs
    )
    assert _ticks_with_medians(axs[0]) == expected


@pytest.mark.parametrize("xlabels", [None, {"mean": "Group"}])
def test_multi_feature_boxplot_keeps_category_ticks(xlabels):
    _, axs = saliva_multi_feature_boxplot(
        _features_long_two_conditions(),
        "estradiol",
        ["mean"],
        x="condition",
        hue="participant",
        xlabels=xlabels,
    )
    assert _ticks_with_medians(axs[0]) == [("A", [2.0, 4.0]), ("B", [20.0, 40.0])]
    assert axs[0].get_xlabel() == ("Group" if xlabels else "condition")


@pytest.mark.parametrize(
    ("feature", "tick", "ylabel"),
    [
        ("max_inc_percent", "max_inc_percent", "CRP Max. Increase [%]"),
        ("argmax", r"$argmax(c)$", "CRP Index of Maximum"),
    ],
)
def test_feature_boxplot_quantity_labels(feature, tick, ylabel):
    data = _data("crp")
    data = pd.concat([data, data], keys=["A", "B"], names=["condition"])
    if feature == "argmax":
        features = standard_features(data, saliva_type="crp")
    else:
        features = max_increase(data, saliva_type="crp", percent=True)
    long = saliva_feature_wide_to_long(features, "crp")
    expected = [(tick, [2.0, 2.0] if feature == "argmax" else [200.0, 200.0])]

    _, ax = saliva_feature_boxplot(long, x="saliva_feature", hue="condition", saliva_type="crp", feature=feature)
    assert _ticks_with_medians(ax) == expected
    assert ax.get_ylabel() == ylabel
    _, axs = saliva_multi_feature_boxplot(long, "crp", [feature], hue="condition")
    assert _ticks_with_medians(axs[0]) == expected
    assert axs[0].get_ylabel() == ylabel


@pytest.mark.parametrize("col_pattern", [None, [r"(cort|amy)", None]])
def test_established_saliva_types_may_share_columns(col_pattern):
    if col_pattern is None:
        data = pd.DataFrame(columns=["cortisol_amylase_1", "cortisol_amylase_2"])
        expected = [list(data.columns), list(data.columns)]
    else:
        data = pd.DataFrame(columns=["cort_1", "amy_1", "amy_2"])
        expected = [["cort_1", "amy_1", "amy_2"], ["amy_1", "amy_2"]]
    result = extract_saliva_columns(data, ["cortisol", "amylase"], col_pattern=col_pattern)
    assert [list(frame.columns) for frame in result.values()] == expected


def test_mixed_selection_ignores_non_string_labels():
    data = pd.DataFrame(columns=["estradiol_1", "cortisol_1", 3])
    saliva_types = ["estradiol", "cortisol"]
    result = extract_saliva_columns(data, saliva_types)
    assert [list(frame.columns) for frame in result.values()] == [["estradiol_1"], ["cortisol_1"]]
    assert get_saliva_column_suggestions(data, saliva_types) == {
        "estradiol": [r"^estradiol_(\d+)$"],
        "cortisol": [r"^cortisol_(\d+)$"],
    }
    # explicit patterns still see all columns
    result = extract_saliva_columns(data, saliva_types, col_pattern=["^3$", None])
    assert list(result["estradiol"].columns) == [3]
