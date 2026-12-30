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


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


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
    plt.close("all")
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
