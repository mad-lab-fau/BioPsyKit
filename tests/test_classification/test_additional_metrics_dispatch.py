"""Both entry points for additional metrics share one metric lookup and one fold aggregation (#112)."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, matthews_corrcoef, precision_score, recall_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from biopsykit.classification.metrics import compute_additional_metrics
from biopsykit.classification.metrics._metrics import _numeric_fold_labels
from biopsykit.classification.model_selection import SklearnPipelinePermuter

INDEX_NAMES = ["pipeline_scale", "pipeline_clf"]
TRUE_FOLDS = [[0, 1, 1], [1, 0, 0]]
PRED_FOLDS = [[0, 1, 0], [1, 1, 0]]


def make_summary(true_folds=TRUE_FOLDS, pred_folds=PRED_FOLDS):
    index = pd.MultiIndex.from_tuples([("scale", "model")], names=INDEX_NAMES)
    return pd.DataFrame({"true_labels_folds": [true_folds], "predicted_labels_folds": [pred_folds]}, index=index)


def permuter_compute(summary, metrics, pos_label=1):
    # the method does not use any state of the instance
    return SklearnPipelinePermuter.__new__(SklearnPipelinePermuter).compute_additional_metrics(
        summary, metrics, pos_label=pos_label
    )


def fold_stats(func, **kwargs):
    scores = [func(t, p, **kwargs) for t, p in zip(TRUE_FOLDS, PRED_FOLDS, strict=True)]
    return np.mean(scores), np.std(scores)


@pytest.mark.parametrize(
    ("metric", "function_name", "permuter_name", "func", "kwargs"),
    [
        ("accuracy", "accuracy_score", "accuracy", accuracy_score, {}),
        ("accuracy_score", "accuracy_score", "accuracy", accuracy_score, {}),
        ("f1", "f1_score", "f1", f1_score, {"pos_label": 1, "zero_division": 0}),
        ("precision_score", "precision_score", "precision", precision_score, {"pos_label": 1, "zero_division": 0}),
        ("log_loss", "log_loss", "log_loss", log_loss, {"labels": [0, 1]}),
        ("matthews_corrcoef", "matthews_corrcoef", "matthews_corrcoef", matthews_corrcoef, {}),
    ],
)
def test_both_entry_points_give_same_values_with_their_existing_column_names(
    metric, function_name, permuter_name, func, kwargs
):
    expected_mean, expected_std = fold_stats(func, **kwargs)
    summary = make_summary()
    function_result = compute_additional_metrics(summary, metric, pos_label=1)
    permuter_result = permuter_compute(summary, [metric])

    new_function_cols = [c for c in function_result.columns if "_test_" in c]
    new_permuter_cols = [c for c in permuter_result.columns if "_test_" in c]
    assert new_function_cols == [f"mean_test_{function_name}", f"std_test_{function_name}"]
    assert new_permuter_cols == [f"mean_test_{permuter_name}", f"std_test_{permuter_name}"]
    assert function_result[new_function_cols[0]].iloc[0] == pytest.approx(expected_mean)
    assert function_result[new_function_cols[1]].iloc[0] == pytest.approx(expected_std)
    assert permuter_result[new_permuter_cols[0]].iloc[0] == pytest.approx(expected_mean)
    assert permuter_result[new_permuter_cols[1]].iloc[0] == pytest.approx(expected_std)


def test_permuter_column_order_and_input_are_kept():
    summary = make_summary()
    original = summary.copy(deep=True)
    result = permuter_compute(summary, ["f1", "accuracy"])
    assert list(result.columns[-4:]) == ["mean_test_accuracy", "std_test_accuracy", "mean_test_f1", "std_test_f1"]
    pd.testing.assert_frame_equal(summary, original)


@pytest.mark.parametrize("compute", [lambda s, m: compute_additional_metrics(s, m, pos_label=1), permuter_compute])
def test_alias_and_full_name_of_one_metric_give_a_single_column_pair(compute):
    result = compute(make_summary(), ["accuracy", "accuracy_score"])
    assert len([c for c in result.columns if c.startswith("mean_test_")]) == 1


@pytest.mark.parametrize("compute", [lambda s, m: compute_additional_metrics(s, m, pos_label=1), permuter_compute])
@pytest.mark.parametrize("metric", ["not_a_metric", "cluster", "pairwise", "_private", "ConfusionMatrixDisplay"])
def test_unknown_and_non_function_metrics_raise(compute, metric):
    with pytest.raises(ValueError, match="not found"):
        compute(make_summary(), [metric])


@pytest.mark.parametrize("compute", [lambda s, m: compute_additional_metrics(s, m, pos_label=1), permuter_compute])
def test_zero_division_is_forwarded(compute):
    # no positive prediction in fold 1: precision is undefined and must be counted as 0 without a warning
    summary = make_summary(true_folds=[[0, 0, 1], [0, 1, 1]], pred_folds=[[0, 0, 0], [0, 1, 1]])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UndefinedMetricWarning)
        result = compute(summary, "precision")
    col = next(c for c in result.columns if c.startswith("mean_test_"))
    assert result[col].iloc[0] == pytest.approx(0.5)


def test_pos_label_changes_the_result_for_both_entry_points():
    summary = make_summary(true_folds=[[0, 0, 1], [0, 1, 1]], pred_folds=[[1, 1, 1], [0, 0, 1]])
    expected = np.mean(
        [
            precision_score([0, 0, 1], [1, 1, 1], pos_label=0, zero_division=0),
            precision_score([0, 1, 1], [0, 0, 1], pos_label=0, zero_division=0),
        ]
    )
    assert compute_additional_metrics(summary, "precision", pos_label=0)["mean_test_precision_score"].iloc[
        0
    ] == pytest.approx(expected)
    assert permuter_compute(summary, "precision", pos_label=0)["mean_test_precision"].iloc[0] == pytest.approx(expected)


@pytest.mark.parametrize("compute", [lambda s, m: compute_additional_metrics(s, m, pos_label=1), permuter_compute])
def test_folds_are_paired_in_order_and_mismatched_fold_counts_raise(compute):
    # per-fold accuracies differ (1.0 and 0.0); a fold-order mix-up would pair fold 1 truth with fold 2 predictions
    summary = make_summary(true_folds=[[0, 1], [0, 1]], pred_folds=[[0, 1], [1, 0]])
    result = compute(summary, "accuracy")
    cols = [c for c in result.columns if "_test_" in c]
    assert result[cols[0]].iloc[0] == pytest.approx(0.5)
    assert result[cols[1]].iloc[0] == pytest.approx(0.5)

    with pytest.raises(ValueError, match="zip"):
        compute(make_summary(true_folds=[[0, 1], [0, 1]], pred_folds=[[0, 1]]), "accuracy")


def test_both_entry_points_aggregate_each_row_of_a_multi_pipeline_summary():
    index = pd.MultiIndex.from_tuples([("scale", "m1"), ("scale", "m2")], names=INDEX_NAMES)
    summary = pd.DataFrame(
        {
            "true_labels_folds": [[[0, 1], [1, 0]], [[0, 1], [1, 0]]],
            "predicted_labels_folds": [[[0, 1], [1, 0]], [[1, 0], [0, 1]]],
        },
        index=index,
    )
    function_result = compute_additional_metrics(summary, ["accuracy", "f1"], pos_label=1)
    permuter_result = permuter_compute(summary, ["accuracy", "f1"])
    assert function_result["mean_test_accuracy_score"].tolist() == [1.0, 0.0]
    assert permuter_result["mean_test_accuracy"].tolist() == [1.0, 0.0]
    np.testing.assert_allclose(
        function_result.filter(like="_test_").to_numpy(), permuter_result.filter(like="_test_").to_numpy()
    )


def test_function_emits_no_pandas_future_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        compute_additional_metrics(make_summary(), ["accuracy", "f1"], pos_label=1)


def fit_permuter(n_samples, class_names):
    rng = np.random.default_rng(0)
    codes = np.tile([0, 1], n_samples)[:n_samples]
    x = pd.DataFrame(rng.normal(size=(n_samples, 2)) + codes[:, None], columns=["f1", "f2"])
    permuter = SklearnPipelinePermuter(
        {"scaler": {"StandardScaler": StandardScaler()}, "clf": {"LogisticRegression": LogisticRegression()}},
        {"StandardScaler": None, "LogisticRegression": {"C": [1.0]}},
        random_state=0,
    )
    y = np.array(class_names)[codes]
    permuter.fit(x, y, outer_cv=KFold(3), inner_cv=StratifiedKFold(2), use_cache=False, n_jobs=1, verbose=0)
    return permuter


# 11 samples give unequal outer folds (4, 4, 3; ragged object array), 12 samples equal folds (2d object array)
@pytest.mark.parametrize("n_samples", [11, 12])
@pytest.mark.parametrize(("class_names", "pos_label"), [([0, 1], 1), (["neg", "pos"], "pos")])
def test_metric_summary_with_additional_metrics_matches_sklearn_per_fold(n_samples, class_names, pos_label):
    permuter = fit_permuter(n_samples, class_names)
    base = permuter.metric_summary()
    base_before = base.copy(deep=True)
    summary = permuter.metric_summary(additional_metrics=["f1", "matthews_corrcoef", "recall"], pos_label=pos_label)

    # the stored summary data is not changed
    pd.testing.assert_frame_equal(summary[base.columns], base)
    pd.testing.assert_frame_equal(base, base_before)
    true_folds = summary["true_labels_folds"].iloc[0]
    pred_folds = summary["predicted_labels_folds"].iloc[0]
    assert len(true_folds) == 3
    for name, func, kwargs in [
        ("f1", f1_score, {"pos_label": pos_label, "zero_division": 0}),
        ("matthews_corrcoef", matthews_corrcoef, {}),
        ("recall", recall_score, {"pos_label": pos_label, "zero_division": 0}),
    ]:
        scores = [func(list(t), list(p), **kwargs) for t, p in zip(true_folds, pred_folds, strict=True)]
        assert summary[f"mean_test_{name}"].iloc[0] == pytest.approx(np.mean(scores))
        assert summary[f"std_test_{name}"].iloc[0] == pytest.approx(np.std(scores))


@pytest.mark.parametrize("compute", [lambda s, m: compute_additional_metrics(s, m, pos_label=1), permuter_compute])
def test_numeric_object_folds_of_equal_size_are_scored_like_lists(compute):
    # folds as stored by metric_summary for equal-sized outer folds: 2d object array of numbers
    true_folds = np.array([[0, 1, 1], [1, 0, 0]], dtype=object)
    pred_folds = np.array([[0, 1, 0], [1, 1, 0]], dtype=object)
    result = compute(make_summary(true_folds, pred_folds), ["f1", "matthews_corrcoef"])
    cols = [c for c in result.columns if c.startswith("mean_test_")]
    expected = {
        "f1": np.mean([f1_score(t, p, pos_label=1, zero_division=0) for t, p in zip(TRUE_FOLDS, PRED_FOLDS)]),
        "matthews_corrcoef": np.mean([matthews_corrcoef(t, p) for t, p in zip(TRUE_FOLDS, PRED_FOLDS)]),
    }
    for col in cols:
        assert result[col].iloc[0] == pytest.approx(expected[next(k for k in expected if k in col)])


def test_numeric_fold_labels_only_convert_object_arrays_of_numbers():
    numeric = _numeric_fold_labels(np.array([0, 1, 1], dtype=object))
    assert numeric.dtype.kind == "i"
    assert _numeric_fold_labels(np.array([0.5, 1.0], dtype=object)).dtype.kind == "f"
    for labels in (np.array(["a", "b"], dtype=object), np.array([0, "b"], dtype=object), [0, 1], np.array([0, 1])):
        assert _numeric_fold_labels(labels) is labels


BIG = 2**53


def object_folds(values):
    # two identical folds stored as a 2d object array, as `metric_summary` does for equal-sized folds
    return np.array([np.array(values, dtype=object)] * 2, dtype=object)


@pytest.mark.parametrize("compute", [lambda s, m: compute_additional_metrics(s, m, pos_label=1), permuter_compute])
@pytest.mark.parametrize(
    ("true", "pred"),
    [
        ([BIG + 1, BIG, 0.0], [BIG, BIG, 0.0]),  # float in the true fold
        ([BIG + 1, BIG, 0], [float(BIG), float(BIG), 0.0]),  # int true labels, float predicted labels
        ([BIG, 0, 1], [BIG + 1, 0.0, 1.0]),  # float in the predicted fold only
    ],
)
def test_lossy_float_conversion_of_large_integer_labels_is_rejected(compute, true, pred):
    # converting to float64 would merge 2**53 + 1 and 2**53 and report an accuracy of 1 instead of 2/3
    with pytest.raises(ValueError, match="2\\*\\*53"):
        compute(make_summary(object_folds(true), object_folds(pred)), "accuracy")


@pytest.mark.parametrize("compute", [lambda s, m: compute_additional_metrics(s, m, pos_label=1), permuter_compute])
@pytest.mark.parametrize(
    ("true", "pred", "expected"),
    [
        ([0, 1, 1], [0, 1, 0], 2 / 3),
        ([0, 1, 1], [0.0, 1.0, 0.0], 2 / 3),
        ([BIG + 1, BIG, 0], [BIG, BIG, 0], 2 / 3),  # int only: exact in int64
        ([BIG, 0.0, 1], [BIG, 0.0, 0], 2 / 3),  # exactly representable as float
    ],
)
def test_ordinary_and_exact_numeric_object_folds_keep_their_scores(compute, true, pred, expected):
    result = compute(make_summary(object_folds(true), object_folds(pred)), "accuracy")
    col = next(c for c in result.columns if c.startswith("mean_test_"))
    assert result[col].iloc[0] == pytest.approx(expected)


def test_numeric_fold_labels_reject_large_integers_mixed_with_floats():
    with pytest.raises(ValueError, match="2\\*\\*53"):
        _numeric_fold_labels(np.array([BIG + 1, 0.5], dtype=object))
    assert _numeric_fold_labels(np.array([BIG + 1, 1], dtype=object)).dtype.kind == "i"


def object_array(values):
    return np.array([values] * 2, dtype=object)


COMPUTE_BOTH = [lambda s, m: compute_additional_metrics(s, m, pos_label=1), permuter_compute]


@pytest.mark.parametrize("compute", COMPUTE_BOTH)
@pytest.mark.parametrize("sequence", [list, tuple, np.array])
def test_large_integer_labels_in_a_plain_sequence_paired_with_a_converted_fold_are_rejected(compute, sequence):
    plain = [sequence([BIG + 1, BIG, 0])] * 2
    converted = object_array([BIG, BIG, 0.0])
    with pytest.raises(ValueError, match="2\\*\\*53"):
        compute(make_summary(plain, converted), "accuracy")
    # the reverse: converted true labels, plain predicted labels
    with pytest.raises(ValueError, match="2\\*\\*53"):
        compute(make_summary(converted, plain), "accuracy")


@pytest.mark.parametrize("compute", COMPUTE_BOTH)
def test_large_integers_in_a_series_paired_with_a_converted_fold_are_rejected(compute):
    plain = [pd.Series([BIG + 1, BIG, 0])] * 2
    with pytest.raises(ValueError, match="2\\*\\*53"):
        compute(make_summary(plain, object_array([BIG, BIG, 0.0])), "accuracy")


@pytest.mark.parametrize("compute", COMPUTE_BOTH)
@pytest.mark.parametrize("sequence", [list, tuple])
def test_ordinary_plain_sequence_paired_with_a_converted_fold_keeps_its_score(compute, sequence):
    plain = [sequence([0, 1, 1])] * 2
    converted = object_array([0.0, 1.0, 0.0])
    for true, pred in ((plain, converted), (converted, plain)):
        result = compute(make_summary(true, pred), "accuracy")
        col = next(c for c in result.columns if c.startswith("mean_test_"))
        assert result[col].iloc[0] == pytest.approx(2 / 3)


@pytest.mark.parametrize("compute", COMPUTE_BOTH)
def test_plain_integer_lists_above_2_53_without_conversion_are_not_affected(compute):
    # nothing is converted here, so the guard does not apply and scikit-learn scores the integers exactly
    plain = [[BIG + 1, BIG, 0]] * 2
    result = compute(make_summary(plain, [[BIG, BIG, 0]] * 2), "accuracy")
    col = next(c for c in result.columns if c.startswith("mean_test_"))
    assert result[col].iloc[0] == pytest.approx(2 / 3)
