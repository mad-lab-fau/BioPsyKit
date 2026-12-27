"""Tests for the per-fold confusion matrices of ``nested_cv_param_search`` (see #135)."""

import warnings

import numpy as np
import pytest
from sklearn.base import BaseEstimator
from sklearn.datasets import make_classification, make_multilabel_classification, make_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import biopsykit.classification.model_selection.nested_cv as nested_cv_module
from biopsykit.classification.model_selection import nested_cv_param_search

N_OUTER = 3
PER_FOLD_KEYS = [
    "param_search",
    "cv_results",
    "best_estimator",
    "predicted_labels",
    "true_labels",
    "train_indices",
    "test_indices",
]


def _run(x, y, estimator, param_dict, scoring, outer_cv=None):
    pipeline = Pipeline([("scaler", StandardScaler()), ("est", estimator)])
    if outer_cv is None:
        outer_cv = KFold(N_OUTER, shuffle=True, random_state=0)
    return nested_cv_param_search(
        x,
        y,
        param_dict=param_dict,
        pipeline=pipeline,
        outer_cv=outer_cv,
        inner_cv=KFold(2, shuffle=True, random_state=0),
        scoring=scoring,
        n_jobs=1,
    )


def _run_classification():
    x, y = make_classification(n_samples=60, n_features=5, n_classes=3, n_informative=3, random_state=0)
    return _run(
        x,
        y,
        LogisticRegression(),
        {"est__C": [0.1, 1.0]},
        "accuracy",
        outer_cv=StratifiedKFold(N_OUTER, shuffle=True, random_state=0),
    )


def _confusion_matrix_warnings(record):
    return [w for w in record if "confusion matrix" in str(w.message).lower()]


class _UntaggedRegressor(BaseEstimator):
    """Regressor that scikit-learn does not recognize as one (no ``RegressorMixin``)."""

    def __init__(self, offset=0.0):
        self.offset = offset

    def fit(self, x, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, x):
        return np.full(len(x), self.mean_ + self.offset + 0.5)

    def score(self, x, y):
        return -float(np.mean(np.abs(self.predict(x) - y)))


def test_classification_has_one_confusion_matrix_per_fold():
    results = _run_classification()
    for key in [*PER_FOLD_KEYS, "conf_matrix", "test_accuracy"]:
        assert len(results[key]) == N_OUTER, key
    for cm, y_true, y_pred in zip(
        results["conf_matrix"], results["true_labels"], results["predicted_labels"], strict=True
    ):
        np.testing.assert_array_equal(cm, confusion_matrix(y_true, y_pred))
        assert cm.sum() == len(y_true)


def test_unexpected_confusion_matrix_error_is_not_dropped(monkeypatch):
    calls = []

    def _failing_confusion_matrix(y_true, y_pred, **kwargs):
        calls.append(len(calls))
        if len(calls) == 2:
            raise ValueError("unexpected confusion matrix error")
        return confusion_matrix(y_true, y_pred, **kwargs)

    monkeypatch.setattr(nested_cv_module, "confusion_matrix", _failing_confusion_matrix)
    with pytest.raises(ValueError, match="unexpected confusion matrix error"):
        _run_classification()


@pytest.mark.parametrize("integer_target", [False, True])
def test_regression_has_no_confusion_matrix_and_no_warning(integer_target):
    x, y = make_regression(n_samples=60, n_features=5, noise=1.0, random_state=0)
    if integer_target:
        # Integer targets are "multiclass" for scikit-learn; this used to warn once per outer fold.
        y = np.round(y).astype(int)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        results = _run(x, y, Ridge(), {"est__alpha": [0.1, 1.0]}, "neg_mean_absolute_error")
    assert results["conf_matrix"] == []
    for key in [*PER_FOLD_KEYS, "test_neg_mean_absolute_error"]:
        assert len(results[key]) == N_OUTER, key
    assert _confusion_matrix_warnings(record) == []


def test_multilabel_target_has_no_confusion_matrix():
    x, y = make_multilabel_classification(n_samples=60, n_features=5, n_classes=3, random_state=0)
    results = _run(x, y, KNeighborsClassifier(), {"est__n_neighbors": [3, 5]}, "accuracy")
    assert results["conf_matrix"] == []
    for key in PER_FOLD_KEYS:
        assert len(results[key]) == N_OUTER, key


def test_untagged_regressor_with_label_target_raises_clear_error():
    x, y = make_regression(n_samples=60, n_features=5, noise=1.0, random_state=0)
    y = np.round(y).astype(int)
    with pytest.raises(ValueError, match="RegressorMixin") as exc_info:
        _run(x, y, _UntaggedRegressor(), {"est__offset": [0.0, 0.1]}, None)
    assert isinstance(exc_info.value.__cause__, ValueError)


def test_mixed_classifier_and_regressor_best_estimators_raise():
    # The param grid swaps the final step, so the best estimator is a classifier in some folds and a regressor in
    # others. Confusion matrices could then not be assigned to the outer folds.
    x, y = make_classification(n_samples=80, n_features=5, n_classes=3, n_informative=3, random_state=0)
    param_dict = [{"est": [Ridge()]}, {"est": [LogisticRegression()], "est__C": [0.01, 1.0]}]
    with pytest.raises(ValueError, match="mix of classifiers and regressors"):
        _run(x, y, LogisticRegression(), param_dict, "neg_mean_squared_error", outer_cv=KFold(4))
