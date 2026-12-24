"""Out-of-fold rows and class columns must follow stored test identities."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from biopsykit.classification.analysis import predictions_as_df, predict_proba_from_estimator
from biopsykit.classification.metrics import compute_additional_metrics


KEY = ("scale", "model")


class FoldModel:
    def __init__(self, classes, values):
        self.classes_ = np.array(classes)
        self.values = values

    def predict_proba(self, x):
        return np.tile(self.values, (len(x), 1))


def fixture():
    index = pd.MultiIndex.from_arrays([["s3", "s1", "s4", "s2"], [0, 1, 2, 2]], names=["subject", "label"])
    data = pd.DataFrame({"feature": np.arange(4, dtype=float)}, index=index)
    keys = pd.MultiIndex.from_tuples([KEY], names=["pipeline_scale", "pipeline_clf"])
    summary = pd.DataFrame(
        {
            "true_labels": [np.array([2, 0, 2, 1])],
            "predicted_labels": [np.array([20, 0, 20, 10])],
            "test_indices": [np.array([2, 0, 3, 1])],
            "test_indices_folds": [[np.array([2, 0]), np.array([3, 1])]],
        },
        index=keys,
    )
    best = pd.DataFrame(
        {"best_estimator": [SimpleNamespace(pipeline=[FoldModel([0, 2], [0.2, 0.8]), FoldModel([1, 2], [0.6, 0.4])])]},
        index=keys,
    )
    return data, SimpleNamespace(metric_summary=lambda: summary, best_estimator_summary=lambda: best)


def test_predictions_attach_fold_labels_to_original_input_rows():
    data, algo = fixture()
    with pytest.warns(UserWarning, match="cannot be verified"):
        result = predictions_as_df(algo, data, KEY)
    assert result.index.tolist() == data.index.get_level_values("subject").tolist()
    assert result["true_labels"].tolist() == [0, 1, 2, 2]
    assert result["predicted_labels"].tolist() == [0, 10, 20, 20]


def test_probability_columns_align_each_folds_class_labels():
    data, algo = fixture()
    original = data.copy(deep=True)
    with pytest.warns(UserWarning, match="cannot be verified"):
        result = predict_proba_from_estimator(algo, data, KEY)
    pd.testing.assert_index_equal(result.index, data.index)
    assert result.columns.tolist() == [0, 1, 2]
    np.testing.assert_allclose(result.to_numpy(), [[0.2, 0, 0.8], [0, 0.6, 0.4], [0.2, 0, 0.8], [0, 0.6, 0.4]])
    pd.testing.assert_frame_equal(data, original)


def test_additional_accuracy_and_precision_use_their_own_signatures():
    index = pd.MultiIndex.from_tuples([KEY], names=["pipeline_scale", "pipeline_clf"])
    summary = pd.DataFrame(
        {"true_labels_folds": [[[0, 1], [1, 0]]], "predicted_labels_folds": [[[0, 1], [1, 1]]]}, index=index
    )
    result = compute_additional_metrics(summary, ["accuracy", "precision"], pos_label=1)
    assert result["mean_test_accuracy_score"].iloc[0] == pytest.approx(0.75)
    assert result["mean_test_precision_score"].iloc[0] == pytest.approx(0.75)
