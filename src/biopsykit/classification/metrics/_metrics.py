"""Metrics for classification tasks."""

from collections.abc import Callable
from functools import partial
from inspect import isfunction, signature

import numpy as np
import pandas as pd
import sklearn.metrics

from biopsykit.utils._types_internal import str_t


def _numeric_fold_labels(labels):
    """Return the labels of one fold as a numeric array if they are stored as an object array of numbers.

    ``SklearnPipelinePermuter.metric_summary`` stores the labels of all folds with ``dtype=object``. If all folds have
    the same size, each fold is then a 1-d object array of numbers, which scikit-learn cannot classify
    (``unknown is not supported``). Such a fold is converted to its numeric dtype. String, mixed and all other labels
    are passed on unchanged.

    """
    if isinstance(labels, np.ndarray) and labels.dtype == object and labels.ndim == 1:
        inferred = pd.Series(labels).infer_objects().to_numpy()
        if inferred.dtype.kind in "biuf":
            return inferred
    return labels


def _apply_score(row: pd.Series, score_func, pos_label: str):
    true_labels_folds = row.iloc[0]
    predicted_labels_folds = row.iloc[1]
    params = signature(score_func).parameters
    kwargs = {}
    if "pos_label" in params:
        kwargs["pos_label"] = pos_label
    if "zero_division" in params:
        kwargs["zero_division"] = 0
    scores = [
        score_func(_numeric_fold_labels(true_labels), _numeric_fold_labels(predicted_labels), **kwargs)
        for true_labels, predicted_labels in zip(true_labels_folds, predicted_labels_folds, strict=True)
    ]
    return pd.Series(scores)


def _resolve_metric(metric: str) -> tuple[str, Callable]:
    """Resolve a metric name to the name and the function of a public :mod:`sklearn.metrics` function.

    Only the name is checked. Whether the function is a scalar metric of the form ``func(y_true, y_pred)`` is up to
    the caller; other functions fail when they are called.

    The name is looked up as is first (e.g., ``"log_loss"``, ``"matthews_corrcoef"``, ``"accuracy_score"``) and then
    with the suffix ``_score`` appended (e.g., ``"accuracy"`` -> ``"accuracy_score"``).

    """
    for name in (metric, f"{metric}_score"):
        score_func = getattr(sklearn.metrics, name, None) if not name.startswith("_") else None
        if isfunction(score_func):
            return name, score_func
    raise ValueError(f"Metric '{metric}' not found.")


def _compute_additional_metrics(
    metric_summary: pd.DataFrame, metrics: str_t, pos_label: str, *, strip_score_suffix: bool
) -> pd.DataFrame:
    """Compute the mean and standard deviation of metrics over the folds of a ``SklearnPipelinePermuter`` summary.

    Shared implementation of :func:`compute_additional_metrics` and
    :meth:`~biopsykit.classification.model_selection.SklearnPipelinePermuter.compute_additional_metrics`. Both only
    differ in the naming of the output columns (``strip_score_suffix``).

    """
    metric_slice = metric_summary[["true_labels_folds", "predicted_labels_folds"]].copy()
    metric_out = {}

    # ensure list
    if isinstance(metrics, str):
        metrics = [metrics]

    for metric in metrics:
        score_name, score_func = _resolve_metric(metric)
        column_name = score_name.removesuffix("_score") if strip_score_suffix else score_name
        metric_out[column_name] = metric_slice.apply(_apply_score, args=(score_func, pos_label), axis=1)
    metric_out = pd.concat(metric_out, names=["score", "folds"], axis=1)

    metric_out = metric_out.stack(["score", "folds"], future_stack=True)
    metric_out = metric_out.groupby(metric_out.index.names[:-1]).agg(
        [("mean", partial(np.mean)), ("std", partial(np.std))]
    )

    metric_out = metric_out.unstack("score").sort_index(axis=1, level="score")
    metric_out.columns = metric_out.columns.map("_test_".join)
    return metric_summary.join(metric_out)


def compute_additional_metrics(metric_summary: pd.DataFrame, metrics: str_t, pos_label: str):
    """Compute additional classification metrics from a ``SklearnPipelinePermuter`` metric summary dataframe.

    Supported metrics are scalar scikit-learn metrics of the form ``func(y_true, y_pred)`` that are computed from the
    true and the **hard predicted labels** of each fold, e.g., ``accuracy_score``, ``balanced_accuracy_score``,
    ``f1_score``, ``precision_score``, ``recall_score``, ``jaccard_score``, ``matthews_corrcoef`` or
    ``cohen_kappa_score``. A metric is given by its function name in :mod:`sklearn.metrics` or by that name without
    the suffix ``_score`` (e.g., ``"accuracy"`` for ``accuracy_score``). Only the name is checked: functions that are
    not found in :mod:`sklearn.metrics` raise a ``ValueError``, other functions that do not return a scalar for
    ``(y_true, y_pred)`` (e.g., ``confusion_matrix``, ``roc_curve``) fail with the error of the called function
    (usually a ``TypeError`` or ``ValueError``). Probabilities or decision scores are not available, so metrics that
    expect them (e.g., ``roc_auc_score``, ``log_loss``, ``brier_score_loss``) are computed from hard labels and do not
    measure the quality of predicted probabilities. Calls that worked before keep working and give the same values.

    The mean and the standard deviation over the folds are added as columns ``mean_test_<name>`` and
    ``std_test_<name>``, where ``<name>`` is the name of the ``sklearn.metrics`` function, e.g.,
    ``mean_test_accuracy_score`` for ``"accuracy"`` and ``"accuracy_score"``.
    :meth:`~biopsykit.classification.model_selection.SklearnPipelinePermuter.compute_additional_metrics` uses the same
    metrics but omits the suffix ``_score`` in the column names (``mean_test_accuracy``).

    Parameters
    ----------
    metric_summary : :class:`~pandas.DataFrame`
        metric summary dataframe from :class:`~biopsykit.classification.model_selection.SklearnPipelinePermuter`
    metrics : str or list of str
        list of additional metrics to compute
    pos_label : str
        positive label

    Returns
    -------
    :class:`~pandas.DataFrame`
        metric summary with the additional columns

    Raises
    ------
    ValueError
        if a metric name is not a public function of :mod:`sklearn.metrics`

    """
    return _compute_additional_metrics(metric_summary, metrics, pos_label, strip_score_suffix=False)
