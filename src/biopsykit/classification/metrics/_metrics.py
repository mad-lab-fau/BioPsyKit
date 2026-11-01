"""Metrics for classification tasks."""

from functools import partial
from inspect import getmembers, signature

import numpy as np
import pandas as pd
import sklearn.metrics

from biopsykit.utils._types_internal import str_t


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
        score_func(true_labels, predicted_labels, **kwargs)
        for true_labels, predicted_labels in zip(true_labels_folds, predicted_labels_folds, strict=True)
    ]
    return pd.Series(scores)


def compute_additional_metrics(metric_summary: pd.DataFrame, metrics: str_t, pos_label: str):
    """Compute additional classification metrics from a ``SklearnPipelinePermuter`` metric summary dataframe.

    Parameters
    ----------
    metric_summary : :class:`~pandas.DataFrame`
        metric summary dataframe from :class:`~biopsykit.classification.model_selection.SklearnPipelinePermuter`
    metrics : list
        list of additional metrics to compute
    pos_label : str
        positive label

    """
    metric_slice = metric_summary[["true_labels_folds", "predicted_labels_folds"]].copy()
    metric_out = {}

    # ensure list
    if isinstance(metrics, str):
        metrics = [metrics]

    for metric in metrics:
        score_funcs = dict(getmembers(sklearn.metrics))
        if metric in score_funcs:
            score_func = score_funcs[f"{metric}"]
        elif f"{metric}_score" in score_funcs:
            score_func = score_funcs[f"{metric}_score"]
            metric = f"{metric}_score"  # noqa: PLW2901
        else:
            raise ValueError(f"Metric '{metric}' not found.")
        metric_out[metric] = metric_slice.apply(_apply_score, args=(score_func, pos_label), axis=1)
    metric_out = pd.concat(metric_out, names=["score", "folds"], axis=1)

    metric_out = metric_out.stack(["score", "folds"])
    metric_out = metric_out.groupby(metric_out.index.names[:-1]).agg(
        [("mean", partial(np.mean)), ("std", partial(np.std))]
    )

    metric_out = metric_out.unstack("score").sort_index(axis=1, level="score")
    metric_out.columns = metric_out.columns.map("_test_".join)
    metric_summary = metric_summary.join(metric_out)

    return metric_summary
