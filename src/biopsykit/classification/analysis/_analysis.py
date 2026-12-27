"""Functions to analyze classification results."""

import warnings
from collections.abc import Sequence
from typing import Any

import matplotlib as mpl
import numpy as np
import pandas as pd
import seaborn as sns
from fau_colors import cmaps
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.metrics import ConfusionMatrixDisplay

from biopsykit.classification.model_selection import SklearnPipelinePermuter
from biopsykit.classification.utils import prepare_df_sklearn

pipeline_step_map = {
    "pipeline_scaler": "Scaler",
    "pipeline_reduce_dim": r"\makecell[lc]{Feature\\ Selection}",
    "pipeline_clf": "Classifier",
}

metric_map = {
    "accuracy": r"\makecell{Accuracy [\%]}",
    "f1": r"\makecell{F1-score [\%]}",
    "precision": r"\makecell{Precision [\%]}",
    "recall": r"\makecell{Recall [\%]}",
    "auc": r"\makecell{AUC [\%]}",
    "sensitivity": r"\makecell{Sensitivity [\%]}",
    "specificity": r"\makecell{Specificity [\%]}",
}

clf_map = {
    "MinMaxScaler": "Min-Max",
    "StandardScaler": "Standard",
    "SelectKBest": "SkB",
    "RFE": "RFE",
    "GaussianNB": "NB",
    "KNeighborsClassifier": "kNN",
    "DecisionTreeClassifier": "DT",
    "SVC": "SVM",
    "RandomForestClassifier": "RF",
    "MLPClassifier": "MLP",
    "AdaBoostClassifier": "Ada",
}


def predictions_as_df(
    pipeline_permuter: SklearnPipelinePermuter,
    data: pd.DataFrame,
    pipeline: tuple[str],
    label_mapping: dict[str, str] | None = None,
    index_col: str | None = None,
    include_outer_fold: bool | None = None,
    label_col: str | None = None,
) -> pd.DataFrame:
    """Get predictions from a specified pipeline and merge them with the index of the input dataframe.

    Parameters
    ----------
    pipeline_permuter : :class:`~biopsykit.classification.model_selection.SklearnPipelinePermuter`
        :class:`~biopsykit.classification.model_selection.SklearnPipelinePermuter` instance
    data : :class:`~pandas.DataFrame`
        input data. If the pipeline was fitted with a dataframe, its rows are matched to the fitted samples by their
        index labels and may contain additional samples, which are ignored (see Notes). Otherwise, rows are matched
        by position.
    pipeline : tuple
        pipeline to get predictions from
    label_mapping : dict, optional
        mapping of labels to rename labels in the output dataframe or ``None`` to keep original labels.
        Default: ``None``
    index_col : str, optional
        name of the index column to merge the predictions with. If ``data`` has a multi-index,
        the first level is used unless ``index_col`` is specified.
        Default: ``None``
    include_outer_fold : bool, optional
        ``True`` to append the outer fold of each prediction as index level ``outer_fold``, ``False`` to omit it, or
        ``None`` to append it only if at least one sample was tested in more than one outer fold (e.g., repeated
        cross-validation). With ``None``, the output schema therefore depends on the splits: for splitters that do
        not partition the samples (e.g., :class:`~sklearn.model_selection.ShuffleSplit`), whether the level is added
        can depend on the random draw, so pass ``True`` explicitly there. Default: ``None``
    label_col : str, optional
        name of the index level (or column) of ``data`` with the class labels, or ``None`` to skip the label check.
        If specified, the labels of the matched rows must equal the labels used for fitting (``true_labels``). This
        detects misordered rows of pipelines fitted without sample labels, where rows are matched by position.
        Default: ``None``

    Returns
    -------
    :class:`~pandas.DataFrame`
        predictions as dataframe, with one row per fitted sample and outer fold in which it was tested, in the row
        order of ``data``

    Raises
    ------
    ValueError
        if the index of ``data`` does not identify the samples used for fitting (fitted labels missing, duplicated
        labels, or a different number of index levels), if no sample labels were stored and ``data`` has a
        different number of rows than the fitted samples, or if ``label_col`` is specified and the labels of ``data``
        differ from the labels used for fitting

    Notes
    -----
    :meth:`~biopsykit.classification.model_selection.SklearnPipelinePermuter.fit` stores the index labels of a
    dataframe ``X``. Predictions are assigned to the rows of ``data`` with the same labels, so ``data`` may be in
    any row order and may contain additional samples (e.g., samples excluded from fitting); rows of samples that were
    not used for fitting are not part of the output. If no labels were stored (``X`` was an array, or results of an
    earlier version), rows are matched by position and a warning is emitted: ``data`` must then contain exactly the
    fitted samples in the same row order as during fitting.

    The outer fold is the position of the split in ``outer_cv.split()``. For repeated cross-validation (e.g.,
    :class:`~sklearn.model_selection.RepeatedStratifiedKFold`), the repetition is ``outer_fold // n_splits``.

    """
    row = _pipeline_summary_row(pipeline_permuter.metric_summary(), pipeline)
    positions = np.asarray(row["test_indices"], dtype=int)
    predictions = pd.DataFrame({"true_labels": row["true_labels"], "predicted_labels": row["predicted_labels"]})
    if len(predictions) != len(positions):
        raise ValueError("Prediction rows do not match stored test indices.")
    rows = _data_rows(data, _fitted_search(pipeline_permuter, pipeline), pipeline, stacklevel=3)
    rows = _take_rows(rows, positions)
    if label_col is not None:
        _check_labels(_labels_of(data, label_col), rows, row["true_labels"], label_col)
    if isinstance(data.index, pd.MultiIndex):
        index_vals = data.index.get_level_values(index_col or data.index.names[0])
    else:
        index_vals = data.index
    predictions.index = index_vals.take(rows)
    predictions = _append_outer_fold(predictions, row["test_indices_folds"], positions, include_outer_fold)
    predictions = predictions.iloc[np.argsort(rows, kind="stable")]
    if label_mapping:
        predictions = predictions.replace(label_mapping)
    return predictions


def predict_proba_from_estimator(
    pipeline_permuter: SklearnPipelinePermuter,
    data: pd.DataFrame,
    pipeline: tuple[str],
    label_col: str | None = "label",
    subject_col: str | None = None,
    column_names: dict[str, str] | None = None,
    include_outer_fold: bool | None = None,
) -> pd.DataFrame:
    """Get predictions as probabilities from a specified pipeline and merge them with the index of the input dataframe.

    Parameters
    ----------
    pipeline_permuter : :class:`~biopsykit.classification.model_selection.SklearnPipelinePermuter`
        :class:`~biopsykit.classification.model_selection.SklearnPipelinePermuter` instance
    data : :class:`~pandas.DataFrame`
        input data with the features as columns and the labels in index level ``label_col``. If the pipeline was
        fitted with a dataframe, rows are matched to the fitted samples by their index labels (additional samples
        are ignored) and columns to the fitted features by their names (see
        :func:`~biopsykit.classification.analysis.predictions_as_df`), otherwise by position.
    pipeline : tuple
        pipeline to get predictions from
    label_col : str, optional
        name of the label column in the input dataframe. Default: ``"label"``
    subject_col : str, optional
        name of the index level containing participant IDs or ``None`` to use the default name ``participant`` (the
        former default name ``subject`` is still recognized, but deprecated). Default: ``None``
    column_names : dict, optional
        mapping of column names to rename columns in the output dataframe or ``None`` to keep original column names.
        Default: ``None``
    include_outer_fold : bool, optional
        ``True`` to append the outer fold of each prediction as index level ``outer_fold``, ``False`` to omit it, or
        ``None`` to append it only if at least one sample was tested in more than one outer fold (e.g., repeated
        cross-validation). With ``None``, the output schema therefore depends on the splits: for splitters that do
        not partition the samples (e.g., :class:`~sklearn.model_selection.ShuffleSplit`), whether the level is added
        can depend on the random draw, so pass ``True`` explicitly there. Default: ``None``

    Returns
    -------
    :class:`~pandas.DataFrame`
        dataframe with predictions as probabilities, with one row per fitted sample and outer fold in which it was
        tested, in the row order of ``data``

    Raises
    ------
    ValueError
        if the index of ``data`` does not identify the samples used for fitting (see
        :func:`~biopsykit.classification.analysis.predictions_as_df`), if its columns do not match the fitted
        features, or if its labels differ from the labels used for fitting

    """
    row = _pipeline_summary_row(pipeline_permuter.metric_summary(), pipeline)
    best = _pipeline_summary_row(pipeline_permuter.best_estimator_summary(), pipeline)
    fitted_models = best["best_estimator"].pipeline
    folds = row["test_indices_folds"]
    search = _fitted_search(pipeline_permuter, pipeline)
    rows = _data_rows(data, search, pipeline, stacklevel=3)
    # data in the order of the fitted samples, so that the stored fold positions select the fitted rows
    data_fit = _align_features(data.iloc[rows], search)
    x, y, _, _ = prepare_df_sklearn(data_fit, label_col=label_col, subject_col=subject_col, print_summary=False)
    positions = np.concatenate([np.asarray(f, dtype=int) for f in folds]) if len(folds) else np.array([], dtype=int)
    _check_labels(y, _take_rows(np.arange(len(y)), positions), row["true_labels"], label_col)
    label_order = pd.Index(np.unique(y))
    results = []
    for fold_indices, model in zip(folds, fitted_models, strict=True):
        test_idx = np.asarray(fold_indices, dtype=int)
        frame = pd.DataFrame(
            model.predict_proba(x[test_idx]), columns=model.classes_, index=data_fit.index.take(test_idx)
        )
        results.append(frame.reindex(columns=label_order, fill_value=0.0))
    results_proba = _append_outer_fold(pd.concat(results), folds, positions, include_outer_fold)
    results_proba = results_proba.iloc[np.argsort(rows[positions], kind="stable")]
    if column_names is not None:
        results_proba = results_proba.rename(columns=column_names)
    results_proba = results_proba.round(4)

    return results_proba


def _pipeline_summary_row(summary: pd.DataFrame, pipeline: tuple[str]) -> pd.Series:
    row = summary.loc[pipeline]
    if isinstance(row, pd.DataFrame):
        if len(row) != 1:
            raise ValueError("Expected one summary row for the selected pipeline.")
        row = row.iloc[0]
    return row


def _fitted_search(pipeline_permuter: SklearnPipelinePermuter, pipeline: tuple[str]) -> dict | None:
    """Return the stored search results of ``pipeline`` (``None`` if they are unavailable)."""
    pipeline = tuple(pipeline) if isinstance(pipeline, list | tuple) else (pipeline,)
    searches = getattr(pipeline_permuter, "param_searches", None) or {}
    matches = [v for k, v in searches.items() if tuple(name for _, name in k)[: len(pipeline)] == pipeline]
    return matches[0] if len(matches) == 1 else None


def _data_rows(data: pd.DataFrame, search: dict | None, pipeline: tuple[str], stacklevel: int) -> np.ndarray:
    """Return the row position in ``data`` of each sample used for fitting (in the order of fitting).

    Additional samples in ``data`` are allowed; their rows are not returned.
    """
    sample_index = None if search is None else search.get("sample_index")
    if sample_index is None:
        n_samples = None if search is None else search.get("n_samples")
        if n_samples is not None and n_samples != len(data):
            raise ValueError(f"`data` has {len(data)} rows, but pipeline {pipeline} was fitted on {n_samples} samples.")
        warnings.warn(
            f"Pipeline {pipeline} was fitted without sample labels (with NumPy arrays or by an earlier version), "
            "so the row order of `data` cannot be verified. Rows are matched to the fitted samples by position: "
            "`data` must be in the same row order as during fitting. Fit with a dataframe `X` to store the labels.",
            UserWarning,
            stacklevel=stacklevel,
        )
        return np.arange(len(data))
    index = data.index
    if index.nlevels != sample_index.nlevels:
        raise ValueError(
            f"The index of `data` has the level(s) {_level_names(index)}, but the samples of pipeline {pipeline} "
            f"are identified by the level(s) {_level_names(sample_index)}."
        )
    problems = {
        "duplicated labels": index[index.duplicated()].unique(),
        "labels missing in `data`": sample_index.difference(index, sort=False),
    }
    problems = {k: list(v[:5]) for k, v in problems.items() if len(v) > 0}
    if problems:
        details = "; ".join(f"{k}: {v}" for k, v in problems.items())
        raise ValueError(
            f"The index of `data` does not identify the samples used for fitting pipeline {pipeline} ({details}; "
            "at most five shown each)."
        )
    return index.get_indexer(sample_index)


def _level_names(index: pd.Index) -> list[str]:
    return [name if name is not None else "unnamed level" for name in index.names]


def _take_rows(rows: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Return ``rows`` at the stored fold ``positions``, or raise if ``data`` has too few rows."""
    if positions.size > 0 and (positions.min() < 0 or positions.max() >= len(rows)):
        raise ValueError(
            f"`data` has {len(rows)} rows, but the stored fold indices refer to sample position {positions.max()}."
        )
    return rows[positions]


def _align_features(data: pd.DataFrame, search: dict | None) -> pd.DataFrame:
    """Order the columns of ``data`` like the fitted features, or raise if they differ."""
    feature_names = None if search is None else search.get("feature_names")
    if feature_names is None or data.columns.equals(feature_names):
        return data
    missing = feature_names.difference(data.columns, sort=False)
    extra = data.columns.difference(feature_names, sort=False)
    if len(missing) > 0 or len(extra) > 0 or not data.columns.is_unique:
        raise ValueError(
            "The columns of `data` do not match the features used for fitting (missing: "
            f"{list(missing[:5])}, not used for fitting: {list(extra[:5])}, duplicated: "
            f"{list(data.columns[data.columns.duplicated()][:5])}; at most five shown each)."
        )
    return data.loc[:, feature_names]


def _labels_of(data: pd.DataFrame, label_col: str) -> np.ndarray:
    """Return the labels of ``data`` from the index level (or column) ``label_col``."""
    if label_col in data.index.names:
        return data.index.get_level_values(label_col).to_numpy()
    if label_col in data.columns:
        return data[label_col].to_numpy()
    raise ValueError(f"`data` has no index level or column '{label_col}' with the class labels.")


def _check_labels(y: np.ndarray, positions: np.ndarray, true_labels: Sequence, label_col: str | None) -> None:
    """Raise if the labels of ``data`` at the stored fold positions differ from the labels used for fitting."""
    labels = np.asarray(y, dtype=object)[positions]
    true_labels = np.asarray(true_labels, dtype=object)
    if len(labels) != len(true_labels) or not np.array_equal(labels, true_labels):
        raise ValueError(
            f"The labels in '{label_col}' of `data` differ from the labels used for fitting. Check that "
            "`data` contains the fitted samples (in the same row order if no sample labels were stored) and uses "
            "the same label encoding."
        )


def _append_outer_fold(
    frame: pd.DataFrame, folds: Sequence, positions: np.ndarray, include_outer_fold: bool | None
) -> pd.DataFrame:
    """Append the outer fold of each row as index level ``outer_fold`` if requested or if samples repeat."""
    if include_outer_fold is None:
        include_outer_fold = len(np.unique(positions)) < len(positions)
    if not include_outer_fold:
        return frame
    outer_fold = np.repeat(np.arange(len(folds)), [len(f) for f in folds])
    if len(outer_fold) != len(frame):
        raise ValueError("Prediction rows do not match stored test indices of the outer folds.")
    return frame.set_index(pd.Index(outer_fold, name="outer_fold"), append=True)


def _conf_matrix_from_proba_df(
    data: pd.DataFrame, label_col: str | None = "label", label_order: Sequence[str] | None = None
) -> pd.DataFrame:
    """Get confusion matrix from a dataframe with predictions as probabilities.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        dataframe with predictions as probabilities
    label_col : str, optional
        name of the label column in the input dataframe. Default: ``"label"``
    label_order : list, optional
        order of labels in the confusion matrix or ``None`` to use the order of the labels in the input dataframe.
        Default: ``None``

    Returns
    -------
    :class:`~pandas.DataFrame`
        confusion matrix as dataframe

    """
    if label_order is None:
        label_order = list(data.columns)
    conf_matrix_proba = data.groupby(label_col).mean()
    conf_matrix_proba = conf_matrix_proba.reindex(label_order, axis=0).reindex(label_order, axis=1)
    return conf_matrix_proba


def _register_fau_r():
    fau_r = sns.color_palette(cmaps.fau)
    fau_r.reverse()
    fau_r = ListedColormap(fau_r, "fau_r")
    if "fau_r" not in plt.colormaps():
        mpl.colormaps.register(cmap=fau_r, name="fau_r")


def plot_conf_matrix(
    predictions: pd.DataFrame,
    labels: Sequence[str],
    label_name: str | None = "label",
    prediction_cols: Sequence[str] | None = ["true_labels", "predicted_labels"],
    conf_matrix_kwargs: dict[str, Any] | None = None,
    **kwargs,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot confusion matrix from predictions.

    Parameters
    ----------
    predictions : :class:`~pandas.DataFrame`
        dataframe with predictions
    labels : list, dict, optional
        list of labels to use in the confusion matrix or dictionary with label names in the data frame as key and the
        corresponding label names to use in the confusion matrix as value.
        Default: ``None`` to use the labels in the data frame in the order they appear
    label_name : str, optional
        name of the 'label' in the axis titles. Default: "label" to yield "True label" and "Predicted label"
    prediction_cols : list, optional
        list of column names in the input dataframe that contain the true and predicted labels.
    conf_matrix_kwargs : dict, optional
        additional keyword arguments to pass to :func:`~sklearn.metrics.ConfusionMatrixDisplay.from_predictions`
    **kwargs
        additional keyword arguments to pass to :func:`plt.subplots`

    """
    if conf_matrix_kwargs is None:
        conf_matrix_kwargs = {}
    # check if ax is given
    ax = kwargs.get("ax")
    if ax is None:
        fig, ax = plt.subplots(**kwargs)
    else:
        fig = ax.get_figure()

    predictions = predictions.copy()
    if isinstance(labels, dict):
        # only replace in true_labels and predicted_labels columns
        predictions[prediction_cols] = predictions[prediction_cols].replace(labels)
        labels = list(labels.values())

    if not conf_matrix_kwargs.get("cmap"):
        # check if fau_r is registered as colormap
        if "fau_r" not in plt.colormaps():
            _register_fau_r()
        conf_matrix_kwargs["cmap"] = "fau_r"
    conf_matrix_kwargs.setdefault("colorbar", False)

    ConfusionMatrixDisplay.from_predictions(
        predictions[prediction_cols[0]],
        predictions[prediction_cols[1]],
        labels=labels,
        ax=ax,
        **conf_matrix_kwargs,
    )
    if kwargs.get("despine", True):
        for spine in ["top", "bottom", "left", "right"]:
            ax.spines[spine].set_color("None")

    ax.set_ylabel(f"True {label_name}")
    ax.set_xlabel(f"Predicted {label_name}")

    return fig, ax


def plot_conf_matrix_proba(
    predictions: pd.DataFrame,
    labels: Sequence[str],
    label_col: str | None = "label",
    label_name: str | None = "label",
    **kwargs,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot confusion matrix from prediction probabilities.

    Parameters
    ----------
    predictions : :class:`~pandas.DataFrame`
        dataframe with predictions as probabilities
    labels : :list:
        list of labels
    label_col : str, optional
        name of the label column in the input dataframe. Default: ``"label"``
    label_name : str, optional
        name of the 'label' in the axis titles. Default: "label" to yield "True label" and "Predicted label"
    **kwargs
        additional keyword arguments to pass to :func:`plt.subplots`

    """
    # check if ax is given
    ax = kwargs.get("ax")
    if ax is None:
        fig, ax = plt.subplots(**kwargs)
    else:
        fig = ax.get_figure()

    # check if fau_r is registered as colormap
    if "fau_r" not in plt.colormaps():
        _register_fau_r()

    conf_matrix_proba = _conf_matrix_from_proba_df(predictions, label_col=label_col, label_order=labels)

    sns.heatmap(conf_matrix_proba, cmap="fau_r", annot=True, cbar=False, square=True, ax=ax)
    ax.set_ylabel(f"True {label_name}")
    ax.set_xlabel(f"Predicted {label_name}")

    return fig, ax


def metric_summary_to_latex(
    permuter_or_df: SklearnPipelinePermuter | pd.DataFrame,
    metrics: Sequence[str] | None = None,
    pipeline_steps: Sequence[str] | None = None,
    si_table_format: str | None = None,
    highlight_best: str | None = None,
    **kwargs,
) -> str:
    """Return a latex table with the performance metrics of the pipeline combinations.

    Notes
    -----
    This method is a legacy method that is kept for backwards compatibility with older pickled instances of the
    :class:`SklearnPipelinePermuter` class. It is recommended to use the :meth:`SklearnPipelinePermuter.metric_summary`
    method instead.

    See Also
    --------
    :meth:`SklearnPipelinePermuter.metric_summary_to_latex`


    Parameters
    ----------
    permuter_or_df : :class:`SklearnPipelinePermuter` or :class:`~pandas.DataFrame`
        :class:`SklearnPipelinePermuter` instance or dataframe with performance metrics.
    metrics : list of str, optional
        list of metrics to include in the table or ``None`` to use all available metrics in the dataframe.
        Default: ``None``
    pipeline_steps : list of str, optional
        list of pipeline steps to include in the table index or ``None`` to show all available pipeline steps
        as table index. Default: ``None``
    si_table_format : str, optional
        table format for the ``siunitx`` package or ``None`` to use the default format. Default: ``None``
    highlight_best : bool or str, optional
        Whether to highlight the pipeline with the best value in each column or not.
        *  If ``highlight_best`` is a boolean, the best pipeline is highlighted in each column.
        *  If ``highlight_best`` is a string, the best pipeline is highlighted in the column with the name
    **kwargs
        additional keyword arguments passed to :func:`~pandas.DataFrame.to_latex`

    """
    dummy_permuter = SklearnPipelinePermuter()
    if isinstance(permuter_or_df, SklearnPipelinePermuter):
        metric_summary = permuter_or_df.metric_summary
    else:
        metric_summary = permuter_or_df

    return dummy_permuter.metric_summary_to_latex(
        metric_summary,
        metrics=metrics,
        pipeline_steps=pipeline_steps,
        si_table_format=si_table_format,
        highlight_best=highlight_best,
        **kwargs,
    )
