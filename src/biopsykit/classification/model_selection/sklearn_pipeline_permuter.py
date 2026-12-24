"""Module for systematically evaluating different combinations of sklearn pipelines."""

import ast
import functools
import numbers
import pickle
import re
from collections.abc import Sequence
from copy import deepcopy
from inspect import getmembers, signature
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
import sklearn.metrics
from joblib import Memory
from numpy.random import RandomState
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import BaseCrossValidator
from sklearn.pipeline import Pipeline
from tqdm.auto import tqdm
from typing_extensions import Self

from biopsykit.classification.model_selection import nested_cv_param_search
from biopsykit.classification.utils import _PipelineWrapper, merge_nested_dicts
from biopsykit.utils._datatype_validation_helper import _assert_file_extension
from biopsykit.utils._types_internal import path_t, str_t

__all__ = ["SklearnPipelinePermuter"]


_SCORE_COLUMNS = re.compile(r"^(split\d+|mean|std|rank)_(test|train)_")
_NUMPY_SCALAR_TYPES = {
    **{f"float{n}": float for n in (16, 32, 64)},
    **{f"{k}int{n}": int for k in ("", "u") for n in (8, 16, 32, 64)},
    "bool_": bool,
    "str_": str,
}


def _canonical_value(value: Any) -> Any:  # noqa: C901, PLR0911
    """Convert a hyperparameter value into a hashable, order-independent identity.

    int and float stay distinct (e.g., ``max_features=1`` vs. ``1.0``). Unknown hashable objects (including functions
    and closures) are compared by their own hash/equality, i.e., by object identity unless they define equality;
    unknown unhashable objects only match themselves.
    """
    if value is None:
        return ("none",)
    if isinstance(value, bool | np.bool_):
        return ("bool", bool(value))
    if isinstance(value, numbers.Integral):
        return ("int", int(value))
    if isinstance(value, float | np.floating):
        value = float(value)
        return ("nan",) if value != value else ("float", value)  # noqa: PLR0124
    if isinstance(value, str | bytes):
        return (type(value).__name__, value)
    if isinstance(value, dict):
        return ("dict", frozenset((_canonical_value(k), _canonical_value(v)) for k, v in value.items()))
    if isinstance(value, list | tuple):
        return (type(value).__name__, tuple(_canonical_value(v) for v in value))
    if isinstance(value, set | frozenset):
        return ("set", frozenset(_canonical_value(v) for v in value))
    if isinstance(value, np.ndarray):
        return ("array", value.shape, _canonical_value(value.tolist()))
    if isinstance(value, BaseEstimator):
        return (
            "estimator",
            type(value).__module__,
            type(value).__qualname__,
            _canonical_value(value.get_params(deep=False)),
        )
    try:
        hash(value)
    except TypeError:
        return ("id", type(value).__qualname__, id(value))
    return ("hashable", type(value).__module__, type(value).__qualname__, value)


def _safe_literal(node: ast.AST) -> Any:  # noqa: PLR0911
    """Evaluate a literal expression tree without executing code (``ast`` nodes are only inspected)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str | bytes | int | float | bool | type(None)):
        return node.value
    if isinstance(node, ast.Name) and node.id in {"nan", "inf"}:
        return float(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
        operand = _safe_literal(node.operand)
        if isinstance(operand, int | float) and not isinstance(operand, bool):
            return -operand if isinstance(node.op, ast.USub) else operand
    if isinstance(node, ast.List):
        return [_safe_literal(e) for e in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_safe_literal(e) for e in node.elts)
    if isinstance(node, ast.Set):
        return {_safe_literal(e) for e in node.elts}
    if isinstance(node, ast.Dict) and None not in node.keys:
        return {_safe_literal(k): _safe_literal(v) for k, v in zip(node.keys, node.values, strict=True)}
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id in {"np", "numpy"}
        and node.func.attr in _NUMPY_SCALAR_TYPES
        and len(node.args) == 1
        and not node.keywords
    ):
        # numpy >= 2 prints scalars as np.float64(1.0)
        return _NUMPY_SCALAR_TYPES[node.func.attr](_safe_literal(node.args[0]))
    raise ValueError("unsupported expression")


def _parse_params_text(text: Any) -> dict | None:
    """Parse the string representation of a ``params`` dictionary (as written to csv) without ``eval``.

    Returns ``None`` if the text is not a dictionary of plain literals (and numpy scalars).
    """
    if not isinstance(text, str):
        return None
    try:
        params = _safe_literal(ast.parse(text.strip(), mode="eval").body)
    except (ValueError, TypeError, SyntaxError, RecursionError, MemoryError):
        return None
    return params if isinstance(params, dict) and all(isinstance(k, str) for k in params) else None


def _params_key(params: dict) -> Any:
    """Return a hashable identity of one hyperparameter candidate (the ``params`` entry of ``cv_results_``)."""
    return _canonical_value(dict(params))


def _csv_candidate_keys(results: pd.DataFrame, file_path: Path) -> list[Any]:
    """Derive candidate identities of a legacy csv file, or raise ``ValueError`` if they are ambiguous.

    The parsed ``params`` cell is used wherever it can be parsed. Only rows whose ``params`` cell is missing or
    unparsable fall back to the raw text of their ``param_*`` cells (which needs at least one non-empty cell). Text
    cannot tell the string ``"1"`` from the number ``1`` (nor ``1`` from ``1.0`` in a mixed column) and relies on the
    ``repr`` of non-literal objects. Therefore, a fallback row is rejected if its text equals the text of a parsed
    row of the same pipeline, or if rows of the same pipeline with the same text have different original ``params``
    cells (e.g., ``{'c': 1, ...}`` vs. ``{'c': 1.0, ...}`` with both ``param_c`` written as ``1.0``), because the text
    cannot tell which candidate they belong to.
    """
    originals = [p if isinstance(p, str) else "" for p in results.get("params", [""] * len(results))]
    parsed = [_parse_params_text(o) for o in originals]
    if all(p is not None for p in parsed):
        return [_params_key(p) for p in parsed]
    param_cols = [c for c in results.columns if str(c).startswith("param_")]
    error = ValueError(
        f"The hyperparameter candidates of '{file_path.name}' cannot be identified reliably because the `params` "
        "cells of some rows are missing or cannot be parsed, and their `param_*` cells are not available or are "
        "ambiguous. Re-export the results from a fitted permuter."
    )
    if not param_cols:
        raise error
    raw = pd.read_csv(file_path, dtype=str, keep_default_na=False, usecols=param_cols)
    texts = [frozenset((c, t) for c, t in row.items() if t != "") for _, row in raw.iterrows()]
    pipelines = list(zip(*[results.index.get_level_values(n) for n in results.index.names[:-2]], strict=True))
    parsed_texts: dict[Any, set] = {}
    for pipe, par, txt in zip(pipelines, parsed, texts, strict=True):
        if par is not None:
            parsed_texts.setdefault(pipe, set()).add(txt)
    fallback_originals: dict[Any, set] = {}
    for pipe, par, txt, orig in zip(pipelines, parsed, texts, originals, strict=True):
        if par is None:
            fallback_originals.setdefault((pipe, txt), set()).add(orig)
    keys = []
    for pipe, par, txt in zip(pipelines, parsed, texts, strict=True):
        if par is not None:
            keys.append(_params_key(par))
        elif len(txt) == 0 or txt in parsed_texts.get(pipe, set()) or len(fallback_originals[(pipe, txt)]) > 1:
            raise error
        else:
            keys.append(("text", txt))
    return keys


def _valid_draw_positions(draw_position: pd.Series) -> bool:
    """Check that every row has a non-negative integer ``draw_position``."""
    values = pd.to_numeric(draw_position, errors="coerce")
    return bool(
        values.notna().all() and np.isfinite(values).all() and (values >= 0).all() and (values == values.round()).all()
    )


def _assign_candidate_ids(results: pd.DataFrame, keys: Sequence[Any]) -> pd.DataFrame:
    """Assign ``parameter_combination_id`` from the candidate identities ``keys`` (one per row of ``results``).

    Ids are numbered per pipeline in order of first appearance (outer fold, then ``draw_position``), so that results
    of ordinary grid searches keep their ids. All rows are kept, the column ``draw_position`` retains the position of
    each row in the ``cv_results_`` of its outer fold.
    """
    names = list(results.index.names)
    pipeline_levels, id_level, fold_level = names[:-2], names[-2], names[-1]
    df = results.reset_index()
    df["_key"] = list(keys)
    df = df.sort_values([*pipeline_levels, fold_level, "draw_position"], kind="stable")
    new_ids = pd.Series(0, index=df.index, dtype=int)
    for _, group in df.groupby(pipeline_levels, sort=False, dropna=False):
        mapping: dict[Any, int] = {}
        new_ids.loc[group.index] = [mapping.setdefault(k, len(mapping)) for k in group["_key"]]
    df[id_level] = new_ids
    df = df.drop(columns="_key").sort_values([*names, "draw_position"], kind="stable").set_index(names)
    return df.sort_index(axis=1)


def _per_candidate_fold(results: pd.DataFrame) -> pd.DataFrame:
    """Reduce repeated draws: average the scores of a candidate within each outer fold (one row per fold)."""
    score_cols = [c for c in results.columns if _SCORE_COLUMNS.match(str(c))]
    other_cols = [c for c in results.columns if c not in score_cols and c != "draw_position"]
    grouped = results.groupby(level=list(results.index.names), sort=True)
    parts = [grouped[score_cols].mean()]
    if other_cols:
        parts.append(grouped[other_cols].first())
    return pd.concat(parts, axis=1)[[c for c in results.columns if c in score_cols or c in other_cols]]


def _split_sample_identity(X: Any, y: Any) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:  # noqa: N803
    """Return ``X`` and ``y`` as arrays and the identity of the samples and features used for fitting.

    The sample labels and feature names are only taken from a DataFrame ``X`` (both are ``None`` if ``X`` is an
    array, also if ``y`` is a Series, whose index often is a default ``RangeIndex``).
    """
    sample_index = feature_names = None
    if isinstance(X, pd.DataFrame):
        sample_index, feature_names = X.index, X.columns
        X = X.to_numpy()  # noqa: N806
    if isinstance(y, pd.Series | pd.DataFrame):
        if sample_index is not None and not y.index.equals(sample_index):
            raise ValueError("The index of `y` must be identical to the index of `X` (same labels in the same order).")
        y = y.to_numpy()
        if y.ndim == 2 and y.shape[1] == 1:
            # a single-column DataFrame is a 1-D target (avoids scikit-learn's DataConversionWarning)
            y = y.ravel()
    if sample_index is not None and not sample_index.is_unique:
        duplicated = sample_index[sample_index.duplicated()].unique()
        raise ValueError(
            "The index of `X` must uniquely identify each sample, but it contains duplicated labels: "
            f"{list(duplicated[:5])}. Add an index level that makes the labels unique, or pass NumPy arrays."
        )
    return X, y, {"sample_index": sample_index, "feature_names": feature_names, "n_samples": len(X)}


def _is_regression_scoring(scoring: str_t) -> bool:
    """Return ``True`` if all scoring metrics are scikit-learn regression metrics (e.g. MAE, R²).

    The scorer names are resolved via :func:`sklearn.metrics.get_scorer`, and a metric counts as a regression metric
    if scikit-learn implements it in its regression metrics module. Unknown or custom scorers are treated as
    non-regression metrics.
    """
    if not scoring:
        return False
    if isinstance(scoring, str):
        scoring = [scoring]
    try:
        return all(
            sklearn.metrics.get_scorer(s)._score_func.__module__ == "sklearn.metrics._regression" for s in scoring
        )
    except (AttributeError, TypeError, ValueError):
        return False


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
    "SelectFromModel": "SFM",
    "GaussianNB": "NB",
    "KNeighborsClassifier": "kNN",
    "DecisionTreeClassifier": "DT",
    "SVC": "SVM",
    "RandomForestClassifier": "RF",
    "MLPClassifier": "MLP",
    "AdaBoostClassifier": "Ada",
}


class SklearnPipelinePermuter:
    """Class for systematically evaluating different sklearn pipeline combinations."""

    def __init__(
        self,
        model_dict: dict[str, dict[str, BaseEstimator]] | None = None,
        param_dict: dict[str, Sequence[dict[str, Any]] | dict[str, Any] | None] | None = None,
        hyper_search_dict: dict[str, dict[str, Any]] | None = None,
        random_state: int | None = None,
    ):
        """Class for systematically evaluating different sklearn pipeline combinations.

        This class can be used to, for instance, evaluate combinations of different feature selection methods
        (e.g., :class:`~sklearn.feature_selection.SelectKBest`,
        :class:`~sklearn.feature_selection.SequentialFeatureSelector`) with different estimators
        (e.g., :class:`~sklearn.svm.SVC`, :class:`~sklearn.tree.DecisionTreeClassifier`), any much more.

        For all combinations, hyperparameter search (e.g., using grid-search or randomized-search) can be performed by
        passing one joint parameter grid (see Examples).

        Parameters
        ----------
        model_dict : dict
            Dictionary specifying the different transformers and estimators to evaluate.
            Each pipeline step corresponds to one dictionary entry and has the name of the pipeline step (str) as key.
            The values are again dictionaries with the transformer/estimator names as keys and instances of the
            transformers/estimators as values
        param_dict : dict
            Nested dictionary specifying the parameter settings to try per transformer/estimator. The dictionary has
            the transformer/estimator names (str) as keys and parameter dictionaries as values. Each parameter
            dictionary has parameters names (str) as keys and lists of parameter settings to try as values, or a list
            of such dictionaries, in which case the grids spanned by each dictionary in the list are explored.
            This enables searching over any sequence of parameter settings.
        hyper_search_dict : dict, optional
            Nested dictionary specifying the method for hyperparameter search (e.g., whether to use "grid" for
            grid-search or "random" for randomized-search) for each estimator. By default, "grid-search" is used
            for each estimator unless individually specified otherwise.
        random_state : int, optional
            Controls the random seed passed to each estimator and each splitter. By default, no random seed is passed.
            Set this to an integer for reproducible results across multiple program calls.

        Examples
        --------
        >>> from sklearn import datasets
        >>> from sklearn.preprocessing import StandardScaler, MinMaxScaler
        >>> from sklearn.feature_selection import SelectKBest, RFE
        >>> from sklearn.neighbors import KNeighborsClassifier
        >>> from sklearn.svm import SVC
        >>> from sklearn.tree import DecisionTreeClassifier
        >>> from sklearn.ensemble import AdaBoostClassifier
        >>> from sklearn.model_selection import KFold
        >>>
        >>> from biopsykit.classification.model_selection import SklearnPipelinePermuter
        >>>
        >>> breast_cancer = datasets.load_breast_cancer()
        >>> X = breast_cancer.data
        >>> y = breast_cancer.target
        >>>
        >>> model_dict = {
        >>>    "scaler": {
        >>>         "StandardScaler": StandardScaler(),
        >>>         "MinMaxScaler": MinMaxScaler(),
        >>>     },
        >>>     "reduce_dim": {
        >>>         "SelectKBest": SelectKBest(),
        >>>         "RFE": RFE(SVC(kernel="linear", C=1))
        >>>     },
        >>>     "clf" : {
        >>>         "KNeighborsClassifier": KNeighborsClassifier(),
        >>>         "DecisionTreeClassifier": DecisionTreeClassifier(),
        >>>         "SVC": SVC(),
        >>>         "AdaBoostClassifier": AdaBoostClassifier(),
        >>>     }
        >>> }
        >>>
        >>> param_dict = {
        >>>     "StandardScaler": None,
        >>>     "MinMaxScaler": None,
        >>>     "SelectKBest": { "k": [2, 4, 6, 8, "all"] },
        >>>     "RFE": { "n_features_to_select": [2, 4, 6, 8, None] },
        >>>     "KNeighborsClassifier": { "n_neighbors": [2, 4, 6, 8], "weights": ["uniform", "distance"] },
        >>>     "DecisionTreeClassifier": {"criterion": ['gini', 'entropy'], "max_depth": [2, 4, 6, 8, 10] },
        >>>     "AdaBoostClassifier": {
        >>>         "base_estimator": [DecisionTreeClassifier(max_depth=1), DecisionTreeClassifier(max_depth=2)],
        >>>         "n_estimators": np.arange(20, 210, 10),
        >>>         "learning_rate": np.arange(0.6, 1.1, 0.1)
        >>>     },
        >>>     "SVC": [
        >>>         {
        >>>             "kernel": ["linear"],
        >>>             "C": np.logspace(start=-3, stop=3, num=7)
        >>>         },
        >>>         {
        >>>             "kernel": ["rbf"],
        >>>             "C": np.logspace(start=-3, stop=3, num=7),
        >>>             "gamma": np.logspace(start=-3, stop=3, num=7)
        >>>         }
        >>>     ]
        >>> }
        >>>
        >>> # AdaBoost hyperparameters should be optimized using randomized-search, all others using grid-search
        >>> hyper_search_dict = {
        >>>     "AdaBoostClassifier": {"search_method": "random", "n_iter": 30}
        >>> }
        >>>
        >>> pipeline_permuter = SklearnPipelinePermuter(model_dict, param_dict, hyper_search_dict)
        >>> pipeline_permuter.fit(X, y, outer_cv=KFold(), inner_cv=KFold())

        """
        self.models: dict[str, dict[str, BaseEstimator]] = {}
        """Dictionary with pipeline steps and the different transformers/estimators per step."""

        self.params: dict[str, Sequence[dict[str, Any]] | dict[str, Any] | None] = {}
        """Dictionary with parameter sets to test for the different transformers/estimators per pipeline step."""

        self.model_combinations: Sequence[tuple[tuple[str, str], ...]] = []
        """List of model combinations, i.e. permutations of the different transformers/estimators for
        each pipeline step."""

        self.hyper_search_dict: dict[str, dict[str, Any]] = {}
        """Dictionary specifying the selected hyperparameter search method for each estimator."""

        self.param_searches: dict[tuple[str, str], dict[str, Any]] = {}
        """Dictionary with parameter search results for each pipeline step combination.

        Besides the results of :func:`~biopsykit.classification.model_selection.nested_cv_param_search`, each entry
        contains the identity of the fitted samples: ``"sample_index"`` (index labels of ``X``), ``"feature_names"``
        (columns of ``X``), and ``"n_samples"``. ``"sample_index"`` and ``"feature_names"`` are ``None`` if ``X`` was
        an array; all three are missing for results of earlier versions."""

        self.results: pd.DataFrame | None = None
        """Dataframe with parameter search results of each pipeline step combination."""

        self.scoring: str_t = ""
        """Scoring used as metric for optimization during hyperparameter search."""

        self.refit: str = ""

        self.random_state: RandomState | None = None

        self._results_set: bool = False

        self._candidate_ids_error: str | None = None
        """Reason why candidates of csv-loaded results cannot be identified (``None`` if they can)."""

        if model_dict is None and param_dict is None:
            # create empty instance
            return

        self.random_state = None if random_state is None else RandomState(random_state)

        self._set_permuter_params(model_dict, param_dict, hyper_search_dict)

    def _set_permuter_params(self, model_dict, param_dict, hyper_search_dict):
        self._check_missing_params(model_dict, param_dict)

        if hyper_search_dict is None:
            hyper_search_dict = {}
        self.hyper_search_dict = hyper_search_dict.copy()

        clf_list = model_dict[list(model_dict.keys())[-1]]
        for clf in clf_list:
            # fill the dict with the default search method (grid-search) for the classifiers that are not
            # specified explicitly
            self.hyper_search_dict.setdefault(clf, {"search_method": "grid"})

        model_combinations = list(product(*[[(step, k) for k in list(model_dict[step].keys())] for step in model_dict]))

        param_dict = deepcopy(param_dict)
        # Normalize a private copy; never replace values inside the caller's mapping.
        for k, v in param_dict.items():
            if isinstance(v, dict):
                param_dict[k] = [v]

        model_dict = deepcopy(model_dict)
        self.models = self._initialize_models(model_dict)
        self.params = param_dict
        self.model_combinations = model_combinations

    def _initialize_models(self, model_dict: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        if self.random_state is None:
            return model_dict
        for _k, v in model_dict.items():
            # add fixed random state to each estimator if it has a random_state parameter
            for estimator in v.values():
                if hasattr(estimator, "random_state"):
                    estimator.random_state = self.random_state
        return model_dict

    @property
    def results(self):
        """Parameter search results of each pipeline step combination.

        Returns
        -------
        :class:`~pandas.DataFrame`
            Dataframe with parameter search results of each pipeline step combination

        """
        if self._results is None:
            self._results = self.pipeline_score_results()
        return self._results

    @results.setter
    def results(self, results):
        if results is None:
            self._results_set = False
        else:
            self._results_set = True
        self._results = results

    @classmethod
    def from_csv(cls, file_path: path_t, num_pipeline_steps: int | None = 3) -> Self:
        """Create a new ``SklearnPipelinePermuter`` instance from a csv file with results from parameter search.

        Parameters
        ----------
        file_path : :class:`pathlib.Path` or str
            path to csv file
        num_pipeline_steps : int
            integer specifying the number of steps in the pipeline. Used to infer pipeline steps from the
            :class:`~pandas.MultiIndex` in the dataframe. For instance, for a pipeline consisting of the steps
            "scaler", "reduce_dim", and "clf" pass "3" as ``num_pipeline_steps``

        Returns
        -------
        :class:`~biopsykit.classification.model_selection.SklearnPipelinePermuter`
            ``SklearnPipelinePermuter`` instance with results from csv file

        Notes
        -----
        Files exported by earlier versions (without the column ``draw_position``) store row positions as
        ``parameter_combination_id``. These ids are replaced by the identity of the hyperparameters, which is read
        from the ``params`` column (plain literals and numpy scalars are parsed safely, nothing is evaluated). Only
        rows whose ``params`` cell cannot be parsed fall back to the raw text of their ``param_*`` cells. The text
        fallback cannot distinguish the string ``"1"`` from the number ``1``; therefore, rows of a pipeline whose
        unparsed ``params`` cells differ although their ``param_*`` text is identical (e.g., ``1`` vs. ``1.0``) are
        rejected as ambiguous. If any candidate cannot be identified reliably, the raw results are loaded
        unchanged, but ``mean_pipeline_score_results`` and ``best_hyperparameter_pipeline`` raise a ``ValueError``.
        The refit metric is not stored in the csv file and has to be set via the ``refit`` attribute to use these
        functions.

        """
        # assert pathlib
        file_path = Path(file_path)
        _assert_file_extension(file_path, ".csv")
        score_summary = pd.read_csv(file_path)
        pipeline_permuter = SklearnPipelinePermuter()
        index_cols = list(score_summary.columns)[: num_pipeline_steps + 2]
        score_summary = score_summary.set_index(index_cols)
        if "draw_position" not in score_summary.columns:
            # legacy export: ids are row positions of each outer fold, so identify the candidates (once) here
            try:
                keys = _csv_candidate_keys(score_summary, file_path)
            except ValueError as e:
                # keep the raw results untrusted (no `draw_position`), so that re-exports are rejected as well
                pipeline_permuter._candidate_ids_error = str(e)
            else:
                score_summary["draw_position"] = score_summary.index.get_level_values(-2)
                score_summary = _assign_candidate_ids(score_summary, keys)
        elif not _valid_draw_positions(score_summary["draw_position"]):
            # fail closed: incomplete or invalid positions must not make the stored ids trusted
            pipeline_permuter._candidate_ids_error = (
                f"The hyperparameter candidates of '{file_path.name}' cannot be identified reliably because the "
                "column `draw_position` is incomplete or invalid."
            )
            score_summary = score_summary.drop(columns="draw_position")
        pipeline_permuter.results = score_summary
        return pipeline_permuter

    def fit(
        self,
        X: np.ndarray,  # noqa: N803
        y: np.ndarray,
        *,
        outer_cv: BaseCrossValidator,
        inner_cv: BaseCrossValidator,
        scoring: str_t | None = None,
        use_cache: bool | None = True,
        **kwargs,
    ):
        """Run fit for all pipeline combinations and sets of parameters.

        This function calls :func:`~biopsykit.classification.model_selection.nested_cv_param_search` for all
        Pipeline combinations and stores the results in the ``param_searches`` attribute.

        Parameters
        ----------
        X : array-like or :class:`~pandas.DataFrame` of shape (`n_samples`, `n_features`)
            Training vector, where `n_samples` is the number of samples and `n_features` is the number of features.
            If ``X`` is a :class:`~pandas.DataFrame`, its index labels (which must be unique) and column names are
            stored as the identity of the samples and features (see Notes).
        y : array-like or :class:`~pandas.Series` of shape (`n_samples`, `n_output`) or (`n_samples`,)
            Target (i.e., class labels) relative to X for classification or regression. If ``y`` is a
            :class:`~pandas.Series` (or :class:`~pandas.DataFrame`) and ``X`` is a :class:`~pandas.DataFrame`, both
            must have the identical index. The index of ``y`` is never stored as sample identity.
        outer_cv :
            Cross-validation object determining the cross-validation splitting strategy of the outer cross-validation.
        inner_cv :
            Cross-validation object determining the cross-validation splitting strategy of the hyperparameter search.
        scoring : str, optional
            A str specifying the scoring metric to use for evaluation.
        use_cache : bool, optional
            ``True`` to cache fitted transformer instances of the pipeline in a caching directory
            (can be provided by the additional parameter ``cachedir_name``), ``False`` otherwise. Default: ``True``
        **kwargs :
            Additional arguments that are passed to
            :func:`~biopsykit.classification.model_selection.nested_cv_parameter_search` and the hyperparameter search
            class instance (e.g., :class:`~sklearn.model_selection.GridSearchCV` or
            :class:`~sklearn.model_selection.RandomizedSearchCV`).

        Notes
        -----
        Pass ``X`` as a :class:`~pandas.DataFrame` (e.g., the dataframe passed to
        :func:`~biopsykit.classification.utils.prepare_df_sklearn`) to store the sample labels and feature names
        together with the outer folds. :func:`~biopsykit.classification.analysis.predictions_as_df` and
        :func:`~biopsykit.classification.analysis.predict_proba_from_estimator` then match the rows of the data passed
        to them by these labels instead of by position. Fit with the same index (including the label level) that you
        will pass to these functions, e.g., ``fit(data, y)`` with ``data`` indexed by subject and label. If ``X`` is
        an array, no labels are stored (also not from a :class:`~pandas.Series` ``y``), and rows are matched by
        position with a warning. The values are converted to NumPy arrays before fitting, so the results are
        identical to fitting the arrays.

        """
        return self._fit(X=X, y=y, outer_cv=outer_cv, inner_cv=inner_cv, scoring=scoring, use_cache=use_cache, **kwargs)

    def _fit(  # noqa: C901, PLR0915
        self,
        *,
        X: np.ndarray,  # noqa: N803
        y: np.ndarray,
        outer_cv: BaseCrossValidator,
        inner_cv: BaseCrossValidator,
        save_intermediate: bool | None = False,
        file_path: path_t | None = None,
        scoring: str_t | None = None,
        use_cache: bool | None = True,
        **kwargs,
    ):
        self.results = None

        X, y, sample_identity = _split_sample_identity(X, y)  # noqa: N806

        if len(self.model_combinations) == 0:
            raise ValueError("No model combinations specified. Please specify at least one model combination.")

        kwargs.setdefault("n_jobs", -1)
        kwargs.setdefault("verbose", 1)
        kwargs.setdefault("error_score", "raise")

        # Create a temporary folder to store the transformers of the pipeline
        location = kwargs.pop("cachedir_name", None)
        memory = None
        cache_directory = None
        if use_cache:
            if location is not None:
                location = Path(location)
                location.mkdir(parents=True, exist_ok=True)
            cache_directory = TemporaryDirectory(prefix="biopsykit-", dir=location)
            memory = Memory(location=cache_directory.name, verbose=0)

        if scoring is None:
            scoring = "accuracy"
        self.scoring = scoring

        refit = kwargs.get("refit")
        if refit is None:
            refit = scoring
        self.refit = refit

        try:
            for model_combination in tqdm(self.model_combinations, desc="Pipeline Combinations"):
                if model_combination in self.param_searches:
                    print(f"Skipping {model_combination} since this combination was already fitted!")
                    # continue if we already tried this combination
                    continue

                pipeline_params = [
                    (m, self.params[k[1]]) for m, k in zip(self.models.keys(), model_combination, strict=False)
                ]
                pipeline_params = list(filter(lambda p: p[1] is not None, pipeline_params))
                pipeline_params = [(m, k_new) for m, k in pipeline_params for k_new in k if k is not None]

                # Keep pipeline step order (dict preserves insertion order) so the candidate order, and thus the
                # seeded random sampling, does not depend on the per-process string hash seed.
                cats = list(dict.fromkeys(p[0] for p in pipeline_params))
                pipeline_params = [list(filter(lambda p, c=cat: p[0] == c, pipeline_params)) for cat in cats]
                pipeline_params = list(product(*pipeline_params))

                pipeline_params = [
                    tuple({f"{step[0]}__{k}": v for k, v in step[1].items()} for step in combi)
                    for combi in pipeline_params
                ]
                pipeline_params = [{k: v for x in param for k, v in x.items()} for param in pipeline_params]

                if kwargs["verbose"] >= 1:
                    print(
                        f"### Running hyperparameter search for pipeline: "
                        f"{model_combination} with {len(pipeline_params)} parameter grid(s):"
                    )

                hyper_search_params = self.hyper_search_dict[model_combination[-1][1]]
                model_cls = [(step, self.models[step][m]) for step, m in model_combination]
                model_cls = [
                    (name, clone(model) if isinstance(model, BaseEstimator) else model) for name, model in model_cls
                ]
                pipeline = Pipeline(model_cls, memory=memory)
                # All candidate grids compete inside the inner CV; retain one complete search per combination.
                result_dict = nested_cv_param_search(
                    X,
                    y,
                    param_dict=pipeline_params,
                    pipeline=pipeline,
                    outer_cv=outer_cv,
                    inner_cv=inner_cv,
                    scoring=scoring,
                    hyper_search_params=hyper_search_params,
                    random_state=self.random_state,
                    **kwargs,
                )
                # identity of the samples and features that the stored fold positions refer to
                result_dict.update(sample_identity)
                self.param_searches[model_combination] = result_dict

                if save_intermediate:
                    # Save intermediate results to file
                    self.to_pickle(file_path)
                if kwargs["verbose"] >= 1:
                    print("")
        finally:
            if cache_directory is not None:
                cache_directory.cleanup()

    def fit_and_save_intermediate(
        self,
        X: np.ndarray,  # noqa: N803
        y: np.ndarray,
        *,
        outer_cv: BaseCrossValidator,
        inner_cv: BaseCrossValidator,
        file_path: path_t,
        scoring: str_t | None = None,
        use_cache: bool | None = True,
        **kwargs,
    ):
        """Run fit for all pipeline combinations and sets of parameters and save intermediate results to file.

        This function calls :func:`~biopsykit.classification.model_selection.nested_cv_param_search` for all
        Pipeline combinations and stores the results in the ``param_searches`` attribute. After each model combination,
        the results are saved to a pickle file.

        Parameters
        ----------
        X : array-like or :class:`~pandas.DataFrame` of shape (`n_samples`, `n_features`)
            Training vector, where `n_samples` is the number of samples and `n_features` is the number of features.
            If ``X`` is a :class:`~pandas.DataFrame`, its index labels (which must be unique) and column names are
            stored as the identity of the samples and features (see :meth:`fit`).
        y : array-like or :class:`~pandas.Series` of shape (`n_samples`, `n_output`) or (`n_samples`,)
            Target (i.e., class labels) relative to X for classification or regression. If ``y`` is a
            :class:`~pandas.Series` (or :class:`~pandas.DataFrame`) and ``X`` is a :class:`~pandas.DataFrame`, both
            must have the identical index. The index of ``y`` is never stored as sample identity.
        outer_cv :
            Cross-validation object determining the cross-validation splitting strategy of the outer cross-validation.
        inner_cv :
            Cross-validation object determining the cross-validation splitting strategy of the hyperparameter search.
        file_path : :class:`pathlib.Path` or str
            path to pickle file
        scoring : str, optional
            A str specifying the scoring metric to use for evaluation.
        use_cache : bool, optional
            ``True`` to cache fitted transformer instances of the pipeline in a caching directory
            (can be provided by the additional parameter ``cachedir_name``), ``False`` otherwise. Default: ``True``
        **kwargs :
            Additional arguments that are passed to
            :func:`~biopsykit.classification.model_selection.nested_cv_parameter_search` and the hyperparameter search
            class instance (e.g., :class:`~sklearn.model_selection.GridSearchCV` or
            :class:`~sklearn.model_selection.RandomizedSearchCV`).

        """
        return self._fit(
            X=X,
            y=y,
            outer_cv=outer_cv,
            inner_cv=inner_cv,
            save_intermediate=True,
            file_path=file_path,
            scoring=scoring,
            use_cache=use_cache,
            **kwargs,
        )

    @functools.lru_cache(maxsize=5)  # noqa: B019
    def pipeline_score_results(self) -> pd.DataFrame:
        """Return parameter search results for each pipeline combination.

        The index level ``parameter_combination_id`` identifies the hyperparameters of a pipeline combination across
        all outer folds. It is assigned from the actual hyperparameters (``params`` of ``cv_results_``), not from the
        row position, because a :class:`~sklearn.model_selection.RandomizedSearchCV` can draw different candidates in
        a different order in each outer fold. Ids are numbered in order of first appearance, so results of a
        :class:`~sklearn.model_selection.GridSearchCV` keep their ids. Every raw draw is kept; if a candidate was drawn
        more than once in an outer fold, the rows share the same index and the column ``draw_position`` holds the
        position of each draw in ``cv_results_``.

        Returns
        -------
        :class:`~pandas.DataFrame`
            dataframe with parameter search results for each pipeline combination

        """
        if self._results_set:
            return self.results
        if len(self.param_searches) == 0:
            raise AttributeError(
                "No results available because pipelines were not fitted! Call `SklearnPipelinePermuter.fit()` first."
            )

        gs_param_list = []
        for param, gs in self.param_searches.items():
            dict_folds = {}
            for i, res in enumerate(gs["cv_results"]):
                df_res = pd.DataFrame(res)
                df_res = df_res.drop(columns=df_res.filter(like="time").columns)
                df_res.index.name = "parameter_combination_id"
                # position of the draw in cv_results_; the id is replaced by the candidate identity below
                df_res["draw_position"] = df_res.index.to_numpy()
                # note: the best_estimator from the fold does not necessarily correspond to the pipeline returned
                # from best_pipeline() because the best_pipeline is determined by averaging over all folds and
                # can hence have a different set of hyperparameters
                # best_estimator = gs["best_estimator"][i]
                # df_res["best_estimator"] = _PipelineWrapper(best_estimator)
                dict_folds[i] = df_res
            param_dict = {f"pipeline_{key}": val for key, val in param}
            df_gs = pd.concat(dict_folds, names=["outer_fold"])
            df_gs[list(param_dict.keys())] = [list(param_dict.values())] * len(df_gs)
            df_gs = df_gs.set_index(list(df_gs.filter(like="pipeline").columns), append=True)
            # reorder levels so that pipeline steps are the first index levels, then the hyperparameter
            # combination id, then the outer_fold id
            gs_param_list.append(df_gs)

        df_summary = pd.concat(gs_param_list)
        df_summary = df_summary.infer_objects()

        df_summary = df_summary.reorder_levels(
            [*df_summary.index.names[2:], df_summary.index.names[1], df_summary.index.names[0]]
        )
        df_summary = df_summary.sort_index().sort_index(axis=1)
        # use the actual hyperparameters (not the row position) as identity of the parameter combination
        self.results = _assign_candidate_ids(df_summary, [_params_key(p) for p in df_summary["params"]])
        return self.results

    def metric_summary(self, additional_metrics: str_t | None = None, pos_label: str | None = None) -> pd.DataFrame:
        """Return summary with all performance metrics for the `best-performing estimator` of each pipeline combination.

        The `best-performing estimator` for each pipeline combination is the `best_estimator_` that
        :class:`~sklearn.model_selection.GridSearchCV` returns for each outer fold, i.e. the pipeline which yielded
        the highest average test score (over all inner folds).

        Parameters
        ----------
        additional_metrics : str or list of str, optional
            additional metrics to compute. Default: ``None``. Available metrics can be found in scikit-learn's
            `metrics and scoring <https://scikit-learn.org/stable/modules/model_evaluation.html#scoring-parameter>`_
            module.
        pos_label : str, optional
            positive label for binary classification, must be specified if `additional_metrics` is specified.

        Returns
        -------
        :class:`~pandas.DataFrame`
            dataframe with performance metric summary the `best estimator` of each pipeline combination.

        """
        if len(self.param_searches) == 0:
            raise AttributeError(
                "No results available because pipelines were not fitted! Call `SklearnPipelinePermuter.fit()` first."
            )
        list_metric_summary = []
        for param_key, param_value in self.param_searches.items():
            param_dict = {f"pipeline_{key}": val for key, val in param_key}
            conf_matrix = np.sum(param_value["conf_matrix"], axis=0)
            true_labels = np.array(param_value["true_labels"], dtype="object")
            predicted_labels = np.array(param_value["predicted_labels"], dtype="object")
            train_indices = np.array(param_value["train_indices"], dtype="object")
            test_indices = np.array(param_value["test_indices"], dtype="object")
            df_metric = pd.DataFrame(param_dict, index=[0])

            df_metric["conf_matrix"] = [list(conf_matrix.flatten())]
            df_metric["conf_matrix_folds"] = [[cm.flatten() for cm in param_value["conf_matrix"]]]
            df_metric["true_labels"] = [np.concatenate(true_labels)]
            df_metric["true_labels_folds"] = [true_labels]
            df_metric["predicted_labels"] = [np.concatenate(predicted_labels)]
            df_metric["predicted_labels_folds"] = [predicted_labels]
            df_metric["train_indices"] = [np.concatenate(train_indices)]
            df_metric["train_indices_folds"] = [train_indices]
            df_metric["test_indices"] = [np.concatenate(test_indices)]
            df_metric["test_indices_folds"] = [test_indices]

            scoring = self.scoring
            if isinstance(scoring, str):
                scoring = [scoring]
            for score_key in scoring:
                key = f"test_{score_key}"
                test_scores = self.param_searches[param_key][key]
                df_metric[f"mean_{key}"] = np.mean(test_scores)
                df_metric[f"std_{key}"] = np.std(test_scores)
                df_metric[[f"{key}_fold_{i}" for i in range(len(test_scores))]] = list(test_scores)

            df_metric = df_metric.set_index(list(df_metric.columns)[: len(param_dict)])
            list_metric_summary.append(df_metric)

        metric_summary = pd.concat(list_metric_summary)

        if additional_metrics is not None:
            metric_summary = self.compute_additional_metrics(
                metric_summary, metrics=additional_metrics, pos_label=pos_label
            )

        return metric_summary

    def export_pipeline_score_results(self, file_path: path_t) -> None:
        """Export pipeline score results as csv file.

        Parameters
        ----------
        file_path : :class:`~pathlib.Path` or str
            file path to export

        """
        file_path = Path(file_path)
        _assert_file_extension(file_path, ".csv")
        self.results.to_csv(file_path)

    def export_metric_summary(self, file_path: path_t) -> None:
        """Export performance metric summary as csv file.

        Parameters
        ----------
        file_path : :class:`~pathlib.Path` or str
            file path to export

        """
        file_path = Path(file_path)
        _assert_file_extension(file_path, ".csv")
        self.metric_summary().to_csv(file_path, sep=";")

    def best_estimator_summary(self) -> pd.DataFrame:
        """Return a dataframe with the `best estimator` instances of all pipeline combinations for each fold.

        Each entry of the dataframe is a list of :class:`~sklearn.pipeline.Pipeline` objects whe returned the .

        Returns
        -------
        :class:`~pandas.DataFrame`
            dataframe with `best estimator` instances

        """
        best_estimator_list = []
        for param_key, param_value in self.param_searches.items():
            param_dict = {f"pipeline_{key}": val for key, val in param_key}
            df_be = pd.DataFrame(param_dict, index=[0])
            df_be["best_estimator"] = _PipelineWrapper(param_value["best_estimator"])
            df_be = df_be.set_index(list(df_be.columns)[:-1])
            best_estimator_list.append(df_be)

        return pd.concat(best_estimator_list)

    @functools.lru_cache(maxsize=5)  # noqa: B019
    def mean_pipeline_score_results(self) -> pd.DataFrame:
        """Compute mean score results for each pipeline combination and hyperparameter combination.

        Returns
        -------
        :class:`~pandas.DataFrame`
            dataframe with mean score results for each pipeline combination and each parameter combination,
            sorted by the highest mean score. The column ``("n_outer_folds", "count")`` contains the number of
            distinct outer folds each candidate was evaluated in.

        Notes
        -----
        Hyperparameter combinations are identified by their actual hyperparameters within each pipeline. Scores are
        only averaged over the outer folds in which the **same** candidate was evaluated, each fold contributing
        once (also if the candidate was drawn repeatedly). With a
        :class:`~sklearn.model_selection.RandomizedSearchCV`, a candidate may be missing in some outer folds; its
        mean and standard deviation then cover fewer folds, as shown by ``("n_outer_folds", "count")``.
        Repeated draws of a candidate are averaged within each outer fold first, so that every outer fold has the same
        weight in the mean and standard deviation over folds. Results loaded from csv files are identified when
        loading (see :meth:`from_csv`); if that was not possible, this function raises a ``ValueError``.

        The pipeline with the highest "mean over the mean test scores" does not necessarily correspond to the
        best-performing pipeline as returned by
        :func:`~biopsykit.classification.model_selection.SklearnPipelinePermuter.metric_summary` or
        :func:`~biopsykit.classification.model_selection.SklearnPipelinePermuter.best_estimator_summary` because the
        best-performing pipelines are determined by averaging the `best_estimator` instances, as determined by
        `scikit-learn` over all folds. Hence, all `best_estimator` instances can have a **different** set of
        hyperparameters.

        This function should only be used if you want to gain a deeper understanding of the different hyperparameter
        combinations and their performance. If you want to get the best-performing pipeline(s) to report in a paper,
        use :func:`~biopsykit.classification.model_selection.SklearnPipelinePermuter.metric_summary` or
        :func:`~biopsykit.classification.model_selection.SklearnPipelinePermuter.best_estimator_summary` instead.

        """
        self._check_candidate_ids()
        per_fold = _per_candidate_fold(self.pipeline_score_results())
        cols_scoring = [col for col in per_fold.columns if _SCORE_COLUMNS.match(str(col))]
        group_levels = list(per_fold.index.names[:-1])
        score_summary_mean = per_fold[cols_scoring].groupby(level=group_levels).agg(["mean", "std"])
        n_folds = per_fold.groupby(level=group_levels).size()
        score_summary_mean[("n_outer_folds", "count")] = n_folds.reindex(score_summary_mean.index).to_numpy()
        return score_summary_mean.sort_values(by=(f"mean_test_{self.refit}", "mean"), ascending=False)

    def _check_candidate_ids(self) -> None:
        """Raise a ``ValueError`` if the ids of the results do not reliably identify hyperparameter candidates."""
        error = getattr(self, "_candidate_ids_error", None)
        if error is None and "draw_position" not in self.pipeline_score_results().columns:
            # e.g., cached results of an earlier version, whose ids are row positions
            error = (
                "The hyperparameter candidates of the results cannot be identified reliably because they stem from "
                "an earlier version (column `draw_position` is missing). Load them again with `from_csv()` or fit "
                "the permuter again."
            )
        if error:
            raise ValueError(error)

    def best_hyperparameter_pipeline(self) -> pd.DataFrame:
        """Return the evaluation results for the pipeline with the best-performing hyperparameter set.

        This returns the pipeline with the **unique** hyperparameter combination that achieved
        the highest mean score over all outer folds. Only candidates that were evaluated in **every** outer fold of
        their pipeline with a finite score are considered (candidates are matched by their actual hyperparameters,
        pipelines are never mixed). The result has one row per outer fold; repeated draws of the candidate within a
        fold are averaged, consistent with
        :func:`~biopsykit.classification.model_selection.SklearnPipelinePermuter.mean_pipeline_score_results`.

        Notes
        -----
        This `best pipeline` does not necessarily correspond to the overall best-performing pipeline as returned by
        :func:`~biopsykit.classification.model_selection.SklearnPipelinePermuter.metric_summary` or
        :func:`~biopsykit.classification.model_selection.SklearnPipelinePermuter.best_estimator_summary` because the
        best-performing pipelines are determined by averaging the `best_estimator` instances, as determined by
        `scikit-learn` over all folds. Hence, all `best_estimator` instances can have a **different** set of
        hyperparameters. This function returns the pipeline with the **unique** hyperparameter combination that
        achieved the highest mean score over all outer folds.

        This function should only be used if you want to gain a deeper understanding of the different hyperparameter
        combinations and their performance. If you want to get the best-performing pipeline(s) to report in a paper,
        use :func:`~biopsykit.classification.model_selection.SklearnPipelinePermuter.metric_summary` or
        :func:`~biopsykit.classification.model_selection.SklearnPipelinePermuter.best_estimator_summary` instead.


        Returns
        -------
        :class:`~pandas.DataFrame`
            dataframe with the evaluation results of the best pipeline over all outer folds

        Raises
        ------
        ValueError
            if no hyperparameter combination was evaluated with a finite score in every outer fold of its pipeline,
            or if the candidates of the results cannot be identified reliably

        """
        self._check_candidate_ids()
        per_fold = _per_candidate_fold(self.pipeline_score_results())
        score_summary_mean = self.mean_pipeline_score_results()
        group_levels = list(per_fold.index.names[:-1])
        pipeline_levels = list(per_fold.index.names[:-2])
        # candidates of a pipeline are all evaluated on the same outer folds: count distinct folds per pipeline
        n_total = per_fold.index.to_frame(index=False).groupby(pipeline_levels)[per_fold.index.names[-1]].nunique()
        totals = n_total.reindex(score_summary_mean.index.droplevel(-1)).to_numpy()
        # require a finite refit score in every outer fold (pandas skips NaN, and inf would dominate any mean)
        refit_col = f"mean_test_{self.refit}"
        n_finite = np.isfinite(per_fold[refit_col]).groupby(level=group_levels).sum()
        n_finite = n_finite.reindex(score_summary_mean.index).to_numpy()
        is_complete = (score_summary_mean[("n_outer_folds", "count")].to_numpy() == totals) & (n_finite == totals)
        complete = score_summary_mean[is_complete]
        if len(complete) == 0:
            raise ValueError(
                "No hyperparameter combination has a finite score in every outer fold of its pipeline. "
                "This can happen with a randomized search that draws different candidates in each outer fold. "
                "Increase the number of sampled candidates or use `mean_pipeline_score_results()` to inspect "
                "partially evaluated candidates."
            )
        return per_fold.loc[complete.index[0]].dropna(how="all", axis=1)

    @staticmethod
    def _check_missing_params(
        model_dict: dict[str, dict[str, BaseEstimator]],
        param_dict: dict[str, Sequence[dict[str, Any]] | dict[str, Any] | None],
    ):
        for _category, estimator_dict in model_dict.items():
            if not set(estimator_dict.keys()).issubset(set(param_dict.keys())):
                missing_params = list(set(estimator_dict.keys()) - set(param_dict.keys()))
                raise ValueError(f"Some estimators are missing parameters: {missing_params}")

    def metric_summary_to_latex(
        self,
        data: pd.DataFrame | None = None,
        metrics: Sequence[str] | None = None,
        pipeline_steps: Sequence[str] | None = None,
        si_table_format: str | None = None,
        highlight_best: str | bool | None = None,
        **kwargs,
    ) -> str:
        """Return a latex table with the performance metrics of the pipeline combinations.

        By default, this function uses the attribute of the ``SklearnPipelinePermuter`` instance.
        If the ``data`` parameter is set, the function uses the dataframe passed as argument.

        Metrics are converted to percent, unless the permuter was fitted with a regression scoring metric
        (e.g., ``"neg_mean_absolute_error"``), in which case they are reported in their original units.

        Parameters
        ----------
        data : :class:`~pandas.DataFrame`, optional
            dataframe with performance metrics if custom data should be used or ``None`` to use the attribute of the
            ``SklearnPipelinePermuter`` instance. Default: ``None``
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
        kwargs.setdefault("clines", "skip-last;data")
        kwargs.setdefault("hrules", True)
        kwargs.setdefault("position", "ht!")
        kwargs.setdefault("position_float", "centering")
        kwargs.setdefault("siunitx", True)
        if si_table_format is None:
            si_table_format = "table-format = 2.1(2)"

        if data is None:
            data = self.metric_summary()
        metric_summary = data.copy()

        if pipeline_steps is None:
            if isinstance(metric_summary.index, pd.MultiIndex):
                pipeline_steps = list(metric_summary.index.names)
            else:
                pipeline_steps = [metric_summary.index.name]

        if metrics is None:
            metrics = metric_summary.filter(like="mean_test").columns
            # extract metric names
            metrics = [m.split("_")[2:] for m in metrics]
            metrics = ["_".join(m) for m in metrics]

        levels_to_drop = [step for step in metric_summary.index.names if step not in pipeline_steps]
        metric_summary = metric_summary.droplevel(levels_to_drop)
        metric_summary = metric_summary.rename(index=clf_map)

        list_metric_summary = []
        for metric in metrics:
            list_metric_summary.append(metric_summary.filter(regex=f"(mean|std)_test_{metric}"))

        metric_summary = pd.concat(list_metric_summary, axis=1)

        if not _is_regression_scoring(self.scoring):
            # convert to percent (regression metrics, such as errors in ms, are kept in their original units)
            metric_summary = metric_summary * 100
        metric_summary_export = metric_summary.copy()

        for metric in metrics:
            mean_test = f"mean_test_{metric}"
            std_test = f"std_test_{metric}"
            m_sd = metric_summary_export.apply(
                lambda x, m_t=mean_test, std_t=std_test: rf"{x[m_t]:.2f}({x[std_t]:.2f})", axis=1
            )
            metric_summary_export = metric_summary_export.assign(**{metric: m_sd})
        metric_summary_export = metric_summary_export[metrics].copy()

        if isinstance(metric_summary_export.index, pd.MultiIndex):
            metric_summary_export.index = metric_summary_export.index.rename(pipeline_step_map)
        metric_summary_export = metric_summary_export.rename(columns=metric_map)

        kwargs.setdefault("column_format", self._format_latex_column_format(metric_summary_export))

        styler = metric_summary_export.style
        styler = self._highlight_best(metric_summary, styler, highlight_best, metric_summary_export)

        metric_summary_tex = styler.to_latex(**kwargs)
        metric_summary_tex = self._apply_latex_code_correction(metric_summary_tex, si_table_format)
        return metric_summary_tex

    @staticmethod
    def _format_latex_column_format(data: pd.DataFrame):
        column_format = "l" * data.index.nlevels
        if isinstance(data.columns, pd.MultiIndex):
            ncols = len(data.columns)
            ncols_last_level = len(data.columns.get_level_values(-1).unique())
            column_format += ("S" * ncols_last_level + "|") * (ncols // ncols_last_level)
            # remove the last "|"
            column_format = column_format[:-1]
        else:
            column_format += "S" * len(data.columns)
        return column_format

    @staticmethod
    def _apply_latex_code_correction(table: str, si_table_format: str) -> str:
        if si_table_format is not None:
            table = re.sub(r"(\\begin\{tabular\})", r"\\sisetup{" + si_table_format + r"}\n\n\1", table)
        return table

    def to_pickle(self, file_path: path_t) -> None:
        """Export the current instance as a pickle file.

        Parameters
        ----------
        file_path : :class:`~pathlib.Path` or str
            file path to export

        """
        file_path = Path(file_path)
        _assert_file_extension(file_path, ".pkl")
        with file_path.open(mode="wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def from_pickle(file_path: path_t) -> "SklearnPipelinePermuter":
        """Import a ``SklearnPipelinePermuter`` instance from a pickle file.

        Parameters
        ----------
        file_path : :class:`~pathlib.Path` or str
            file path to import

        Returns
        -------
        :class:`~biopsykit.classification.model_selection.SklearnPipelinePermuter`
            ``SklearnPipelinePermuter`` instance

        """
        file_path = Path(file_path)
        _assert_file_extension(file_path, ".pkl")
        with file_path.open(mode="rb") as f:
            permuter = pickle.load(f)
        results = getattr(permuter, "_results", None)
        if results is not None and "draw_position" not in results.columns and permuter.param_searches:
            # results of earlier versions use row positions as ids: recompute them from the stored raw searches,
            # but only if the cached results stem from these searches (note: setting `results` marks them as set)
            fitted = {tuple(name for _, name in key) for key in permuter.param_searches}
            cached = set(zip(*[results.index.get_level_values(n) for n in results.index.names[:-2]], strict=True))
            if cached == fitted:
                permuter.results = None
        return permuter

    def update_permuter(
        self,
        model_dict: dict[str, dict[str, BaseEstimator]] | None = None,
        param_dict: dict[str, Any] | None = None,
        hyper_search_dict: dict[str, dict[str, Any]] | None = None,
    ) -> Self:
        """Update the ``SklearnPipelinePermuter`` instance with new model and parameter dictionaries.

        Parameters
        ----------
        model_dict : dict, optional
            dictionary with model classes for each pipeline step
        param_dict : dict, optional
            dictionary with parameter grids for each pipeline step
        hyper_search_dict : dict, optional
            dictionary with hyperparameter search settings for each estimator

        Returns
        -------
        :class:`~biopsykit.classification.model_selection.SklearnPipelinePermuter`
            updated ``SklearnPipelinePermuter`` instance

        """
        permuter = SklearnPipelinePermuter(model_dict, param_dict, hyper_search_dict)
        return SklearnPipelinePermuter._merge_permuter_params(self, permuter)

    @classmethod
    def _merge_permuter_params(cls, permuter_01: Self, permuter_02: Self):
        # merge model dicts
        permuter_01.models = merge_nested_dicts(permuter_01.models, permuter_02.models)
        # merge hyperparameter search dicts
        permuter_01.hyper_search_dict = merge_nested_dicts(permuter_01.hyper_search_dict, permuter_02.hyper_search_dict)

        # merge hyperparameter dicts
        permuter_01.param_searches = merge_nested_dicts(permuter_01.param_searches, permuter_02.param_searches)
        permuter_01.params = merge_nested_dicts(permuter_01.params, permuter_02.params)

        # merge model combinations
        permuter_01.model_combinations += permuter_02.model_combinations
        permuter_01.model_combinations = list(set(permuter_01.model_combinations))

        return permuter_01

    @staticmethod
    def _merge_candidate_ids(results: pd.DataFrame, sources: Sequence[Self]) -> tuple[pd.DataFrame, str | None]:
        """Re-assign candidate ids of merged results, or return the reason why this is not possible.

        If the candidates cannot be identified, ``draw_position`` is removed, so that exported results are not
        trusted when they are loaded again.
        """
        generic = "The hyperparameter candidates of the merged results cannot be identified reliably."
        errors = [e for e in (getattr(s, "_candidate_ids_error", None) for s in sources) if e]
        error = errors[0] if errors else None
        params = None
        if error is None and "draw_position" in results.columns and "params" in results.columns:
            params = [p if isinstance(p, dict) else _parse_params_text(p) for p in results["params"]]
            if results["draw_position"].isna().any() or any(p is None for p in params):
                params = None
        if error is None and params is None:
            error = generic
        if error is not None:
            return results.drop(columns="draw_position", errors="ignore"), error
        return _assign_candidate_ids(results, [_params_key(p) for p in params]), None

    @classmethod
    def merge_permuter_instances(cls, permuter: Sequence[Self] | Sequence[path_t]) -> Self:
        """Merge two (or more) :class:`~biopsykit.classification.model_selection.SklearnPipelinePermuter` instances.

        This function expects at least two ``SklearnPipelinePermuter`` instances to merge. The function first performs
        a deep copy of the first instance and then merges all attributes of the remaining ``permuter`` instance with
        the copy. The ``permuter`` instances passed to this function are not modified.

        Parameters
        ----------
        permuter : list of :class:`~biopsykit.classification.model_selection.SklearnPipelinePermuter` instances or
                    list of file paths to pickled `SklearnPipelinePermuter` instances

        Returns
        -------
        :class:`~biopsykit.classification.model_selection.SklearnPipelinePermuter`
            merged ``SklearnPipelinePermuter`` instance

        """
        # ensure that permuter contains at least two instances
        if len(permuter) < 2:
            raise ValueError("At least two SklearnPipelinePermuter instances must be passed to this function.")

        if all(isinstance(p, str | Path) for p in permuter):
            permuter = [cls.from_pickle(p) for p in permuter]

        # make deep copy of first instance
        base_permuter = deepcopy(permuter[0])

        for p in tqdm(permuter[1:]):
            if base_permuter.scoring != p.scoring:
                raise ValueError(
                    f"Cannot merge permuter instances with different scoring functions: "
                    f"{base_permuter.scoring} vs. {p.scoring}"
                )
            if base_permuter.refit != p.refit:
                raise ValueError(
                    f"Cannot merge permuter instances with different refit options: {base_permuter.refit} vs. {p.refit}"
                )

            # materialize the results of both instances before the searches are merged (otherwise the results of
            # `base_permuter` would already include the searches of `p` and rows would be duplicated or lost)
            base_results = base_permuter.results
            p_results = p.results
            SklearnPipelinePermuter._merge_permuter_params(base_permuter, p)

            # merge results dataframes (all rows are kept, repeated draws are handled when summarizing)
            results_concat = pd.concat([base_results, p_results], axis=0)
            # ids are only unique within each permuter, so identify the candidates of the merged results again
            results_concat, error = SklearnPipelinePermuter._merge_candidate_ids(results_concat, [base_permuter, p])
            base_permuter._candidate_ids_error = error
            base_permuter.results = results_concat
            # results of this instance may have been cached before the merge
            cls.pipeline_score_results.cache_clear()
            cls.mean_pipeline_score_results.cache_clear()

        return base_permuter

    @staticmethod
    def _apply_score(row: pd.Series, score_func, pos_label: str):
        true_labels_folds = row.iloc[0]
        predicted_labels_folds = row.iloc[1]

        kwargs = {}
        params = signature(score_func).parameters
        if "pos_label" in params:
            kwargs["pos_label"] = pos_label
        if "zero_division" in params:
            kwargs["zero_division"] = 0

        scores = [
            score_func(true_labels, predicted_labels, **kwargs)
            for true_labels, predicted_labels in zip(true_labels_folds, predicted_labels_folds, strict=True)
        ]
        return pd.Series(scores)

    def compute_additional_metrics(self, metric_summary: pd.DataFrame, metrics: str_t, pos_label: str) -> pd.DataFrame:
        """Compute additional classification metrics.

        Parameters
        ----------
        metric_summary : :class:`~pandas.DataFrame`
            metric summary from :meth:`~biopsykit.classification.model_selection.SklearnPipelinePermuter.metric_summary`
        metrics : str or list of str
            metric(s) to compute
        pos_label : str
            positive label for binary classification

        Returns
        -------
        :class:`~pandas.DataFrame`
            metric summary with additional metrics computed

        """
        if isinstance(metrics, str):
            metrics = [metrics]
        metric_slice = metric_summary[["true_labels_folds", "predicted_labels_folds"]].copy()
        metric_out = {}
        score_funcs = dict(getmembers(sklearn.metrics))
        for metric in metrics:
            if metric.endswith("_score"):
                score_name = metric
                # strip '_score' suffix from metric name for column name
                metric = metric.replace("_score", "")  # noqa: PLW2901
            else:
                # name for calling sklearn metric function
                score_name = metric + "_score"

            if score_name in score_funcs:
                score_func = score_funcs[score_name]
            else:
                raise ValueError(f"Metric '{metric}' not found.")

            metric_out[metric] = metric_slice.apply(self._apply_score, args=(score_func, pos_label), axis=1)
        metric_out = pd.concat(metric_out, names=["score", "folds"], axis=1)

        metric_out = metric_out.stack(["score", "folds"], future_stack=True)
        metric_out = metric_out.groupby(metric_out.index.names[:-1]).agg(
            [("mean", functools.partial(np.mean)), ("std", functools.partial(np.std))]
        )

        metric_out = metric_out.unstack("score").sort_index(axis=1, level="score")
        metric_out.columns = metric_out.columns.map("_test_".join)
        metric_summary = metric_summary.join(metric_out)

        # resort columns so that all "mean_test_*" and "std_test_*" columns are at the end
        cols = list(metric_summary.filter(regex="^(?!mean_test_|std_test_).*$").columns)
        cols += list(metric_summary.filter(regex="^(mean_test_|std_test_).*$").columns)
        metric_summary = metric_summary[cols]

        return metric_summary

    @staticmethod
    def _highlight_best(metric_summary, styler, highlight_best, metric_summary_export):
        if isinstance(highlight_best, str):
            max_metric = metric_summary[f"mean_test_{highlight_best}"].idxmax()
            # get index of max metric
            max_metric = metric_summary_export.index.get_loc(max_metric)
            styler = styler.highlight_max(subset=metric_map[highlight_best], props="bfseries: ;")
            # get maximum of metric_summary
            # make index bold
            styler = styler.apply_index(lambda x: np.where(x.index == max_metric, "bfseries: ;", ""))
        elif isinstance(highlight_best, bool) and highlight_best:
            styler = styler.highlight_max(props="bfseries: ;")
        return styler
