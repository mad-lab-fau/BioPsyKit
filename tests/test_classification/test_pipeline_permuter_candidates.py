"""Tests for the hyperparameter candidate identity in ``SklearnPipelinePermuter`` reports."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from biopsykit.classification.model_selection import SklearnPipelinePermuter


def _cv_results(candidates):
    """Build a minimal ``cv_results_`` dict from a list of ``(params, mean_test_score)`` tuples."""
    return {
        "mean_fit_time": [0.1] * len(candidates),
        "params": [p for p, _ in candidates],
        "param_c": [p.get("c", np.nan) for p, _ in candidates],
        "mean_test_accuracy": [s for _, s in candidates],
        "std_test_accuracy": [0.0] * len(candidates),
        "rank_test_accuracy": list(range(1, len(candidates) + 1)),
    }


def _permuter(searches):
    """Create a permuter from ``{pipeline_name: [fold_candidates, ...]}``."""
    permuter = SklearnPipelinePermuter()
    permuter.scoring = "accuracy"
    permuter.refit = "accuracy"
    for name, folds in searches.items():
        permuter.param_searches[(("clf", name),)] = {"cv_results": [_cv_results(f) for f in folds]}
    return permuter


A, B, C = {"c": "A"}, {"c": "B"}, {"c": "C"}


def _mean_by_label(permuter):
    """Return ``{label: (mean, std, n_folds)}`` of the mean summary, keyed by ``params["c"]`` of the candidate."""
    res = permuter.pipeline_score_results()
    mean = permuter.mean_pipeline_score_results()
    out = {}
    for (pipeline, cid), row in mean.iterrows():
        params = res.xs((pipeline, cid), level=("pipeline_clf", "parameter_combination_id"))["params"].iloc[0]
        out[(pipeline, params["c"])] = (
            row[("mean_test_accuracy", "mean")],
            row[("mean_test_accuracy", "std")],
            row[("n_outer_folds", "count")],
        )
    return out


def test_swapped_candidate_order_is_matched_by_hyperparameters():
    permuter = _permuter({"m": [[(A, 0.9), (B, 0.6)], [(B, 0.8), (A, 0.7)]]})
    summary = _mean_by_label(permuter)
    assert summary[("m", "A")][0] == pytest.approx(0.8)
    assert summary[("m", "B")][0] == pytest.approx(0.7)
    assert summary[("m", "A")][2] == summary[("m", "B")][2] == 2
    best = permuter.best_hyperparameter_pipeline()
    assert {p["c"] for p in best["params"]} == {"A"}
    assert sorted(best["mean_test_accuracy"]) == [0.7, 0.9]


def test_exact_std_for_matched_candidates():
    permuter = _permuter({"m": [[(A, 0.9), (B, 0.6)], [(B, 0.8), (A, 0.7)]]})
    mean = permuter.mean_pipeline_score_results()
    stds = sorted(mean[("mean_test_accuracy", "std")].tolist())
    assert stds == pytest.approx(sorted([np.std([0.9, 0.7], ddof=1), np.std([0.6, 0.8], ddof=1)]))


def test_partial_candidate_is_not_best_and_counts_are_reported():
    # C has the highest score but only exists in fold 0
    permuter = _permuter({"m": [[(A, 0.7), (C, 0.99)], [(A, 0.8), (B, 0.5)]]})
    mean = permuter.mean_pipeline_score_results()
    counts = mean[("n_outer_folds", "count")]
    assert sorted(counts.tolist()) == [1, 1, 2]
    assert mean.iloc[0][("mean_test_accuracy", "mean")] == pytest.approx(0.99)  # partial stays visible in summary
    best = permuter.best_hyperparameter_pipeline()
    assert {p["c"] for p in best["params"]} == {"A"}
    assert best["mean_test_accuracy"].mean() == pytest.approx(0.75)


def test_no_complete_candidate_raises():
    permuter = _permuter({"m": [[(A, 0.7)], [(B, 0.8)]]})
    with pytest.raises(ValueError, match="valid score in every outer fold"):
        permuter.best_hyperparameter_pipeline()


def test_repeated_draw_in_a_fold_is_not_overweighted():
    permuter = _permuter({"m": [[(A, 0.9), (A, 0.9), (B, 0.1)], [(A, 0.5), (B, 0.3)]]})
    mean = permuter.mean_pipeline_score_results()
    top = mean.iloc[0]
    assert top[("mean_test_accuracy", "mean")] == pytest.approx(0.7)
    assert top[("n_outer_folds", "count")] == 2
    assert len(permuter.pipeline_score_results()) == 4


def test_pipelines_are_not_mixed():
    permuter = _permuter(
        {
            "m1": [[(A, 0.9), (B, 0.6)], [(B, 0.8), (A, 0.7)]],
            "m2": [[(A, 0.1)], [(A, 0.3)]],
        }
    )
    mean = permuter.mean_pipeline_score_results()
    assert len(mean) == 3
    m2 = mean.xs("m2", level="pipeline_clf")
    assert m2[("mean_test_accuracy", "mean")].iloc[0] == pytest.approx(0.2)
    assert sorted(permuter.best_hyperparameter_pipeline()["mean_test_accuracy"]) == [0.7, 0.9]


def test_pipeline_without_complete_candidate_does_not_block_other_pipelines():
    permuter = _permuter({"m1": [[(A, 0.99)], [(B, 0.99)]], "m2": [[(A, 0.4)], [(A, 0.6)]]})
    best = permuter.best_hyperparameter_pipeline()
    assert sorted(best["mean_test_accuracy"]) == [0.4, 0.6]


def test_conditional_grids_dict_order_and_unhashable_values():
    c1 = {"clf__a": [1, 2], "clf__k": {"x": 1, "y": [3]}}
    c1_reordered = {"clf__k": {"y": [3], "x": 1}, "clf__a": [1, 2]}
    c2 = {"clf__a": [1, 2]}  # conditional grid: different key set
    arr = {"clf__w": np.array([1.0, 2.0])}
    permuter = _permuter({"m": [[(c1, 0.9), (c2, 0.2), (arr, 0.3)], [(c2, 0.4), (arr, 0.5), (c1_reordered, 0.7)]]})
    mean = permuter.mean_pipeline_score_results()
    assert len(mean) == 3
    assert set(mean[("n_outer_folds", "count")]) == {2}
    assert sorted(mean[("mean_test_accuracy", "mean")].tolist()) == pytest.approx([0.3, 0.4, 0.8])
    assert permuter.best_hyperparameter_pipeline()["mean_test_accuracy"].tolist() == [0.9, 0.7]


def test_grid_search_ids_and_scores_are_unchanged():
    folds = [[(A, 0.9), (B, 0.6), (C, 0.2)], [(A, 0.7), (B, 0.8), (C, 0.4)]]
    permuter = _permuter({"m": folds})
    res = permuter.pipeline_score_results()
    assert res.index.names == ["pipeline_clf", "parameter_combination_id", "outer_fold"]
    np.testing.assert_allclose(res["mean_test_accuracy"].to_numpy(), [0.9, 0.7, 0.6, 0.8, 0.2, 0.4])
    assert res.index.get_level_values("outer_fold").tolist() == [0, 1] * 3
    mean = permuter.mean_pipeline_score_results()
    assert mean[("mean_test_accuracy", "mean")].loc[("m", 0)] == pytest.approx(0.8)
    assert mean[("mean_test_accuracy", "mean")].loc[("m", 1)] == pytest.approx(0.7)


def test_csv_roundtrip_reidentifies_candidates(tmp_path):
    permuter = _permuter({"m": [[(A, 0.9), (B, 0.6)], [(B, 0.8), (A, 0.7)]]})
    path = tmp_path / "res.csv"
    permuter.export_pipeline_score_results(path)
    loaded = SklearnPipelinePermuter.from_csv(path, num_pipeline_steps=1)
    loaded.refit = "accuracy"  # from_csv does not restore the refit metric
    mean = loaded.mean_pipeline_score_results()
    assert sorted(mean[("mean_test_accuracy", "mean")].tolist()) == pytest.approx([0.7, 0.8])
    assert set(mean[("n_outer_folds", "count")]) == {2}


def test_randomized_search_fit_matches_candidates_across_folds():
    x, y = make_classification(n_samples=60, n_features=6, random_state=0)
    permuter = SklearnPipelinePermuter(
        model_dict={"scaler": {"StandardScaler": StandardScaler()}, "clf": {"SVC": SVC()}},
        param_dict={"StandardScaler": None, "SVC": {"C": [0.01, 0.1, 1, 10, 100], "gamma": ["scale", "auto"]}},
        hyper_search_dict={"SVC": {"search_method": "random", "n_iter": 4}},
        random_state=0,
    )
    permuter.fit(x, y, outer_cv=KFold(3), inner_cv=KFold(2), scoring="accuracy", use_cache=False, verbose=0)
    res = permuter.pipeline_score_results()
    mean = permuter.mean_pipeline_score_results()
    raw = [pd.DataFrame(r)["params"].tolist() for r in next(iter(permuter.param_searches.values()))["cv_results"]]
    distinct = {tuple(sorted(p.items())) for fold in raw for p in fold}
    assert len(mean) == len(distinct)
    assert mean[("n_outer_folds", "count")].max() <= 3
    # every id identifies exactly one parameter dict
    for _, group in res.groupby(level=["pipeline_scaler", "pipeline_clf", "parameter_combination_id"]):
        assert len({tuple(sorted(p.items())) for p in group["params"]}) == 1
    complete = mean[mean[("n_outer_folds", "count")] == 3]
    if len(complete):
        best = permuter.best_hyperparameter_pipeline()
        assert len({tuple(sorted(p.items())) for p in best["params"]}) == 1
        assert len(best) == 3
    else:
        with pytest.raises(ValueError, match="valid score in every outer fold"):
            permuter.best_hyperparameter_pipeline()


def test_gridsearch_fit_unchanged_ids():
    x, y = make_classification(n_samples=60, n_features=6, random_state=0)
    permuter = SklearnPipelinePermuter(
        model_dict={"clf": {"LogisticRegression": LogisticRegression(max_iter=200)}},
        param_dict={"LogisticRegression": {"C": [0.1, 1.0, 10.0]}},
        hyper_search_dict={"LogisticRegression": {"search_method": "grid"}},
        random_state=0,
    )
    permuter.fit(x, y, outer_cv=KFold(3), inner_cv=KFold(2), scoring="accuracy", use_cache=False, verbose=0)
    res = permuter.pipeline_score_results()
    assert sorted(res.index.get_level_values("parameter_combination_id").unique()) == [0, 1, 2]
    assert set(permuter.mean_pipeline_score_results()[("n_outer_folds", "count")]) == {3}


def test_int_and_float_hyperparameters_are_distinct_candidates():
    i, f = {"c": 1}, {"c": 1.0}
    permuter = _permuter({"m": [[(i, 0.9), (f, 0.1)], [(f, 0.3), ({"c": np.int64(1)}, 0.7)]]})
    mean = permuter.mean_pipeline_score_results()
    assert sorted(mean[("mean_test_accuracy", "mean")].tolist()) == pytest.approx([0.2, 0.8])
    permuter2 = _permuter({"m": [[({"c": np.float64(1.0)}, 0.5)], [({"c": 1.0}, 0.7)]]})
    assert permuter2.mean_pipeline_score_results()[("n_outer_folds", "count")].tolist() == [2]


def test_unknown_objects_with_equal_repr_are_not_conflated():
    class Thing:
        def __repr__(self):
            return "Thing()"

    t1, t2 = Thing(), Thing()
    permuter = _permuter({"m": [[({"c": t1}, 0.9), ({"c": t2}, 0.1)], [({"c": t2}, 0.5), ({"c": t1}, 0.7)]]})
    assert sorted(permuter.mean_pipeline_score_results()[("mean_test_accuracy", "mean")]) == pytest.approx([0.3, 0.8])


def test_nan_refit_score_cannot_win():
    permuter = _permuter({"m": [[(A, 0.9), (B, 0.5)], [(A, np.nan), (B, 0.6)]]})
    best = permuter.best_hyperparameter_pipeline()
    assert {p["c"] for p in best["params"]} == {"B"}
    only_nan = _permuter({"m": [[(A, 0.9)], [(A, np.nan)]]})
    with pytest.raises(ValueError, match="valid score"):
        only_nan.best_hyperparameter_pipeline()
