"""Tests for the hyperparameter candidate identity in ``SklearnPipelinePermuter`` reports."""

import csv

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
    with pytest.raises(ValueError, match="finite score in every outer fold"):
        permuter.best_hyperparameter_pipeline()


@pytest.mark.parametrize("a_fold_0", [[(A, 0.99), (A, 0.01)], [(A, 0.01), (A, 0.99)]])
def test_repeated_draws_are_averaged_within_the_fold_first(a_fold_0):
    # A: fold 0 mean .5 (two draws), fold 1 .51 -> .505 regardless of draw order; B (.65) wins over A
    permuter = _permuter({"m": [[*a_fold_0, (B, 0.65)], [(A, 0.51), (B, 0.65)]]})
    res = permuter.pipeline_score_results()
    assert len(res) == 5  # every raw draw is kept
    assert sorted(res["draw_position"].tolist()) == [0, 0, 1, 1, 2]
    summary = _mean_by_label(permuter)
    assert summary[("m", "A")][0] == pytest.approx(0.505)
    assert summary[("m", "A")][1] == pytest.approx(np.std([0.5, 0.51], ddof=1))
    assert summary[("m", "A")][2] == 2
    best = permuter.best_hyperparameter_pipeline()
    assert {p["c"] for p in best["params"]} == {"B"}
    assert len(best) == 2
    # one row per fold, consistent with the within-fold summary


def test_best_returns_one_averaged_row_per_fold_for_repeated_draws():
    permuter = _permuter({"m": [[(A, 0.99), (A, 0.01)], [(A, 0.51)]]})
    best = permuter.best_hyperparameter_pipeline()
    assert best["mean_test_accuracy"].tolist() == pytest.approx([0.5, 0.51])


def test_param_columns_do_not_enter_score_aggregation():
    cv = [_cv_results([(A, 0.9)]), _cv_results([(A, 0.7)])]
    for r in cv:
        r["param_max_train_size"] = [5]
        r["param_test_size"] = [0.2]
    permuter = SklearnPipelinePermuter()
    permuter.scoring = permuter.refit = "accuracy"
    permuter.param_searches[(("clf", "m"),)] = {"cv_results": cv}
    mean = permuter.mean_pipeline_score_results()
    assert not any("param_" in str(c[0]) for c in mean.columns)
    assert permuter.best_hyperparameter_pipeline()["param_max_train_size"].tolist() == [5, 5]


def test_closures_with_same_qualified_name_are_distinct_candidates():
    def make_kernel(scale):
        def kernel(x, y):
            return scale * x @ y.T

        return kernel

    k1, k2 = make_kernel(1.0), make_kernel(2.0)
    permuter = _permuter({"m": [[({"c": k1}, 0.9), ({"c": k2}, 0.1)], [({"c": k2}, 0.3), ({"c": k1}, 0.7)]]})
    mean = permuter.mean_pipeline_score_results()
    assert sorted(mean[("mean_test_accuracy", "mean")].tolist()) == pytest.approx([0.2, 0.8])


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_nonfinite_refit_scores_cannot_win(bad):
    permuter = _permuter({"m": [[(A, bad), (B, 0.5)], [(A, 0.9), (B, 0.6)]]})
    assert {p["c"] for p in permuter.best_hyperparameter_pipeline()["params"]} == {"B"}
    only_bad = _permuter({"m": [[(A, bad)], [(A, 0.9)]]})
    with pytest.raises(ValueError, match="finite score"):
        only_bad.best_hyperparameter_pipeline()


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
        with pytest.raises(ValueError, match="finite score in every outer fold"):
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
    with pytest.raises(ValueError, match="finite score"):
        only_nan.best_hyperparameter_pipeline()


def _write_csv(path, header, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


_LEGACY_HEADER = ["pipeline_clf", "parameter_combination_id", "outer_fold", "mean_test_accuracy", "params", "param_c"]


def _load_legacy(tmp_path, rows, header=None):
    path = tmp_path / "legacy.csv"
    _write_csv(path, header or _LEGACY_HEADER, rows)
    loaded = SklearnPipelinePermuter.from_csv(path, num_pipeline_steps=1)
    loaded.refit = "accuracy"
    return loaded


def test_legacy_csv_with_swapped_position_ids_and_numpy_reprs(tmp_path):
    rows = [
        ["m", 0, 0, 0.9, "{'c': np.float64(1.0), 'k': 'np.float64(1.0)', 'n': np.int64(3)}", 1.0],
        ["m", 1, 0, 0.6, "{'c': 2.0, 'k': 'x', 'n': 3}", 2.0],
        # fold 1: swapped positions and reordered keys
        ["m", 0, 1, 0.8, "{'n': 3, 'k': 'x', 'c': 2.0}", 2.0],
        ["m", 1, 1, 0.7, "{'n': np.int64(3), 'c': 1.0, 'k': 'np.float64(1.0)'}", 1.0],
    ]
    loaded = _load_legacy(tmp_path, rows)
    ids = loaded.results.reset_index().set_index(["outer_fold", "draw_position"])["parameter_combination_id"]
    assert ids.loc[(0, 0)] == ids.loc[(1, 1)] != ids.loc[(0, 1)] == ids.loc[(1, 0)]
    # same ids everywhere
    assert loaded.pipeline_score_results().index.equals(loaded.results.index)
    mean = loaded.mean_pipeline_score_results()
    assert sorted(mean[("mean_test_accuracy", "mean")].tolist()) == pytest.approx([0.7, 0.8])
    assert set(mean[("n_outer_folds", "count")]) == {2}
    best = loaded.best_hyperparameter_pipeline()
    assert best["mean_test_accuracy"].tolist() == pytest.approx([0.9, 0.7])


def test_legacy_csv_strings_are_preserved_verbatim(tmp_path):
    rows = [
        ["m", 0, 0, 0.9, "{'c': 'np.float64(1.0)'}", ""],
        ["m", 1, 0, 0.1, "{'c': np.float64(1.0)}", ""],
        ["m", 0, 1, 0.5, "{'c': np.float64(1.0)}", ""],
        ["m", 1, 1, 0.5, "{'c': 'np.float64(1.0)'}", ""],
    ]
    mean = _load_legacy(tmp_path, rows).mean_pipeline_score_results()
    assert sorted(mean[("mean_test_accuracy", "mean")].tolist()) == pytest.approx([0.3, 0.7])


def test_legacy_csv_without_params_column_uses_param_text(tmp_path):
    header = ["pipeline_clf", "parameter_combination_id", "outer_fold", "mean_test_accuracy", "param_c"]
    rows = [["m", 0, 0, 0.9, "A"], ["m", 1, 0, 0.6, "B"], ["m", 0, 1, 0.8, "B"], ["m", 1, 1, 0.7, "A"]]
    mean = _load_legacy(tmp_path, rows, header).mean_pipeline_score_results()
    assert sorted(mean[("mean_test_accuracy", "mean")].tolist()) == pytest.approx([0.7, 0.8])


def test_legacy_csv_with_unparsable_params_falls_back_to_param_text(tmp_path):
    rows = [
        ["m", 0, 0, 0.9, "{'c': SVC()}", "A"],
        ["m", 1, 0, 0.6, "{'c': <function f at 0x1>}", "B"],
        ["m", 0, 1, 0.8, "{'c': <function f at 0x1>}", "B"],
        ["m", 1, 1, 0.7, "{'c': SVC()}", "A"],
    ]
    mean = _load_legacy(tmp_path, rows).mean_pipeline_score_results()
    assert sorted(mean[("mean_test_accuracy", "mean")].tolist()) == pytest.approx([0.7, 0.8])


@pytest.mark.parametrize(
    "header, rows",
    [
        # no identity information at all
        (
            ["pipeline_clf", "parameter_combination_id", "outer_fold", "mean_test_accuracy"],
            [["m", 0, 0, 0.9], ["m", 0, 1, 0.8]],
        ),
        # missing params cells and no param_* columns
        (
            ["pipeline_clf", "parameter_combination_id", "outer_fold", "mean_test_accuracy", "params"],
            [["m", 0, 0, 0.9, "{'c': 'A'}"], ["m", 0, 1, 0.8, ""]],
        ),
        # missing params cell and empty param_* cell in the same row
        (_LEGACY_HEADER, [["m", 0, 0, 0.9, "{'c': 'A'}", "A"], ["m", 0, 1, 0.8, "", ""]]),
        # unparsable params without param_* columns
        (
            ["pipeline_clf", "parameter_combination_id", "outer_fold", "mean_test_accuracy", "params"],
            [["m", 0, 0, 0.9, "{'c': Thing()}"], ["m", 0, 1, 0.8, "{'c': Thing()}"]],
        ),
    ],
)
def test_ambiguous_legacy_csv_is_rejected_for_grouping(tmp_path, header, rows):
    loaded = _load_legacy(tmp_path, rows, header)
    assert len(loaded.results) == 2  # raw results stay available
    with pytest.raises(ValueError, match="cannot be identified"):
        loaded.mean_pipeline_score_results()
    with pytest.raises(ValueError, match="cannot be identified"):
        loaded.best_hyperparameter_pipeline()


def test_csv_export_keeps_every_draw_and_ids_survive_roundtrip(tmp_path):
    permuter = _permuter({"m": [[(A, 0.99), (A, 0.01), (B, 0.65)], [(B, 0.65), (A, 0.51)]]})
    path = tmp_path / "res.csv"
    permuter.export_pipeline_score_results(path)
    loaded = SklearnPipelinePermuter.from_csv(path, num_pipeline_steps=1)
    loaded.refit = "accuracy"
    assert len(loaded.results) == 5
    assert loaded.results.index.tolist() == permuter.results.index.tolist()
    pd.testing.assert_frame_equal(loaded.mean_pipeline_score_results(), permuter.mean_pipeline_score_results())


def test_ambiguous_csv_is_not_trusted_after_reexport(tmp_path):
    header = ["pipeline_clf", "parameter_combination_id", "outer_fold", "mean_test_accuracy"]
    loaded = _load_legacy(tmp_path, [["m", 0, 0, 0.9], ["m", 0, 1, 0.8]], header)
    assert "draw_position" not in loaded.results.columns
    out = tmp_path / "out.csv"
    loaded.export_pipeline_score_results(out)
    reloaded = SklearnPipelinePermuter.from_csv(out, num_pipeline_steps=1)
    reloaded.refit = "accuracy"
    with pytest.raises(ValueError, match="cannot be identified"):
        reloaded.mean_pipeline_score_results()


def test_cached_legacy_results_without_draw_position_are_rejected():
    permuter = SklearnPipelinePermuter()
    permuter.refit = "accuracy"
    index = pd.MultiIndex.from_tuples(
        [("m", 0, 0), ("m", 1, 1)], names=["pipeline_clf", "parameter_combination_id", "outer_fold"]
    )
    permuter.results = pd.DataFrame({"mean_test_accuracy": [0.9, 0.8], "params": [A, B]}, index=index)
    with pytest.raises(ValueError, match="cannot be identified"):
        permuter.best_hyperparameter_pipeline()


def test_merge_keeps_pipelines_with_equal_params_separate_and_reidentifies_candidates():
    p1 = _permuter({"m1": [[(A, 0.9), (B, 0.6)], [(A, 0.7), (B, 0.8)]]})
    p2 = _permuter({"m2": [[(B, 0.2), (A, 0.4)], [(B, 0.4), (A, 0.6)]]})
    for p in (p1, p2):
        p.pipeline_score_results()
    merged = SklearnPipelinePermuter.merge_permuter_instances([p1, p2])
    mean = merged.mean_pipeline_score_results()
    by_pipeline = mean[("n_outer_folds", "count")].groupby(level="pipeline_clf").agg(["size", "min"])
    assert by_pipeline.to_dict("index") == {"m1": {"size": 2, "min": 2}, "m2": {"size": 2, "min": 2}}
    assert merged.best_hyperparameter_pipeline()["mean_test_accuracy"].tolist() == pytest.approx([0.9, 0.7])


def test_merge_with_ambiguous_source_does_not_become_valid(tmp_path):
    header = ["pipeline_clf", "parameter_combination_id", "outer_fold", "mean_test_accuracy"]
    bad = _load_legacy(tmp_path, [["x", 0, 0, 0.9], ["x", 0, 1, 0.8]], header)
    bad.scoring = "accuracy"
    good = _permuter({"m": [[(A, 0.9)], [(A, 0.7)]]})
    merged = SklearnPipelinePermuter.merge_permuter_instances([good, bad])
    with pytest.raises(ValueError, match="cannot be identified"):
        merged.mean_pipeline_score_results()


@pytest.mark.parametrize("precompute", [True, False])
def test_merge_keeps_every_raw_draw(precompute):
    p1 = _permuter({"m1": [[(A, 0.99), (A, 0.01), (B, 0.65)], [(A, 0.51), (B, 0.65)]]})
    p2 = _permuter({"m2": [[(A, 0.2)], [(A, 0.4)]]})
    if precompute:
        p1.pipeline_score_results()
        p2.pipeline_score_results()
    merged = SklearnPipelinePermuter.merge_permuter_instances([p1, p2])
    res = merged.results
    assert len(res) == 7
    assert res.groupby(level="pipeline_clf").size().to_dict() == {"m1": 5, "m2": 2}
    summary = _mean_by_label(merged)
    assert summary[("m1", "A")][0] == pytest.approx(0.505)
    assert summary[("m1", "B")][0] == pytest.approx(0.65)
    assert summary[("m2", "A")][0] == pytest.approx(0.3)
    best = merged.best_hyperparameter_pipeline()
    assert {p["c"] for p in best["params"]} == {"B"}
    assert best["mean_test_accuracy"].tolist() == [0.65, 0.65]


def test_merge_is_not_masked_by_cached_summaries():
    p1 = _permuter({"m1": [[(A, 0.9)], [(A, 0.7)]]})
    p2 = _permuter({"m2": [[(A, 0.1)], [(A, 0.3)]]})
    assert len(p1.mean_pipeline_score_results()) == 1  # fills the lru_cache of the source
    merged = SklearnPipelinePermuter.merge_permuter_instances([p1, p2])
    assert len(merged.mean_pipeline_score_results()) == 2


def test_csv_rows_with_unparsable_params_do_not_degrade_parsable_rows(tmp_path):
    rows = [
        ["m", 0, 0, 0.9, "{'c': 1}", "1.0"],  # int 1 and float 1.0 share the text "1.0" in a mixed column
        ["m", 1, 0, 0.1, "{'c': 1.0}", "1.0"],
        ["m", 2, 0, 0.5, "{'c': Thing()}", "thing"],
        ["m", 0, 1, 0.3, "{'c': 1.0}", "1.0"],
        ["m", 1, 1, 0.7, "{'c': 1}", "1.0"],
        ["m", 2, 1, 0.5, "{'c': Thing()}", "thing"],
    ]
    loaded = _load_legacy(tmp_path, rows)
    mean = loaded.mean_pipeline_score_results()
    assert sorted(mean[("mean_test_accuracy", "mean")].tolist()) == pytest.approx([0.2, 0.5, 0.8])
    assert loaded.best_hyperparameter_pipeline()["mean_test_accuracy"].tolist() == pytest.approx([0.9, 0.7])


def test_csv_fallback_row_matching_parsed_text_is_rejected_but_other_pipelines_are_independent(tmp_path):
    ambiguous = [
        ["m", 0, 0, 0.9, "{'c': 1}", "1.0"],
        ["m", 1, 0, 0.1, "{'c': 1.0}", "1.0"],
        ["m", 2, 0, 0.97, "{'c': Thing()}", "1.0"],  # could be int 1 or float 1.0
    ]
    with pytest.raises(ValueError, match="cannot be identified"):
        _load_legacy(tmp_path, ambiguous).mean_pipeline_score_results()
    independent = [
        ["m1", 0, 0, 0.9, "{'c': 1}", "1.0"],
        ["m2", 0, 0, 0.5, "{'c': Thing()}", "1.0"],  # same text, but a different pipeline
        ["m1", 0, 1, 0.7, "{'c': 1}", "1.0"],
        ["m2", 0, 1, 0.5, "{'c': Thing()}", "1.0"],
    ]
    mean = _load_legacy(tmp_path, independent).mean_pipeline_score_results()
    assert len(mean) == 2
    assert set(mean[("n_outer_folds", "count")]) == {2}


def test_exported_ambiguous_merge_is_not_trusted_after_reload(tmp_path):
    header = ["pipeline_clf", "parameter_combination_id", "outer_fold", "mean_test_accuracy"]
    bad = _load_legacy(tmp_path, [["x", 0, 0, 0.9], ["x", 0, 1, 0.8]], header)
    bad.scoring = "accuracy"
    good = _permuter({"m": [[(A, 0.9)], [(A, 0.7)]]})
    merged = SklearnPipelinePermuter.merge_permuter_instances([good, bad])
    assert "draw_position" not in merged.results.columns
    out = tmp_path / "merged.csv"
    merged.export_pipeline_score_results(out)
    reloaded = SklearnPipelinePermuter.from_csv(out, num_pipeline_steps=1)
    reloaded.refit = "accuracy"
    with pytest.raises(ValueError, match="cannot be identified"):
        reloaded.mean_pipeline_score_results()


@pytest.mark.parametrize("bad_value", ["", "-1", "1.5", "x", "inf", "-inf"])
def test_invalid_draw_position_on_import_fails_closed(tmp_path, bad_value):
    permuter = _permuter({"m": [[(A, 0.9), (B, 0.6)], [(B, 0.8), (A, 0.7)]]})
    path = tmp_path / "res.csv"
    permuter.export_pipeline_score_results(path)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.loc[1, "draw_position"] = bad_value
    df.to_csv(path, index=False)
    loaded = SklearnPipelinePermuter.from_csv(path, num_pipeline_steps=1)
    loaded.refit = "accuracy"
    assert "draw_position" not in loaded.results.columns
    with pytest.raises(ValueError, match="cannot be identified"):
        loaded.best_hyperparameter_pipeline()


def test_legacy_fitted_pickle_is_recomputed_from_raw_searches(tmp_path):
    permuter = _permuter({"m": [[(A, 0.9), (B, 0.6)], [(B, 0.8), (A, 0.7)]]})
    res = permuter.pipeline_score_results().reset_index()
    names = list(permuter.results.index.names)
    res["parameter_combination_id"] = res["draw_position"]  # positional ids of the legacy version
    legacy = res.drop(columns="draw_position").set_index(names)
    permuter.results = legacy  # marks the cached results as set, as in old fitted objects
    path = tmp_path / "legacy.pkl"
    permuter.to_pickle(path)
    loaded = SklearnPipelinePermuter.from_pickle(path)
    assert "draw_position" in loaded.results.columns
    summary = _mean_by_label(loaded)
    assert summary[("m", "A")][0] == pytest.approx(0.8)
    assert summary[("m", "B")][0] == pytest.approx(0.7)


def test_legacy_result_only_pickle_is_rejected(tmp_path):
    permuter = SklearnPipelinePermuter()
    permuter.refit = "accuracy"
    index = pd.MultiIndex.from_tuples(
        [("m", 0, 0), ("m", 1, 1)], names=["pipeline_clf", "parameter_combination_id", "outer_fold"]
    )
    permuter.results = pd.DataFrame({"mean_test_accuracy": [0.9, 0.8], "params": [A, B]}, index=index)
    path = tmp_path / "legacy.pkl"
    permuter.to_pickle(path)
    with pytest.raises(ValueError, match="cannot be identified"):
        SklearnPipelinePermuter.from_pickle(path).mean_pipeline_score_results()


_STEP_HEADER = [*_LEGACY_HEADER, "param_step"]
_S1 = "{'c': 1, 'step': StandardScaler()}"
_S2 = "{'c': 1.0, 'step': StandardScaler()}"
_AMBIGUOUS_REPR_ROWS = [
    ["m", 0, 0, 0.9, _S1, "1.0", "StandardScaler()"],
    ["m", 1, 0, 0.2, _S2, "1.0", "StandardScaler()"],
    ["m", 0, 1, 0.4, _S2, "1.0", "StandardScaler()"],
    ["m", 1, 1, 0.8, _S1, "1.0", "StandardScaler()"],
]


def test_fallback_rows_with_different_original_params_for_same_text_are_rejected(tmp_path):
    loaded = _load_legacy(tmp_path, _AMBIGUOUS_REPR_ROWS, _STEP_HEADER)
    assert len(loaded.results) == 4  # raw rows are preserved
    with pytest.raises(ValueError, match="cannot be identified"):
        loaded.mean_pipeline_score_results()
    with pytest.raises(ValueError, match="cannot be identified"):
        loaded.best_hyperparameter_pipeline()


def test_fallback_rows_with_consistent_original_params_still_work(tmp_path):
    rows = [
        ["m", 0, 0, 0.9, _S1, "1.0", "StandardScaler()"],
        ["m", 1, 0, 0.2, "{'c': 2, 'step': StandardScaler()}", "2.0", "StandardScaler()"],
        ["m", 0, 1, 0.4, "{'c': 2, 'step': StandardScaler()}", "2.0", "StandardScaler()"],
        ["m", 1, 1, 0.8, _S1, "1.0", "StandardScaler()"],
    ]
    mean = _load_legacy(tmp_path, rows, _STEP_HEADER).mean_pipeline_score_results()
    assert sorted(mean[("mean_test_accuracy", "mean")].tolist()) == pytest.approx([0.3, 0.85])


def test_merge_of_rejected_csv_stays_rejected_after_reexport(tmp_path):
    bad = _load_legacy(tmp_path, _AMBIGUOUS_REPR_ROWS, _STEP_HEADER)
    bad.scoring = "accuracy"
    good = _permuter({"x": [[(A, 0.9)], [(A, 0.7)]]})
    merged = SklearnPipelinePermuter.merge_permuter_instances([good, bad])
    out = tmp_path / "merged.csv"
    merged.export_pipeline_score_results(out)
    reloaded = SklearnPipelinePermuter.from_csv(out, num_pipeline_steps=1)
    reloaded.refit = "accuracy"
    with pytest.raises(ValueError, match="cannot be identified"):
        reloaded.mean_pipeline_score_results()
