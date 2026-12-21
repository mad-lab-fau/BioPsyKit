"""Search unions and cache lifetime must not lose results or caller-owned files."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeClassifier

from biopsykit.classification.model_selection import SklearnPipelinePermuter


def permuter():
    return SklearnPipelinePermuter(
        {"clf": {"dummy": DummyClassifier()}},
        {"dummy": [{"strategy": ["most_frequent"]}, {"strategy": ["constant"], "constant": [1]}]},
    )


def test_all_parameter_grids_compete_within_each_inner_search():
    algo = permuter()
    algo.fit(
        np.arange(32).reshape(16, 2),
        np.tile([0, 0, 0, 1], 4),
        outer_cv=KFold(4),
        inner_cv=KFold(2),
        scoring="accuracy",
        use_cache=False,
        n_jobs=1,
        verbose=0,
    )
    result = next(iter(algo.param_searches.values()))
    assert len(result["cv_results"]) == 4
    assert all(len(fold["params"]) == 2 for fold in result["cv_results"])
    assert all(model.named_steps["clf"].strategy == "most_frequent" for model in result["best_estimator"])
    assert result["test_accuracy"] == pytest.approx([0.75] * 4)


def test_constructor_does_not_rewrite_params_or_unspecified_estimator_seeds():
    params = {"tree": {"max_depth": [1, 2]}}
    original = deepcopy(params)
    algo = SklearnPipelinePermuter({"clf": {"tree": DecisionTreeClassifier(random_state=23)}}, params)
    assert params == original
    assert algo.models["clf"]["tree"].random_state == 23


@pytest.mark.parametrize("fail", [False, True])
def test_cache_cleanup_preserves_caller_root_on_success_and_failure(tmp_path, monkeypatch, fail):
    root = tmp_path / "cache"
    root.mkdir()
    sentinel = root / "unrelated.txt"
    sentinel.write_text("preserve")
    locations = []

    def search(*args, **kwargs):
        location = Path(kwargs["pipeline"].memory.location)
        assert location.parent == root
        assert location.is_dir()
        locations.append(location)
        if fail:
            raise RuntimeError("fit failure")
        return {"test_accuracy": [1.0]}

    monkeypatch.setattr(
        "biopsykit.classification.model_selection.sklearn_pipeline_permuter.nested_cv_param_search", search
    )
    algo = permuter()
    kwargs = dict(
        outer_cv=KFold(2), inner_cv=KFold(2), scoring="accuracy", use_cache=True, cachedir_name=root, verbose=0
    )
    if fail:
        with pytest.raises(RuntimeError, match="fit failure"):
            algo.fit(np.zeros((4, 1)), np.zeros(4), **kwargs)
    else:
        algo.fit(np.zeros((4, 1)), np.zeros(4), **kwargs)
    assert sentinel.read_text() == "preserve"
    assert locations and not any(location.exists() for location in locations)
    assert list(root.iterdir()) == [sentinel]


def _multi_step_permuter():
    from sklearn.feature_selection import SelectKBest

    return SklearnPipelinePermuter(
        {"reduce_dim": {"kbest": SelectKBest()}, "clf": {"tree": DecisionTreeClassifier()}},
        {
            "kbest": [{"k": [1, 2]}, {"k": [3, 4]}],
            "tree": [{"max_depth": [1, 2]}, {"max_depth": [3, 4]}],
        },
        hyper_search_dict={"tree": {"search_method": "random", "n_iter": 2}},
        random_state=3,
    )


def _fit_multi_step(algo):
    from sklearn.datasets import load_iris
    from sklearn.model_selection import StratifiedKFold

    x, y = load_iris(return_X_y=True)
    algo.fit(
        x,
        y,
        outer_cv=StratifiedKFold(3),
        inner_cv=StratifiedKFold(2),
        scoring="accuracy",
        use_cache=False,
        n_jobs=1,
        verbose=0,
    )
    return next(iter(algo.param_searches.values()))


def test_multi_step_multi_grid_candidates_follow_step_and_user_order(monkeypatch):
    seen = []

    def search(*args, **kwargs):
        seen.append(kwargs["param_dict"])
        return {"test_accuracy": [1.0]}

    monkeypatch.setattr(
        "biopsykit.classification.model_selection.sklearn_pipeline_permuter.nested_cv_param_search", search
    )
    _fit_multi_step(_multi_step_permuter())
    assert len(seen) == 1
    # Full cross product of the grids, with the first pipeline step varying slowest and user order retained.
    expected = [
        {"reduce_dim__k": ks, "clf__max_depth": depths} for ks in ([1, 2], [3, 4]) for depths in ([1, 2], [3, 4])
    ]
    assert seen[0] == expected


def test_multi_step_multi_grid_uses_one_joint_budget_per_fold():
    result = _fit_multi_step(_multi_step_permuter())
    assert len(result["cv_results"]) == 3
    for fold in result["cv_results"]:
        # n_iter=2 candidates in total per fold, drawn from the product of all grids (not 2 per grid).
        assert len(fold["params"]) == 2
        for params in fold["params"]:
            assert params["reduce_dim__k"] in (1, 2, 3, 4)
            assert params["clf__max_depth"] in (1, 2, 3, 4)


def test_seeded_search_is_independent_of_python_hash_seed():
    import os
    import subprocess
    import sys

    code = (
        "import json, numpy as np\n"
        "from tests.test_algorithms.test_permuter_search_contract import _fit_multi_step, _multi_step_permuter\n"
        "r = _fit_multi_step(_multi_step_permuter())\n"
        "print(json.dumps({'params': [[sorted(p.items()) for p in f['params']] for f in r['cv_results']],\n"
        "    'depth': [m.get_params()['clf__max_depth'] for m in r['best_estimator']],\n"
        "    'k': [m.get_params()['reduce_dim__k'] for m in r['best_estimator']],\n"
        "    'score': [float(s) for s in r['test_accuracy']]}))\n"
    )
    root = Path(__file__).resolve().parents[2]
    outputs = []
    for hash_seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        env["PYTHONPATH"] = os.pathsep.join([str(root / "src"), str(root), env.get("PYTHONPATH", "")])
        proc = subprocess.run(
            [sys.executable, "-c", code], env=env, cwd=root, capture_output=True, text=True, check=True
        )
        outputs.append(proc.stdout.strip().splitlines()[-1])
    assert outputs[0] == outputs[1]
