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
