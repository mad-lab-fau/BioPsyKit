"""Out-of-fold exports must be matched to the fitted samples by their labels, not by row position (#111)."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import DataConversionWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from biopsykit.classification.analysis import predict_proba_from_estimator, predictions_as_df
from biopsykit.classification.model_selection import SklearnPipelinePermuter

KEY = ("StandardScaler", "LogisticRegression")
UNVERIFIED = "cannot be verified"


def make_data(n=12):
    rng = np.random.default_rng(0)
    labels = np.tile([0, 1], n // 2)
    index = pd.MultiIndex.from_arrays([[f"s{i:02d}" for i in range(n)], labels], names=["participant", "label"])
    features = rng.normal(size=(n, 2)) + labels[:, None]
    return pd.DataFrame(features, index=index, columns=["f1", "f2"])


def fit(x, y, outer_cv=None):
    permuter = SklearnPipelinePermuter(
        {"scaler": {"StandardScaler": StandardScaler()}, "clf": {"LogisticRegression": LogisticRegression()}},
        {"StandardScaler": None, "LogisticRegression": {"C": [0.1, 1.0]}},
        random_state=0,
    )
    permuter.fit(x, y, outer_cv=outer_cv or KFold(3), inner_cv=StratifiedKFold(2), use_cache=False, n_jobs=1, verbose=0)
    return permuter


def labels(data):
    return data.index.get_level_values("label").to_numpy()


@pytest.fixture(scope="module")
def data():
    return make_data()


@pytest.fixture(scope="module")
def fitted_df(data):
    return fit(data, labels(data))


@pytest.fixture(scope="module")
def fitted_array(data):
    return fit(data.to_numpy(), labels(data))


def test_fit_stores_sample_and_feature_identity(data, fitted_df, fitted_array):
    search = fitted_df.param_searches[(("scaler", "StandardScaler"), ("clf", "LogisticRegression"))]
    pd.testing.assert_index_equal(search["sample_index"], data.index)
    pd.testing.assert_index_equal(search["feature_names"], data.columns)
    assert search["n_samples"] == len(data)
    search = next(iter(fitted_array.param_searches.values()))
    assert search["sample_index"] is None
    assert search["feature_names"] is None
    assert search["n_samples"] == len(data)


def test_dataframe_fit_gives_same_scores_and_correctly_ordered_exports_as_arrays(data, fitted_df, fitted_array):
    summary_df, summary_array = fitted_df.metric_summary(), fitted_array.metric_summary()
    score_cols = list(summary_df.filter(like="test_accuracy").columns)
    pd.testing.assert_frame_equal(summary_df[score_cols], summary_array[score_cols])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        predictions = predictions_as_df(fitted_df, data, KEY)
        proba = predict_proba_from_estimator(fitted_df, data, KEY)
    with pytest.warns(UserWarning, match=UNVERIFIED):
        pd.testing.assert_frame_equal(predictions, predictions_as_df(fitted_array, data, KEY))
    with pytest.warns(UserWarning, match=UNVERIFIED):
        pd.testing.assert_frame_equal(proba, predict_proba_from_estimator(fitted_array, data, KEY))
    assert predictions.index.tolist() == data.index.get_level_values("participant").tolist()
    assert predictions["true_labels"].tolist() == labels(data).tolist()
    pd.testing.assert_index_equal(proba.index, data.index)


@pytest.mark.parametrize("order", [[1, 0, *range(2, 12)], list(np.random.default_rng(1).permutation(12))])
def test_reordered_data_is_realigned_by_sample_labels(data, fitted_df, order):
    expected_pred = predictions_as_df(fitted_df, data, KEY)
    expected_proba = predict_proba_from_estimator(fitted_df, data, KEY)
    shuffled = data.iloc[order]
    predictions = predictions_as_df(fitted_df, shuffled, KEY)
    proba = predict_proba_from_estimator(fitted_df, shuffled, KEY)
    # rows follow the supplied order, values follow the sample labels
    pd.testing.assert_frame_equal(predictions, expected_pred.iloc[order])
    pd.testing.assert_frame_equal(proba, expected_proba.iloc[order])
    assert predictions["true_labels"].tolist() == labels(shuffled).tolist()


def test_reordered_data_without_stored_labels_is_detected_where_possible(data, fitted_array):
    swapped = data.iloc[[1, 0, *range(2, 12)]]
    with pytest.warns(UserWarning, match=UNVERIFIED), pytest.raises(ValueError, match="differ from the labels"):
        predict_proba_from_estimator(fitted_array, swapped, KEY)


@pytest.mark.parametrize(
    ("modify", "match"),
    [
        (lambda d: pd.concat([d, d.iloc[[0]]]), "duplicated labels"),
        (lambda d: d.iloc[1:], "labels missing in `data`"),
        (lambda d: d.rename(index={"s03": "s99"}, level="participant"), r"labels missing in `data`: \[\('s03', 1\)\]"),
        (lambda d: d.droplevel("label"), r"level\(s\) \['participant'\], but .* level\(s\) \['participant', 'label'\]"),
        (lambda d: d.set_axis(pd.RangeIndex(12)), r"level\(s\) \['unnamed level'\]"),
    ],
)
@pytest.mark.parametrize("func", [predictions_as_df, predict_proba_from_estimator])
def test_mismatching_sample_labels_raise(data, fitted_df, modify, match, func):
    with pytest.raises(ValueError, match=match):
        func(fitted_df, modify(data), KEY)


@pytest.mark.parametrize("func", [predictions_as_df, predict_proba_from_estimator])
def test_additional_samples_in_data_are_ignored(data, fitted_df, func):
    expected = func(fitted_df, data, KEY)
    extra = make_data(4).rename(index=lambda s: s.replace("s", "x"), level="participant")
    superset = pd.concat([extra.iloc[:2], data.iloc[::-1], extra.iloc[2:]])
    result = func(fitted_df, superset, KEY)
    pd.testing.assert_frame_equal(result, expected.iloc[::-1])


def test_feature_columns_are_matched_by_name(data, fitted_df):
    expected = predict_proba_from_estimator(fitted_df, data, KEY)
    pd.testing.assert_frame_equal(predict_proba_from_estimator(fitted_df, data[["f2", "f1"]], KEY), expected)
    with pytest.raises(ValueError, match=r"missing: \['f2'\], not used for fitting: \['g2'\]"):
        predict_proba_from_estimator(fitted_df, data.rename(columns={"f2": "g2"}), KEY)
    with pytest.raises(ValueError, match="not used for fitting: \\['f3'\\]"):
        predict_proba_from_estimator(fitted_df, data.assign(f3=1.0), KEY)


def test_fit_rejects_ambiguous_sample_labels(data):
    with pytest.raises(ValueError, match="duplicated labels"):
        fit(data.droplevel("label").set_axis(["a", "a", *data.index.get_level_values(0)[2:]]), labels(data))
    with pytest.raises(ValueError, match="index of `y`"):
        fit(data, pd.Series(labels(data), index=data.index[::-1]))


def test_array_x_with_series_y_stores_no_identity_and_matches_by_position(data, fitted_array):
    # the index of `y` (here a default RangeIndex) is never used as sample identity
    permuter = fit(data.to_numpy(), pd.Series(labels(data)))
    search = next(iter(permuter.param_searches.values()))
    assert search["sample_index"] is None
    assert search["feature_names"] is None
    with pytest.warns(UserWarning, match=UNVERIFIED):
        predictions = predictions_as_df(permuter, data, KEY)
    with pytest.warns(UserWarning, match=UNVERIFIED):
        pd.testing.assert_frame_equal(predictions, predictions_as_df(fitted_array, data, KEY))
    assert predictions["true_labels"].tolist() == labels(data).tolist()


def test_single_column_dataframe_y_is_used_as_1d_target(data, fitted_df):
    y = pd.DataFrame({"label": labels(data)}, index=data.index)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DataConversionWarning)
        permuter = fit(data, y)
    pd.testing.assert_frame_equal(predictions_as_df(permuter, data, KEY), predictions_as_df(fitted_df, data, KEY))


def test_repeated_cv_exports_identify_the_outer_fold(data):
    permuter = fit(data, labels(data), outer_cv=RepeatedStratifiedKFold(n_splits=3, n_repeats=2, random_state=0))
    shuffled = data.iloc[np.random.default_rng(2).permutation(12)]
    for func in (predictions_as_df, predict_proba_from_estimator):
        result = func(permuter, shuffled, KEY)
        assert len(result) == 2 * len(data)
        assert result.index.names[-1] == "outer_fold"
        assert result.index.is_unique
        assert sorted(result.index.get_level_values("outer_fold").unique()) == list(range(6))
        # each sample is tested exactly once per repetition
        repetition = result.index.get_level_values("outer_fold") // 3
        assert (result.groupby([result.index.get_level_values(0), repetition]).size() == 1).all()
        assert "outer_fold" not in func(permuter, shuffled, KEY, include_outer_fold=False).index.names
    predictions = predictions_as_df(permuter, shuffled, KEY)
    assert (predictions["true_labels"].to_numpy() == shuffled.index.get_level_values("label").repeat(2)).all()


def test_outer_fold_level_can_be_requested_without_repetition(data, fitted_df):
    predictions = predictions_as_df(fitted_df, data, KEY, include_outer_fold=True)
    assert predictions.index.names == ["participant", "outer_fold"]
    assert predictions.index.get_level_values("outer_fold").tolist() == np.repeat([0, 1, 2], 4).tolist()
    proba = predict_proba_from_estimator(fitted_df, data, KEY, include_outer_fold=True)
    assert proba.index.names == ["participant", "label", "outer_fold"]
    pd.testing.assert_frame_equal(proba.droplevel("outer_fold"), predict_proba_from_estimator(fitted_df, data, KEY))


def test_sample_identity_survives_pickle_round_trip(tmp_path, data, fitted_df):
    file_path = tmp_path / "permuter.pkl"
    fitted_df.to_pickle(file_path)
    loaded = SklearnPipelinePermuter.from_pickle(file_path)
    shuffled = data.iloc[::-1]
    pd.testing.assert_frame_equal(predictions_as_df(loaded, shuffled, KEY), predictions_as_df(fitted_df, shuffled, KEY))
    pd.testing.assert_frame_equal(
        predict_proba_from_estimator(loaded, shuffled, KEY), predict_proba_from_estimator(fitted_df, shuffled, KEY)
    )
    with pytest.raises(ValueError, match="labels missing"):
        predictions_as_df(loaded, data.iloc[1:], KEY)


def test_results_of_earlier_versions_warn_and_match_by_position(data, fitted_df):
    legacy = SklearnPipelinePermuter()
    legacy.scoring = fitted_df.scoring
    legacy.param_searches = {
        key: {k: v for k, v in search.items() if k not in ("sample_index", "feature_names", "n_samples")}
        for key, search in fitted_df.param_searches.items()
    }
    with pytest.warns(UserWarning, match=UNVERIFIED):
        predictions = predictions_as_df(legacy, data, KEY)
    pd.testing.assert_frame_equal(predictions, predictions_as_df(fitted_df, data, KEY))
    with pytest.warns(UserWarning, match=UNVERIFIED), pytest.raises(ValueError, match="sample position 11"):
        predictions_as_df(legacy, data.iloc[:6], KEY)


def test_array_fit_rejects_data_with_a_different_number_of_rows(data, fitted_array):
    with pytest.raises(ValueError, match="has 11 rows, but pipeline .* was fitted on 12 samples"):
        predictions_as_df(fitted_array, data.iloc[1:], KEY)


def test_predictions_label_check_detects_misordered_rows_without_stored_labels(data, fitted_array):
    swapped = data.iloc[[1, 0, *range(2, 12)]]
    with pytest.warns(UserWarning, match=UNVERIFIED), pytest.raises(ValueError, match="'label' of `data` differ"):
        predictions_as_df(fitted_array, swapped, KEY, label_col="label")
    with pytest.warns(UserWarning, match=UNVERIFIED):
        checked = predictions_as_df(fitted_array, data, KEY, label_col="label")
    with pytest.warns(UserWarning, match=UNVERIFIED):
        pd.testing.assert_frame_equal(checked, predictions_as_df(fitted_array, data, KEY))
    # the labels may also be a column of `data`
    with pytest.warns(UserWarning, match=UNVERIFIED), pytest.raises(ValueError, match="'group' of `data` differ"):
        predictions_as_df(fitted_array, swapped.assign(group=labels(swapped)), KEY, label_col="group")


def test_predictions_label_check_passes_for_reordered_data_with_stored_labels(data, fitted_df):
    shuffled = data.iloc[np.random.default_rng(3).permutation(12)]
    pd.testing.assert_frame_equal(
        predictions_as_df(fitted_df, shuffled, KEY, label_col="label"), predictions_as_df(fitted_df, shuffled, KEY)
    )
    with pytest.raises(ValueError, match="no index level or column 'condition'"):
        predictions_as_df(fitted_df, shuffled, KEY, label_col="condition")
