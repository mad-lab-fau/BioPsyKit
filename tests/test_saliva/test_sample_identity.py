"""Saliva samples must be matched to their sample times by identity (label or documented position), see #114."""

import warnings

import numpy as np
import pandas as pd
import pytest

from biopsykit.example_data import get_saliva_example, get_saliva_example_plate_format
from biopsykit.saliva import auc, slope
from biopsykit.saliva.utils import _sample_order

TIMES = [-30, -1, 30, 40, 50, 60, 70]


def multi_digit_data(labels=None, saliva_type="cortisol"):
    """One subject with 11 samples; concentration = (t / 10) ** 2 at t = 0, 10, ..., 100."""
    labels = labels or [f"S{i}" for i in range(1, 12)]
    index = pd.MultiIndex.from_product([["a"], labels], names=["participant", "sample"])
    return pd.DataFrame({saliva_type: np.arange(11.0) ** 2, "time": np.arange(11) * 10}, index=index)


def two_subject_data():
    index = pd.MultiIndex.from_product([["a", "b"], ["S1", "S2", "S3"]], names=["participant", "sample"])
    return pd.DataFrame({"cortisol": [1.0, 3.0, 5.0, 2.0, 4.0, 8.0]}, index=index)


# AUC_G of multi_digit_data: 10 * (sum(i ** 2 for i in 0..10) - (0 + 100) / 2) = 3350
AUC_MULTI_DIGIT = 3350.0


class TestSampleOrder:
    @pytest.mark.parametrize(
        ("labels", "expected"),
        [
            (["S1", "S10", "S11", "S2"], ["S1", "S2", "S10", "S11"]),
            (["0", "1", "10", "2"], ["0", "1", "2", "10"]),
            (["S0", "S1", "S2"], ["S0", "S1", "S2"]),
            (["S01", "S02", "S10"], ["S01", "S02", "S10"]),
            (["post", "pre"], ["post", "pre"]),
            (["T1_S10", "T1_S2", "T2_S1"], ["T1_S2", "T1_S10", "T2_S1"]),
        ],
    )
    def test_string_labels_numbers_by_value(self, labels, expected):
        labels = pd.Index(labels)
        assert list(labels[_sample_order(labels)]) == expected

    def test_equal_width_numbers_keep_lexicographic_order(self):
        labels = pd.Index(sorted(f"S{i}" for i in range(10)))
        np.testing.assert_array_equal(_sample_order(labels), np.arange(10))

    def test_non_string_labels_sorted_and_categorical_labels_keep_order(self):
        np.testing.assert_array_equal(_sample_order(pd.Index([0, 1, 10])), [0, 1, 2])
        np.testing.assert_array_equal(_sample_order(pd.Index([2, 0, 1])), [1, 2, 0])
        np.testing.assert_array_equal(_sample_order(pd.Index([1, "S0"], dtype=object)), [0, 1])
        categorical = pd.CategoricalIndex(["S10", "S2"], categories=["S10", "S2"], ordered=True)
        np.testing.assert_array_equal(_sample_order(categorical), [0, 1])

    def test_unsorted_integer_sample_level_is_sorted(self):
        # pandas keeps the stored level order [2, 0, 1] when unstacking
        index = pd.MultiIndex(levels=[["a"], [2, 0, 1]], codes=[[0, 0, 0], [0, 1, 2]], names=["participant", "sample"])
        data = pd.DataFrame({"cortisol": [5.0, 1.0, 3.0]}, index=index)
        assert data["cortisol"].unstack("sample").columns.tolist() == [2, 0, 1]
        result = auc(data, sample_times=[0, 10, 20])
        assert result.iloc[0].tolist() == [60.0, 40.0]


class TestMultiDigitSampleIds:
    @pytest.mark.parametrize("labels", [None, [str(i) for i in range(11)], [f"il6_{i}" for i in range(1, 12)]])
    def test_auc_time_column_list_and_labels_agree(self, labels):
        data = multi_digit_data(labels)
        from_column = auc(data)
        from_list = auc(data[["cortisol"]], sample_times=list(range(0, 110, 10)))
        from_series = auc(data[["cortisol"]], sample_times=data["time"].droplevel("participant")[::-1])
        assert from_column["cortisol_auc_g"].iloc[0] == AUC_MULTI_DIGIT
        pd.testing.assert_frame_equal(from_column, from_list)
        pd.testing.assert_frame_equal(from_column, from_series)

    def test_il6_analyte(self):
        data = multi_digit_data(saliva_type="il6")
        result = auc(data, saliva_type="il6")
        assert result["il6_auc_g"].iloc[0] == AUC_MULTI_DIGIT

    def test_slope_uses_sample_order(self):
        data = multi_digit_data()
        by_idx = slope(data, sample_idx=(1, -1))
        by_label = slope(data, sample_labels=("S2", "S11"))
        assert list(by_idx.columns) == ["cortisol_slopeS2S11"]
        pd.testing.assert_frame_equal(by_idx, by_label)
        assert by_idx.iloc[0, 0] == pytest.approx((100 - 1) / 90)


class TestLabeledSampleTimes:
    def test_shuffled_sample_labels_series(self):
        data = two_subject_data()
        expected = auc(data, sample_times=[-10, 0, 10], compute_auc_post=True)
        shuffled = pd.Series([10, -10, 0], index=pd.Index(["S3", "S1", "S2"], name="sample"))
        pd.testing.assert_frame_equal(auc(data, sample_times=shuffled, compute_auc_post=True), expected)
        # unnamed index of sample labels
        pd.testing.assert_frame_equal(
            auc(data, sample_times=shuffled.rename_axis(None), compute_auc_post=True), expected
        )

    def test_shuffled_columns_and_rows_wide_dataframe(self):
        data = two_subject_data()
        positional = np.array([[-10, 0, 10], [-20, 0, 30]])
        expected = auc(data, sample_times=positional)
        wide = pd.DataFrame(positional, index=pd.Index(["a", "b"], name="participant"), columns=["S1", "S2", "S3"])
        shuffled = wide.loc[["b", "a"], ["S3", "S1", "S2"]]
        pd.testing.assert_frame_equal(auc(data, sample_times=shuffled), expected)
        pd.testing.assert_frame_equal(
            slope(data, sample_idx=(0, 2), sample_times=shuffled),
            slope(data, sample_idx=(0, 2), sample_times=positional),
        )
        # by position, shuffled rows would be assigned to the wrong subjects
        assert not auc(data, sample_times=wide.loc[["b", "a"]].to_numpy()).equals(expected)

    def test_long_format_series_and_dataframe(self):
        data = two_subject_data()
        positional = np.array([[-10, 0, 10], [-20, 0, 30]])
        expected = auc(data, sample_times=positional)
        long = pd.Series(positional.ravel(), index=data.index, name="time").sample(frac=1, random_state=1)
        pd.testing.assert_frame_equal(auc(data, sample_times=long), expected)
        pd.testing.assert_frame_equal(auc(data, sample_times=long.to_frame()), expected)

    def test_per_participant_times_matched_on_subset_of_index_levels(self):
        data = two_subject_data()
        data = data.assign(condition=["C", "C", "C", "I", "I", "I"]).set_index("condition", append=True)
        data = data.reorder_levels(["condition", "participant", "sample"])
        times = pd.DataFrame(
            [[-20, 0, 30], [-10, 0, 10], [0, 5, 10]],
            index=pd.Index(["b", "a", "c"], name="participant"),
            columns=pd.Index(["S1", "S2", "S3"], name="sample"),
        )
        result = auc(data, sample_times=times)
        expected = auc(data, sample_times=[[-10, 0, 10], [-20, 0, 30]])
        pd.testing.assert_frame_equal(result, expected)
        assert result.loc[("C", "a"), "cortisol_auc_g"] == 60.0

    def test_remove_s0_drops_s0_time_by_label(self):
        data = get_saliva_example_plate_format()
        times = pd.Series(TIMES, index=[f"S{i}" for i in range(7)])[::-1]
        expected = auc(data, sample_times=TIMES, remove_s0=True, compute_auc_post=True)
        pd.testing.assert_frame_equal(auc(data, sample_times=times, remove_s0=True, compute_auc_post=True), expected)
        # labeled times need no entry for the removed first sample
        pd.testing.assert_frame_equal(
            auc(data, sample_times=times.drop("S0"), remove_s0=True, compute_auc_post=True), expected
        )
        with pytest.raises(ValueError, match=r"sample labels \['S0'\]"):
            auc(data, sample_times=times.drop("S0"))

    def test_missing_time_entry_gives_nan_for_that_participant_only(self):
        data = two_subject_data()
        long = pd.Series([-10, 0, 10, -10, 10], index=data.index.delete(4))
        result = auc(data, sample_times=long)
        np.testing.assert_allclose(result.to_numpy(), [[60.0, 40.0], [np.nan, np.nan]])

    def test_missing_samples_in_data_give_nan_for_that_participant_only(self):
        data = two_subject_data().drop(("b", "S2"))
        result = auc(data, sample_times=[-10, 0, 10])
        np.testing.assert_allclose(result.to_numpy(), [[60.0, 40.0], [np.nan, np.nan]])
        result = auc(data, sample_times=pd.Series([-10, 0, 10], index=["S1", "S2", "S3"]))
        np.testing.assert_allclose(result.to_numpy(), [[60.0, 40.0], [np.nan, np.nan]])

    def test_additional_labels_are_ignored(self):
        data = two_subject_data()
        times = pd.DataFrame(
            [[-10, 0, 10, 20]] * 3,
            index=pd.Index(["a", "b", "c"], name="participant"),
            columns=["S1", "S2", "S3", "S4"],
        )
        pd.testing.assert_frame_equal(auc(data, sample_times=times), auc(data, sample_times=[[-10, 0, 10]] * 2))

    @pytest.mark.parametrize(
        ("sample_times", "match"),
        [
            (pd.Series([-10, 0, 10], index=["S1", "S2", "S4"]), r"sample labels \['S3'\]"),
            (pd.Series([-10, 0, 10], index=[1, 2, 3]), r"sample labels \['S1', 'S2', 'S3'\]"),
            (pd.Series([-10, 0, 10, 20], index=["S1", "S2", "S3", "S3"]), r"duplicate index: \['S3'\]"),
            (
                pd.DataFrame([[-10, 0, 10]], index=pd.Index(["a"], name="participant"), columns=["S1", "S2", "S3"]),
                r"participants \['b'\]",
            ),
            (
                pd.DataFrame([[-10, 0, 10]] * 2, index=pd.Index(["a", "b"], name="subj"), columns=["S1", "S2", "S3"]),
                r"\['subj'\]",
            ),
            (
                pd.DataFrame(
                    [[-10, 0, 10, 0]] * 2,
                    index=pd.Index(["a", "b"], name="participant"),
                    columns=[*"S1 S2 S3 S3".split()],
                ),
                r"duplicate sample labels \(columns\): \['S3'\]",
            ),
            (
                pd.DataFrame(
                    [[-10, 0, 10]] * 2, index=pd.Index(["a", "a"], name="participant"), columns=["S1", "S2", "S3"]
                ),
                r"duplicate participant labels \(index\): \['a'\]",
            ),
            (pd.Series([-10, 0, 10], index=pd.Index(["S1", "S2", "S3"], name="participant")), "'sample' index level"),
            (pd.DataFrame({"time": [-10, 0, 10] * 2, "x": 0}, index=two_subject_data().index), "exactly one column"),
        ],
    )
    def test_mismatched_or_duplicate_labels_raise(self, sample_times, match):
        with pytest.raises(ValueError, match=match):
            auc(two_subject_data(), sample_times=sample_times)

    def test_unnamed_dataframe_index_with_several_participant_levels_raises_with_hint(self):
        # worked by position before #114; a pandas DataFrame is now matched by label
        data = get_saliva_example()
        times = pd.DataFrame([TIMES], columns=[str(i) for i in range(7)])
        with pytest.raises(ValueError, match=r"Index levels \[None\].*to_numpy\(\)"):
            auc(data, sample_times=times)
        pd.testing.assert_frame_equal(auc(data, sample_times=times.to_numpy()), auc(data, sample_times=TIMES))

    def test_duplicate_samples_in_data_raise(self):
        data = pd.concat([two_subject_data(), two_subject_data().iloc[[0]]])
        with pytest.raises(ValueError, match="duplicate saliva samples"):
            auc(data, sample_times=[-10, 0, 10])
        with pytest.raises(ValueError, match="duplicate saliva samples"):
            slope(data, sample_idx=(0, 1), sample_times=[-10, 0, 10])


class TestPositionalSampleTimes:
    def test_one_sample_several_participants(self):
        index = pd.MultiIndex.from_product([["a", "b", "c"], ["S1"]], names=["participant", "sample"])
        data = pd.DataFrame({"cortisol": [1.0, 2.0, 3.0]}, index=index)
        for times in ([[0], [1], [2]], np.zeros((3, 1, 1)), [5]):
            result = auc(data, sample_times=times)
            assert result.shape == (3, 2)
            np.testing.assert_array_equal(result.to_numpy(), 0.0)

    def test_one_participant_two_dimensional_times_are_shared(self):
        data = two_subject_data().loc[["a"]]
        expected = auc(data, sample_times=[-10, 0, 10], compute_auc_post=True)
        for times in ([[-10, 0, 10]], [[-10], [0], [10]], np.array([[[-10], [0], [10]]])):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                pd.testing.assert_frame_equal(auc(data, sample_times=times, compute_auc_post=True), expected)

    def test_irregular_individual_sampling(self):
        data = two_subject_data()
        times = [[-30, -1, 60], [0, 7, 100]]
        result = auc(data, sample_times=times)
        expected_auc_g = [(1 + 3) / 2 * 29 + (3 + 5) / 2 * 61, (2 + 4) / 2 * 7 + (4 + 8) / 2 * 93]
        np.testing.assert_allclose(result["cortisol_auc_g"], expected_auc_g)
        np.testing.assert_allclose(slope(data, sample_idx=(0, 2), sample_times=times).iloc[:, 0], [4 / 90, 6 / 100])

    def test_remove_s0_without_s0_sample_keeps_all_times(self):
        # no sample is labeled S0/0, so no sample (and no sample time) is removed
        data = two_subject_data()
        result = auc(data, sample_times=[-10, 0, 30], remove_s0=True)
        pd.testing.assert_frame_equal(result, auc(data, sample_times=[-10, 0, 30]))
        assert result["cortisol_auc_g"].iloc[0] == (1 + 3) / 2 * 10 + (3 + 5) / 2 * 30

    @pytest.mark.parametrize(
        "times",
        [[-10, 0], [[-10, 0, 10]] * 3, np.zeros((2, 3, 2)), list(range(6))],
    )
    def test_wrong_shape_raises(self, times):
        with pytest.raises(ValueError, match="sample_times"):
            auc(two_subject_data(), sample_times=times)


class TestExampleData:
    @pytest.mark.parametrize("loader", [get_saliva_example, get_saliva_example_plate_format])
    def test_labeled_times_equal_positional_times(self, loader):
        data = loader()
        labels = sorted(data.index.get_level_values("sample").unique())
        shared = pd.Series(TIMES, index=labels)
        wide = data["cortisol"].unstack("sample")
        individual = np.array(TIMES) + np.arange(wide.size).reshape(wide.shape) % 3
        individual_df = pd.DataFrame(individual, index=wide.index, columns=wide.columns)
        for kwargs in ({"remove_s0": True, "compute_auc_post": True}, {}):
            pd.testing.assert_frame_equal(
                auc(data, sample_times=shared.iloc[::-1], **kwargs), auc(data, sample_times=TIMES, **kwargs)
            )
        pd.testing.assert_frame_equal(
            auc(data, sample_times=individual_df.iloc[::-1, ::-1]), auc(data, sample_times=individual)
        )
        pd.testing.assert_frame_equal(
            slope(data, sample_idx=(1, 4), sample_times=individual_df.stack().sample(frac=1, random_state=0)),
            slope(data, sample_idx=(1, 4), sample_times=individual),
        )

    def test_pinned_auc_values_with_time_column(self):
        # get_saliva_example() with the time column [-30, -1, 30, 40, 50, 60, 70]; values identical to main
        data = get_saliva_example(sample_times=TIMES)
        result = auc(data)
        assert result.shape == (26, 2)
        np.testing.assert_allclose(
            result.loc[("Intervention", "Vp01")].to_numpy(), [598.75115, -100.13885], rtol=0, atol=1e-9
        )
        result = auc(data, remove_s0=True, compute_auc_post=True)
        np.testing.assert_allclose(
            result.loc[("Control", "Vp03")].to_numpy(), [870.418075, -72.035925, 104.05725], rtol=0, atol=1e-9
        )
        pd.testing.assert_frame_equal(
            result, auc(data[["cortisol"]], sample_times=TIMES, remove_s0=True, compute_auc_post=True)
        )


def pre_post_data(labels=("pre", "post", "followup"), n_subjects=2):
    """Cortisol 1, 4, 9 at times 0, 30, 60 (in collection order); auc_g = 270, auc_i = 210."""
    subjects = [f"s{i}" for i in range(n_subjects)]
    index = pd.MultiIndex.from_product([subjects, list(labels)], names=["participant", "sample"])
    return pd.DataFrame({"cortisol": [1.0, 4.0, 9.0] * n_subjects, "time": [0, 30, 60] * n_subjects}, index=index)


class TestOrder:
    order = ["pre", "post", "followup"]

    def assert_auc(self, result):
        np.testing.assert_array_equal(result.to_numpy(), [[270.0, 210.0]] * len(result))

    def test_explicit_order_with_list_and_labeled_times(self):
        data = pre_post_data()[["cortisol"]]
        self.assert_auc(auc(data, sample_times=[0, 30, 60], order=self.order))
        labeled = pd.Series({"followup": 60, "pre": 0, "post": 30})
        self.assert_auc(auc(data, sample_times=labeled, order=self.order))
        self.assert_auc(auc(data, sample_times=labeled, order=np.array(self.order)))
        self.assert_auc(auc(data, sample_times=labeled, order=pd.Index([*self.order, "extra"])))
        # without 'order', the labels are sorted alphabetically (followup, post, pre)
        with pytest.raises(ValueError, match="increasing"):
            auc(data, sample_times=labeled)

    def test_pseudonym_labels(self):
        data = pre_post_data(labels=("K7", "B12", "X3"))
        result = auc(data[["cortisol"]], sample_times=[0, 30, 60], order=["K7", "B12", "X3"])
        self.assert_auc(result)
        # the default order (B12, K7, X3) assigns the times to the wrong samples
        assert auc(data[["cortisol"]], sample_times=[0, 30, 60]).iloc[0, 0] != 270.0

    def test_order_by_time_column(self):
        data = pre_post_data()
        self.assert_auc(auc(data, order="time"))
        self.assert_auc(auc(data, order="time", saliva_type=["cortisol"])["cortisol"])
        pd.testing.assert_frame_equal(auc(data, order="time"), auc(data, order=self.order))

    def test_order_by_index_level(self):
        data = pre_post_data()[["cortisol"]].assign(sample_no=[1, 2, 3] * 2).set_index("sample_no", append=True)
        result = auc(data, order="sample_no", sample_times=[0, 30, 60])
        self.assert_auc(result)
        assert result.index.names == ["participant"]
        data = pre_post_data().set_index("time", append=True)
        self.assert_auc(auc(data, order="time"))

    def test_slope_with_sample_idx_and_order(self):
        data = pre_post_data()
        result = slope(data, sample_idx=(0, 2), order=self.order)
        assert list(result.columns) == ["cortisol_slopeprefollowup"]
        np.testing.assert_allclose(result.to_numpy().ravel(), [8 / 60] * 2)
        pd.testing.assert_frame_equal(slope(data, sample_idx=(0, 2), order="time"), result)
        pd.testing.assert_frame_equal(slope(data, sample_labels=("pre", "followup"), order=self.order), result)

    def test_remove_s0_with_order(self):
        data = pre_post_data(labels=("S0", "post", "followup"))
        result = auc(data[["cortisol"]], sample_times=[0, 30, 60], order=["S0", "post", "followup"], remove_s0=True)
        np.testing.assert_array_equal(result.to_numpy(), [[(4 + 9) / 2 * 30, (9 - 4) / 2 * 30]] * 2)

    @pytest.mark.parametrize(
        ("order", "match"),
        [
            (["pre", "post"], r"does not contain the sample labels \['followup'\]"),
            (["pre", "post", "post", "followup"], r"duplicate sample labels: \['post'\]"),
            ("unknown", "neither an index level nor a column"),
            ("participant", "does not define a unique sample order"),
        ],
    )
    def test_invalid_order_raises(self, order, match):
        with pytest.raises(ValueError, match=match):
            auc(pre_post_data(), order=order)
        with pytest.raises(ValueError, match=match):
            slope(pre_post_data(), sample_idx=(0, 1), order=order)

    def test_participant_level_of_single_participant_raises(self):
        with pytest.raises(ValueError, match="does not define a unique sample order"):
            auc(pre_post_data(n_subjects=1), order="participant")

    def test_name_that_is_level_and_column_raises(self):
        data = pre_post_data().assign(sample_no=[1, 2, 3] * 2).set_index("sample_no", append=True)
        data["sample_no"] = 0
        with pytest.raises(ValueError, match="both an index level and a column"):
            auc(data, order="sample_no", sample_times=[0, 30, 60])

    def test_order_differs_between_participants_raises(self):
        data = pre_post_data()
        data.loc[("s1", "post"), "time"] = 70
        with pytest.raises(ValueError, match=r"same for every participant: participant s1"):
            auc(data, order="time")

    def test_order_with_missing_value_per_participant(self):
        data = pre_post_data()
        data.loc[("s1", "post"), "time"] = np.nan
        result = auc(data, order="time")
        np.testing.assert_array_equal(result.to_numpy(), [[270.0, 210.0], [np.nan, np.nan]])

    def test_order_none_is_default(self):
        data = get_saliva_example(sample_times=TIMES)
        pd.testing.assert_frame_equal(auc(data, order=None), auc(data))
        default = [str(i) for i in range(7)]
        pd.testing.assert_frame_equal(auc(data, order=default), auc(data))
        pd.testing.assert_frame_equal(auc(data, order="time"), auc(data))


def test_order_across_features_and_remove_first():
    from biopsykit import saliva

    data = pre_post_data().sort_index()
    order = ["pre", "post", "followup"]
    assert saliva.initial_value(data, order=order).iloc[0, 0] == 1
    assert saliva.initial_value(data, order="time", remove_first=True).iloc[0, 0] == 4
    assert saliva.max_increase(data, order=order, remove_first=True).iloc[0, 0] == 5
    assert saliva.max_value(data, order=order[::-1], remove_first=True).iloc[0, 0] == 4
    assert saliva.standard_features(data, order=order).iloc[0, 0] == 2
    assert list(saliva.mean_se(data, order=order).index.get_level_values("sample")) == order
    np.testing.assert_array_equal(auc(data, order=order, remove_first=True).iloc[0], [195, 75])
    with pytest.warns(FutureWarning, match="remove_first"):
        np.testing.assert_array_equal(auc(data, order=order, remove_s0=True).iloc[0], [270, 210])
    with pytest.raises(ValueError, match="must not both"):
        auc(data, order=order, remove_s0=True, remove_first=True)


def test_standard_features_group_by_column():
    from biopsykit import saliva

    data = pre_post_data()
    data["condition"] = ["b"] * 3 + ["a"] * 3
    data.loc["s1", "cortisol"] *= 3
    data["amylase"] = data["cortisol"] * 2
    result = saliva.standard_features(data, ["cortisol", "amylase"], group_cols=["condition"], order="time")
    for analyte in result:
        expected = saliva.standard_features(data, analyte, order="time")
        pd.testing.assert_frame_equal(result[analyte], expected)


def test_saliva_plot_order_with_shuffled_rows():
    import matplotlib.pyplot as plt
    from biopsykit.protocols.plotting import saliva_plot

    data = pre_post_data().sample(frac=1, random_state=10)
    fig, ax = saliva_plot(data, "cortisol", order="time", remove_first=True, sample_times=[0, 30, 60])
    try:
        np.testing.assert_array_equal(ax.lines[0].get_xdata(), [30, 60])
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), [4, 9])
    finally:
        plt.close(fig)


def test_protocol_and_aggregated_saliva_order():
    import matplotlib.pyplot as plt
    from biopsykit import saliva
    from biopsykit.protocols import BaseProtocol
    from biopsykit.protocols.plotting import saliva_plot

    data = pre_post_data().sort_index()
    order = ["pre", "post", "followup"]
    protocol = BaseProtocol("Example")
    protocol.add_saliva_data(data, "cortisol", order=order, sample_times_absolute=True)
    fig, ax = protocol.saliva_plot()
    try:
        np.testing.assert_array_equal(ax.lines[0].get_xdata(), [0, 30, 60])
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), [1, 4, 9])
    finally:
        plt.close(fig)
    aggregated = saliva.mean_se(data.drop(columns="time"), order=order)
    fig, ax = saliva_plot(aggregated, "cortisol", order=order)
    try:
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), [1, 4, 9])
    finally:
        plt.close(fig)


def test_datetime_sample_order():
    from biopsykit.saliva.utils import sample_times_datetime_to_minute

    data = pre_post_data().sort_index()
    times = pd.to_timedelta(data["time"], unit="min")
    result = sample_times_datetime_to_minute(times, order=["pre", "post", "followup"])
    np.testing.assert_array_equal(result.loc[data.index], data["time"])


def test_remove_first_retains_participants_without_remaining_samples():
    from biopsykit import saliva

    data = pre_post_data().drop(index=[("s0", "post"), ("s0", "followup")])
    order = ["pre", "post", "followup"]
    for function in (saliva.initial_value, saliva.max_value, saliva.max_increase, saliva.auc):
        result = function(data, order=order, remove_first=True)
        assert list(result.index) == ["s0", "s1"]
        assert result.loc["s0"].isna().all()
    only_first = data.loc[(slice(None), ["pre"]), :]
    for function in (saliva.initial_value, saliva.max_value, saliva.max_increase, saliva.auc):
        result = function(only_first, remove_first=True)
        assert result.isna().all().all()


def test_explicit_order_with_mixed_type_sample_labels():
    data = pre_post_data(labels=(0, "post", "followup"))
    np.testing.assert_array_equal(auc(data, order=[0, "post", "followup"]).iloc[0], [270, 210])
