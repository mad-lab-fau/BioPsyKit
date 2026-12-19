"""Equivalent grouping specifications must preserve labels and tpcp parameters."""

import numpy as np
import pandas as pd
import pytest
from tpcp import make_action_safe

from biopsykit.signals.ecg.aggregation import HeartRateAggregation, HeartRateResampling


def heart_rate_data(subjects, durations=(3, 5)):
    pieces = []
    for subject, duration in zip(subjects, durations, strict=True):
        index = pd.MultiIndex.from_product([[subject], range(duration + 1)], names=["subject", "beat"])
        pieces.append(
            pd.DataFrame(
                {
                    "r_peak_time": pd.to_timedelta(np.arange(duration + 1), unit="s"),
                    "heart_rate_bpm": np.arange(duration + 1) + 60.0,
                },
                index=index,
            )
        )
    return pd.concat(pieces)


@pytest.mark.parametrize("subjects", [["subject12", "subject3"], [12, 3]])
@pytest.mark.parametrize("group_level", ["subject", ["subject"], ("subject",)])
def test_aggregation_preserves_group_labels(subjects, group_level):
    data = heart_rate_data(subjects)[["heart_rate_bpm"]]
    original = data.copy(deep=True)
    algo = HeartRateAggregation(group_level=group_level)
    assert make_action_safe(HeartRateAggregation.apply)(algo, data) is algo
    np.testing.assert_allclose(algo.output_[("heart_rate_bpm", "mean")], [61.5, 62.5])
    assert algo.output_.index.tolist() == subjects
    assert algo.get_params()["group_level"] == group_level
    pd.testing.assert_frame_equal(data, original)


@pytest.mark.parametrize("subjects", [["subject12", "subject3"], [12, 3]])
@pytest.mark.parametrize("cut_to_shortest", [True, False])
def test_resampling_string_and_sequence_agree(subjects, cut_to_shortest):
    data = heart_rate_data(subjects)
    original = data.copy(deep=True)
    outputs = []
    for group_level in ["subject", ["subject"], ("subject",)]:
        algo = HeartRateResampling(group_level=group_level, cut_to_shortest=cut_to_shortest)
        assert make_action_safe(HeartRateResampling.apply)(algo, data) is algo
        assert algo.get_params()["group_level"] == group_level
        outputs.append(algo.output_)
    pd.testing.assert_frame_equal(outputs[0], outputs[1])
    pd.testing.assert_frame_equal(outputs[0], outputs[2])
    assert outputs[0].groupby(level="subject", sort=False).size().tolist() == [3, 5]
    np.testing.assert_allclose(outputs[0]["heart_rate_bpm"], [61, 62, 63, 61, 62, 63, 64, 65])
    pd.testing.assert_frame_equal(data, original)


@pytest.mark.parametrize("group_level", ["subject", ["subject"], ("subject",)])
def test_shortest_duration_preserves_colliding_subject_ids(group_level):
    data = heart_rate_data(["1", "11"])
    result = HeartRateResampling(group_level=group_level).apply(data).output_

    for subject, expected_values in [("1", [61, 62, 63]), ("11", [61, 62, 63, 64, 65])]:
        subject_result = result.xs(subject, level="subject")
        assert len(subject_result) == len(expected_values)
        np.testing.assert_array_equal(subject_result.index, np.arange(1, len(expected_values) + 1))
        np.testing.assert_array_equal(subject_result["heart_rate_bpm"], expected_values)


@pytest.mark.parametrize("group_level", [["subject", "condition"], ("subject", "condition")])
def test_aggregation_preserves_multiple_group_levels(group_level):
    data = heart_rate_data(["subject12", "subject3"])[["heart_rate_bpm"]]
    data["condition"] = "rest"
    data = data.set_index("condition", append=True)
    result = HeartRateAggregation(group_level=group_level).apply(data).output_
    assert result.index.names == ["subject", "condition"]
    assert result.index.tolist() == [("subject12", "rest"), ("subject3", "rest")]
    np.testing.assert_allclose(result[("heart_rate_bpm", "mean")], [61.5, 62.5])


@pytest.mark.parametrize("group_level", [["subject", "condition"], ("subject", "condition")])
def test_shortest_duration_is_shared_only_within_last_group_level(group_level):
    subjects = ["subject12", "subject3"]
    rest = heart_rate_data(subjects).assign(condition="rest")
    task = heart_rate_data(subjects, durations=(4, 6)).assign(condition="task")
    data = pd.concat([rest, task]).set_index("condition", append=True)
    result = HeartRateResampling(group_level=group_level).apply(data).output_
    assert result.index.names == ["subject", "condition", "time_sec"]
    for condition, expected_values in [("rest", [61, 62, 63]), ("task", [61, 62, 63, 64])]:
        condition_result = result.xs(condition, level="condition")
        assert condition_result.groupby(level="subject", sort=False).size().tolist() == [len(expected_values)] * 2
        np.testing.assert_array_equal(
            condition_result.index.get_level_values("time_sec"), list(range(1, len(expected_values) + 1)) * 2
        )
        np.testing.assert_array_equal(condition_result["heart_rate_bpm"], expected_values * 2)
