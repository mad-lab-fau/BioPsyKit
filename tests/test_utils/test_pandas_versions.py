"""Results must not depend on the pandas version.

pandas 3 changed the default time resolution (microseconds instead of nanoseconds), the dtype of strings (``str``
instead of ``object``), Copy-on-Write, and the handling of NumPy functions in ``agg``. Most of these changes do not raise
an error, but give wrong results.
"""

import numpy as np
import pandas as pd
import pytest

from biopsykit.metadata import gender_counts
from biopsykit.protocols._utils import _get_sample_times_absolute
from biopsykit.questionnaires import psqi
from biopsykit.saliva import standard_features
from biopsykit.signals.ecg.aggregation import HeartRateAggregation
from biopsykit.signals.imu.imu import sliding_windows_imu, var_norm_windows
from biopsykit.sleep.utils import split_nights
from biopsykit.utils.data_processing import exclude_subjects
from biopsykit.utils.dataframe_handling import replace_missing_data
from biopsykit.utils.dtypes import is_codebook_dataframe
from biopsykit.utils.functions import mean_se


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_sample_times_are_compared_in_minutes(unit):
    times = np.array([0, 20, 40, 60], dtype="timedelta64[m]").astype(f"timedelta64[{unit}]")
    result = _get_sample_times_absolute(times.copy(), [30, 50])
    expected = _get_sample_times_absolute(times.astype("timedelta64[ns]"), [30, 50])
    np.testing.assert_array_equal(result, expected)
    # only the samples after the start of the test are changed
    np.testing.assert_array_equal(result != times, [False, False, True, True])


@pytest.mark.parametrize("inplace", [True, False])
def test_replace_missing_data(inplace):
    data = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [9.0, 8.0, 7.0]})
    result = replace_missing_data(data, target_col="a", source_col="b", inplace=inplace)
    if inplace:
        assert result is None
        result = data
    else:
        assert data["a"].isna().sum() == 1
    assert result["a"].tolist() == [1.0, 8.0, 3.0]


def test_heart_rate_aggregation_uses_sample_standard_deviation():
    index = pd.MultiIndex.from_product([["Vp01"], ["Baseline"], range(4)], names=["subject", "phase", "time"])
    data = pd.DataFrame({"heart_rate_bpm": [60.0, 62.0, 64.0, 70.0]}, index=index)
    result = HeartRateAggregation(["subject", "phase"], ["mean", "std"]).apply(data).output_
    assert result[("heart_rate_bpm", "mean")].iloc[0] == 64.0
    assert result[("heart_rate_bpm", "std")].iloc[0] == pytest.approx(np.std([60, 62, 64, 70], ddof=1))


def test_mean_se():
    result = mean_se(pd.DataFrame({"a": [1.0, 2.0, 3.0]}))
    assert result.index.tolist() == ["mean", "se"]
    np.testing.assert_allclose(result["a"], [2.0, 1 / np.sqrt(3)])


@pytest.mark.parametrize(("ids", "excluded"), [(["Vp01", "Vp02", "Vp03"], ["Vp01"]), ([1, 2, 3], [1])])
def test_exclude_subjects(ids, excluded):
    data = pd.DataFrame({"value": [1, 2, 3]}, index=pd.Index(ids, name="subject"))
    assert exclude_subjects(excluded, data=data)["value"].tolist() == [2, 3]


def test_exclude_subjects_mismatching_dtypes():
    data = pd.DataFrame({"value": [1, 2]}, index=pd.Index(["Vp01", "Vp02"], name="subject"))
    with pytest.raises(ValueError, match="do not match"):
        exclude_subjects([1], data=data)


def test_codebook_with_string_columns_is_rejected():
    codebook = pd.DataFrame({0: ["No"], 1: ["Yes"]}, index=pd.Index(["smoking"], name="variable"))
    assert is_codebook_dataframe(codebook, raise_exception=False)
    assert not is_codebook_dataframe(codebook.rename(columns={0: "a", 1: "b"}), raise_exception=False)


def test_gender_counts_are_sorted():
    data = pd.DataFrame({"gender": ["m", "f", "m", "m"]})
    result = gender_counts(data)
    assert result.index.get_level_values("gender").tolist() == ["f", "m"]
    assert result["count"].tolist() == [1, 3]
    assert result["percent"].tolist() == [25.0, 75.0]


def test_var_norm_windows():
    data = pd.DataFrame(np.random.default_rng(0).normal(size=(20, 3)), columns=["acc_x", "acc_y", "acc_z"])
    result = var_norm_windows(sliding_windows_imu(data, window_samples=10, overlap_samples=0))
    expected = [np.linalg.norm(np.var(data.to_numpy()[i : i + 10], axis=0)) for i in (0, 10)]
    np.testing.assert_allclose(result["var_norm"], expected)


@pytest.mark.parametrize("unit", ["us", "ns"])
def test_split_nights(unit):
    index = pd.date_range("2024-01-01 20:00", periods=36, freq="h", tz="Europe/Berlin").as_unit(unit)
    data = pd.DataFrame({"value": range(36)}, index=index)
    result = split_nights(data)
    assert all(isinstance(night, pd.DataFrame) for night in result.values())
    # the first night ends at 18:00 (inclusive) of the next day
    assert result["2024-01-01"]["value"].tolist() == list(range(23))
    assert sum(len(night) for night in result.values()) == len(data)


def test_psqi_missing_bed_time_gives_missing_sleep_efficiency():
    data = pd.DataFrame({f"PSQI_05{item}": [0.0, 0.0] for item in "abcdefghij"}).assign(
        PSQI_01=["23:00:00", np.nan],
        PSQI_02=10.0,
        PSQI_03="07:00:00",
        PSQI_04=5.0,
        PSQI_06=0.0,
        PSQI_07=0.0,
        PSQI_08=0.0,
        PSQI_09=0.0,
    )
    result = psqi(data)
    # 5 h of sleep in 8 h in bed = 62.5 %
    assert result["PSQI_HabitualSleepEfficiency"].iloc[0] == 3
    assert pd.isna(result["PSQI_HabitualSleepEfficiency"].iloc[1])
    assert result["PSQI_SleepDuration"].tolist() == [2, 2]


def test_saliva_argmax_is_missing_without_values():
    index = pd.MultiIndex.from_product([["Vp01", "Vp02"], range(3)], names=["subject", "sample"])
    data = pd.DataFrame({"cortisol": [1.0, 3.0, 2.0, np.nan, np.nan, np.nan]}, index=index)
    result = standard_features(data, "cortisol")
    assert result["cortisol_argmax"].iloc[0] == 1
    assert pd.isna(result["cortisol_argmax"].iloc[1])
