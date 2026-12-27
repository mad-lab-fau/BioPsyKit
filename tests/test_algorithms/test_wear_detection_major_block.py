"""Tests for the absent major wear block contract of ``WearDetection`` and its sleep pipeline caller."""

from importlib import import_module

import numpy as np
import pandas as pd
import pytest

from biopsykit.signals.imu.wear_detection import WearDetection

PIPELINE = "biopsykit.sleep.sleep_processing_pipeline.sleep_processing_pipeline"


def _wear(values, datetime_index=False):
    n = len(values)
    start = np.arange(n) * 10
    end = start + 10
    if datetime_index:
        t0 = pd.Timestamp("2026-10-20 22:00:00")
        start = t0 + pd.to_timedelta(start, unit="min")
        end = t0 + pd.to_timedelta(end, unit="min")
    return pd.DataFrame({"wear": np.asarray(values, dtype=float), "start": start, "end": end})


def test_empty_wear_data_returns_none():
    assert WearDetection.get_major_wear_block(pd.DataFrame({"wear": [], "start": [], "end": []})) is None


@pytest.mark.parametrize("values", [[0], [0, 0, 0, 0]])
def test_all_nonwear_returns_none(values):
    assert WearDetection.get_major_wear_block(_wear(values)) is None


def test_nan_only_wear_returns_none():
    assert WearDetection.get_major_wear_block(_wear([np.nan, np.nan])) is None


def test_single_wear_block():
    assert WearDetection.get_major_wear_block(_wear([0, 1, 1, 1, 0])) == (10, 40)


def test_single_wear_block_covering_all_data():
    assert WearDetection.get_major_wear_block(_wear([1, 1])) == (0, 20)


def test_multiple_wear_blocks_returns_longest():
    assert WearDetection.get_major_wear_block(_wear([1, 0, 1, 1, 1, 0, 1, 1])) == (20, 50)


def test_multiple_wear_blocks_tie_returns_first():
    assert WearDetection.get_major_wear_block(_wear([1, 1, 0, 1, 1])) == (0, 20)


def test_multiple_wear_blocks_datetime_index():
    block = WearDetection.get_major_wear_block(_wear([1, 0, 1, 1], datetime_index=True))
    assert block == (pd.Timestamp("2026-10-20 22:20:00"), pd.Timestamp("2026-10-20 22:40:00"))


def test_missing_wear_column_still_raises():
    with pytest.raises(ValueError, match="wear"):
        WearDetection.get_major_wear_block(pd.DataFrame({"start": [0], "end": [1]}))


@pytest.mark.parametrize("index", [pd.RangeIndex(5), pd.date_range("2026-10-20", periods=5, freq="s")])
def test_cut_to_absent_wear_block_is_empty(index):
    data = pd.DataFrame({"acc_x": np.arange(5.0)}, index=index)
    cut = WearDetection.cut_to_wear_block(data, None)
    assert cut.empty
    assert list(cut.columns) == ["acc_x"]
    assert len(data) == 5


@pytest.mark.parametrize("wear", [[0, 0, 0], []])
def test_acceleration_pipeline_returns_empty_dict_without_wear_block(monkeypatch, wear):
    module = import_module(PIPELINE)
    data = pd.DataFrame({"acc_x": np.zeros(5)}, index=pd.date_range("2026-10-20 22:00", periods=5, freq="s"))

    class StubWear(WearDetection):
        def predict(self, data):
            return _wear(wear)

    monkeypatch.setattr(module, "WearDetection", StubWear)
    assert module.predict_pipeline_acceleration(data, sampling_rate=1, convert_to_g=False) == {}
