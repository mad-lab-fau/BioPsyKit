import unittest.mock
from contextlib import contextmanager
from inspect import getmembers, isfunction
from pathlib import Path

import pandas as pd
import pooch
import pytest
import requests

import biopsykit.example_data
from biopsykit._example_data_registry import EXAMPLE_DATA_COMMIT, EXAMPLE_DATA_REGISTRY
from biopsykit.example_data import *
from biopsykit.questionnaires import pss
from biopsykit.questionnaires.utils import find_cols
from biopsykit.utils._datatype_validation_helper import _assert_has_columns, _assert_has_index_levels, _assert_is_dtype
from biopsykit.utils.dtypes import (
    is_ecg_raw_dataframe,
    is_hr_phase_dict,
    is_hr_subject_data_dict,
    is_imu_dataframe,
    is_saliva_mean_se_dataframe,
    is_saliva_raw_dataframe,
    is_sleep_endpoint_dataframe,
    is_subject_condition_dataframe,
)
from biopsykit.utils.exceptions import ValueRangeError


@contextmanager
def does_not_raise():
    yield


class TestExampleData:
    def test_get_data_called(self):
        funcs = dict(getmembers(biopsykit.example_data, isfunction))
        funcs = {k: v for k, v in funcs.items() if k.startswith("get_")}

        old_get_data = biopsykit.example_data._get_data
        with unittest.mock.patch("biopsykit.example_data._get_data") as mock:
            for func_name, func in funcs.items():
                mock.side_effect = old_get_data
                if func_name in ["get_sleep_analyzer_raw_file", "get_sleep_analyzer_raw_file_unformatted"]:
                    func("heart_rate")
                else:
                    func()
                mock.assert_called()

    def test_get_condition_list_example(self):
        data = get_condition_list_example()
        is_subject_condition_dataframe(data)

    @pytest.mark.parametrize(
        ("sample_times", "expected"),
        [
            (None, does_not_raise()),
            ([-30, -1, 0, 10, 20, 30, 40], does_not_raise()),
            ([], pytest.raises(ValueError)),
            ([-30, -1, 0, 10, 20, 30, 40, 50], pytest.raises(ValueError)),
        ],
    )
    def test_get_saliva_example_raises(self, sample_times, expected):
        with expected:
            get_saliva_example(sample_times)

    def test_get_saliva_example(self):
        data = get_saliva_example()
        is_saliva_raw_dataframe(data, "cortisol")

    def test_get_saliva_example_plate_format(self):
        data = get_saliva_example_plate_format()
        _assert_is_dtype(data, pd.DataFrame)

    def test_get_saliva_mean_se_example(self):
        data = get_saliva_mean_se_example()
        _assert_is_dtype(data, dict)
        for key, df in data.items():
            assert key in ["cortisol", "amylase", "il6"]
            is_saliva_mean_se_dataframe(df)

    def test_get_hr_result_sample(self):
        data = get_hr_result_sample()
        _assert_is_dtype(data, pd.DataFrame)
        _assert_has_columns(data, [["HR"]])

    def test_get_hr_ensemble_sample(self):
        data = get_hr_ensemble_sample()
        _assert_is_dtype(data, dict)
        for key, df in data.items():
            _assert_is_dtype(key, str)
            _assert_is_dtype(df, pd.DataFrame)

    def test_get_mist_hr_example(self):
        data = get_mist_hr_example()
        is_hr_phase_dict(data)

    def test_get_hr_subject_data_dict_example(self):
        data = get_hr_subject_data_dict_example()
        is_hr_subject_data_dict(data)

    def test_get_ecg_path_example(self):
        path = get_ecg_path_example()
        assert path.exists()

    def test_get_ecg_example(self):
        data, fs = get_ecg_example()
        _assert_is_dtype(data, pd.DataFrame)
        _assert_has_columns(data, [["ecg"]])
        assert fs == 256.0

    def test_get_ecg_example_02(self):
        data, fs = get_ecg_example_02()
        is_ecg_raw_dataframe(data)
        assert fs == 256.0

    def test_get_ecg_processing_results_path_example(self):
        path = get_ecg_processing_results_path_example()
        assert path.exists()

    @pytest.mark.parametrize(
        ("data_source", "expected"),
        [
            ("heart_rate", does_not_raise()),
            ("respiration_rate", does_not_raise()),
            ("sleep_state", does_not_raise()),
            ("snoring", does_not_raise()),
            ("data", pytest.raises(ValueError)),
        ],
    )
    def test_get_sleep_analyzer_raw_file_unformatted_raises(self, data_source, expected):
        with expected:
            get_sleep_analyzer_raw_file_unformatted(data_source)

    @pytest.mark.parametrize(
        "data_source",
        ["heart_rate", "respiration_rate", "sleep_state", "snoring"],
    )
    def test_get_sleep_analyzer_raw_file_unformatted(self, data_source):
        data = get_sleep_analyzer_raw_file_unformatted(data_source)
        _assert_is_dtype(data, pd.DataFrame)
        _assert_has_columns(data, [["start", "duration"]])

    @pytest.mark.parametrize(
        ("data_source", "expected"),
        [
            ("heart_rate", does_not_raise()),
            ("respiration_rate", does_not_raise()),
            ("sleep_state", does_not_raise()),
            ("snoring", does_not_raise()),
            ("data", pytest.raises(ValueError)),
        ],
    )
    def test_get_sleep_analyzer_raw_file_raises(self, data_source, expected):
        with expected:
            get_sleep_analyzer_raw_file(data_source)

    @pytest.mark.parametrize(
        "data_source",
        ["heart_rate", "respiration_rate", "sleep_state", "snoring"],
    )
    def test_get_sleep_analyzer_raw_file(self, data_source):
        data = get_sleep_analyzer_raw_file(data_source)
        _assert_is_dtype(data, dict)
        for key, df in data.items():
            _assert_is_dtype(key, str)
            _assert_is_dtype(df, pd.DataFrame)
            _assert_has_columns(df, [[data_source]])
            _assert_has_index_levels(df, ["time"])

    @pytest.mark.parametrize(
        "split_into_nights",
        [True, False],
    )
    def test_get_sleep_analyzer_raw_example(self, split_into_nights):
        data = get_sleep_analyzer_raw_example(split_into_nights)
        if split_into_nights:
            _assert_is_dtype(data, dict)
            for key, val in data.items():
                _assert_is_dtype(key, str)
                _assert_is_dtype(val, pd.DataFrame)
        else:
            _assert_is_dtype(data, pd.DataFrame)

    def test_get_sleep_analyzer_summary_example(self):
        data = get_sleep_analyzer_summary_example()
        is_sleep_endpoint_dataframe(data)

    def test_get_sleep_imu_example(self):
        data, fs = get_sleep_imu_example()
        is_imu_dataframe(data)
        assert fs == 204.8

    def test_get_eeg_example(self):
        dataset = get_eeg_example()
        _assert_is_dtype(dataset.data_as_df(index=None), pd.DataFrame)
        assert dataset.sampling_rate_hz == 250.0

    def test_get_time_log_example(self):
        data = get_time_log_example()
        _assert_is_dtype(data, pd.DataFrame)

    def test_get_questionnaire_example(self):
        data = get_questionnaire_example()
        _assert_is_dtype(data, pd.DataFrame)
        # this should throw no error
        pss(find_cols(data, starts_with="PSS")[0])

    def test_get_questionnaire_example_wrong_range(self):
        data = get_questionnaire_example_wrong_range()
        _assert_is_dtype(data, pd.DataFrame)
        # this should throw an error because the PSS values have the wrong value range
        with pytest.raises(ValueRangeError):
            pss(find_cols(data, starts_with="PSS")[0])

    def test_get_stats_example(self):
        data = get_stats_example()
        _assert_is_dtype(data, pd.DataFrame)


_DATA_PATH = Path(__file__).parents[2] / "example_data"
_NESTED_FILE = "stroop/test/stroopwithcontrolkeyboard_raw_VP13_2020-12-13-15-52-02-005.iqdat"


def _checked_in_files():
    files = (p for p in _DATA_PATH.rglob("*") if p.is_file())
    relative = (p.relative_to(_DATA_PATH) for p in files)
    return sorted(
        p.as_posix()
        for p in relative
        if p.name != "__init__.py" and not any(part.startswith((".", "__pycache__")) for part in p.parts)
    )


class _FakeDownloader:
    """Replace pooch's HTTP download by serving the checked-in file (or fixed content)."""

    def __init__(self, content=None, error=None):
        self.content = content
        self.error = error
        self.urls = []

    def __call__(self, url, output_file, pooch_instance):
        self.urls.append(url)
        if self.error is not None:
            raise self.error
        content = self.content
        if content is None:
            content = (_DATA_PATH / url.split("/example_data/")[1]).read_bytes()
        Path(output_file).write_bytes(content)


@pytest.fixture
def cache_path(tmp_path, monkeypatch):
    """Simulate an installation without a local ``example_data`` folder and use a temporary cache folder."""
    path = tmp_path / ".biopsykit_data"
    monkeypatch.setattr(biopsykit.example_data, "_EXAMPLE_DATA_PATH_LOCAL", tmp_path / "not_existing")
    monkeypatch.setattr(biopsykit.example_data, "_EXAMPLE_DATA_PATH_HOME", path)
    return path


def _use_downloader(monkeypatch, downloader):
    monkeypatch.setattr("pooch.core.choose_downloader", lambda *args, **kwargs: downloader)
    return downloader


class TestExampleDataDownload:
    def test_registry_matches_checked_in_data(self):
        assert sorted(EXAMPLE_DATA_REGISTRY) == _checked_in_files()
        for file_name, file_hash in EXAMPLE_DATA_REGISTRY.items():
            assert f"sha256:{pooch.file_hash(_DATA_PATH / file_name)}" == file_hash, file_name

    def test_local_checkout_has_priority(self, monkeypatch):
        downloader = _use_downloader(monkeypatch, _FakeDownloader(error=AssertionError("no download expected")))
        assert biopsykit.example_data._get_data("stats_sample.csv") == _DATA_PATH / "stats_sample.csv"
        assert downloader.urls == []

    @pytest.mark.parametrize("file_name", ["stats_sample.csv", "ecg/ecg_sample_Vp01.bin", _NESTED_FILE])
    def test_first_download_and_offline_cache_hit(self, cache_path, monkeypatch, file_name):
        downloader = _use_downloader(monkeypatch, _FakeDownloader())
        path = biopsykit.example_data._get_data(file_name)

        assert path == cache_path / file_name
        assert path.read_bytes() == (_DATA_PATH / file_name).read_bytes()
        assert downloader.urls == [
            f"https://raw.githubusercontent.com/mad-lab-fau/BioPsyKit/{EXAMPLE_DATA_COMMIT}/example_data/{file_name}"
        ]

        offline = _use_downloader(monkeypatch, _FakeDownloader(error=requests.ConnectionError("offline")))
        assert biopsykit.example_data._get_data(file_name) == path
        assert offline.urls == []

    def test_corrupt_cache_is_replaced_and_other_files_are_kept(self, cache_path, monkeypatch):
        cache_path.mkdir()
        (cache_path / "stats_sample.csv").write_bytes(b"corrupt")
        (cache_path / "condition_list.csv").write_bytes(b"not requested")
        (cache_path / "own_file.txt").write_bytes(b"unrelated")
        _use_downloader(monkeypatch, _FakeDownloader())

        path = biopsykit.example_data._get_data("stats_sample.csv")

        assert path.read_bytes() == (_DATA_PATH / "stats_sample.csv").read_bytes()
        assert (cache_path / "condition_list.csv").read_bytes() == b"not requested"
        assert (cache_path / "own_file.txt").read_bytes() == b"unrelated"

    def test_checksum_failure_raises_and_leaves_no_file(self, cache_path, monkeypatch):
        _use_downloader(monkeypatch, _FakeDownloader(content=b"tampered"))

        with pytest.raises(ValueError, match="does not match the known hash"):
            biopsykit.example_data._get_data("stats_sample.csv")

        assert list(cache_path.iterdir()) == []

    def test_corrupt_cache_offline_raises(self, cache_path, monkeypatch):
        cache_path.mkdir()
        (cache_path / "stats_sample.csv").write_bytes(b"corrupt")
        _use_downloader(monkeypatch, _FakeDownloader(error=requests.ConnectionError("offline")))

        with pytest.raises(requests.ConnectionError):
            biopsykit.example_data._get_data("stats_sample.csv")

        assert [p.name for p in cache_path.iterdir()] == ["stats_sample.csv"]

    def test_public_loader_from_download_matches_local_data(self, cache_path, monkeypatch):
        _use_downloader(monkeypatch, _FakeDownloader())
        downloaded = get_stats_example()
        monkeypatch.undo()
        pd.testing.assert_frame_equal(downloaded, get_stats_example())
