from contextlib import contextmanager
from pathlib import Path

import pytest

from biopsykit.utils.exceptions import FileExtensionError
from biopsykit.utils.file_handling import _glob_files, get_subject_dirs, is_excel_file, mkdirs

TEST_FILE_PATH = Path(__file__).parent.joinpath("../test_data/load_hr_subject_dict_folder")


@contextmanager
def does_not_raise():
    yield


class TestUtilsFileHandling:
    @pytest.mark.parametrize("dir_list", [["test1", "test2", "test3"], "test_dir"])
    def test_mkdirs(self, dir_list, tmp_path):
        # ensure pathlib
        tmp_path = Path(tmp_path)
        if isinstance(dir_list, str):
            # only one directory as string
            dir_list = tmp_path.joinpath(dir_list)
        else:
            # list of directories
            dir_list = [tmp_path.joinpath(s) for s in dir_list]
        mkdirs(dir_list)
        ac_dir_list = [p for p in tmp_path.glob("*") if p.is_dir()]
        if isinstance(dir_list, Path):
            # only one directory as string (now it's a path)
            assert dir_list in ac_dir_list
        else:
            # list of directories
            assert all(p in ac_dir_list for p in dir_list)

    @pytest.mark.parametrize(
        ("base_path", "pattern", "expected"),
        [
            (TEST_FILE_PATH, "Vp*", does_not_raise()),
            (TEST_FILE_PATH.joinpath("dir"), "Vp*", pytest.raises(FileNotFoundError)),
        ],
    )
    def test_get_subject_dirs_raises(self, base_path, pattern, expected):
        with expected:
            get_subject_dirs(base_path, pattern)

    @pytest.mark.parametrize(("base_path", "pattern", "expected"), [(TEST_FILE_PATH, "Vp*", ["Vp03", "Vp04", "Vp05"])])
    def test_get_subject_dirs(self, base_path, pattern, expected):
        subject_dirs = get_subject_dirs(base_path, pattern)
        assert all(TEST_FILE_PATH.joinpath(p) in subject_dirs for p in expected)

    @pytest.mark.parametrize(
        ("file_name", "expected"),
        [
            ("test.xlsx", does_not_raise()),
            ("test.xls", does_not_raise()),
            ("test.csv", pytest.raises(FileExtensionError)),
            ("", pytest.raises(FileExtensionError)),
        ],
    )
    def test_is_excel_file_exception(self, file_name, expected):
        with expected:
            is_excel_file(file_name)

    @pytest.mark.parametrize(
        ("file_name", "expected"),
        [
            ("test.xlsx", True),
            ("test.xls", True),
            ("test.csv", False),
            ("", False),
        ],
    )
    def test_is_excel_file_bool(self, file_name, expected):
        assert is_excel_file(file_name, raise_exception=False) == expected


def test_glob_files_sorted_and_ignores_appledouble_files(tmp_path):
    for name in ["b.edf", "a.edf", "._a.edf", "._b.edf", ".hidden.edf", "c.txt"]:
        tmp_path.joinpath(name).write_bytes(b"x")
    assert [p.name for p in _glob_files(tmp_path, "*.edf")] == [".hidden.edf", "a.edf", "b.edf"]
    assert _glob_files(str(tmp_path), "*.csv") == []


def test_get_subject_dirs_ignores_appledouble_entries(tmp_path):
    tmp_path.joinpath("Vp01").mkdir()
    tmp_path.joinpath("._Vp01").mkdir()
    assert [p.name for p in get_subject_dirs(tmp_path, "Vp*")] == ["Vp01"]
