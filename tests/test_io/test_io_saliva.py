from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas._testing import assert_frame_equal, assert_index_equal

from biopsykit.example_data import get_saliva_example_plate_format
from biopsykit.io.biomarker import load_biomarker_results
from biopsykit.io.saliva import load_saliva_plate, load_saliva_wide_format, save_saliva
from biopsykit.utils.exceptions import FileExtensionError, ValidationError

TEST_FILE_PATH = Path(__file__).parent.joinpath("../test_data")


@contextmanager
def does_not_raise():
    yield


def time_log_no_index():
    df = pd.DataFrame(
        columns=["subject", "condition", "Baseline", "Intervention", "Stress", "Recovery", "End"], index=range(2)
    )
    return df


def time_log_correct():
    df = pd.DataFrame(
        [
            ["12:32:05", "12:33:10", "12:35:00", "12:39:45", "12:42:00"],
            ["12:54:50", "12:55:50", "12:57:55", "12:58:00", "13:02:10"],
        ],
        columns=["Baseline", "Intervention", "Stress", "Recovery", "End"],
        index=pd.MultiIndex.from_tuples(
            [("Vp01", "Intervention"), ("Vp02", "Control")], names=["subject", "condition"]
        ),
    )
    return df


def time_log_not_continuous_correct():
    df = pd.DataFrame(
        [["12:32:05", "12:33:10", "12:35:00", "12:39:45"], ["12:54:50", "12:55:50", "12:57:55", "12:58:00"]],
        columns=pd.MultiIndex.from_product([["phase1", "phase2"], ["start", "end"]], names=[None, "time"]),
        index=pd.MultiIndex.from_tuples(
            [("Vp01", "Intervention"), ("Vp02", "Control")], names=["subject", "condition"]
        ),
    )
    return df


def subject_condition_list_correct():
    return pd.DataFrame(
        ["Intervention", "Control", "Control", "Intervention"],
        columns=["condition"],
        index=pd.Index(["Vp01", "Vp02", "Vp03", "Vp04"], name="subject"),
    )


def subject_condition_list_correct_dict():
    return {"Control": ["Vp02", "Vp03"], "Intervention": ["Vp01", "Vp04"]}


def questionnaire_data_no_remove():
    return pd.DataFrame(
        {
            "PSS_01": [4, 2, 3, -66, np.nan],
            "PANAS_01": [2, 1, 4, -66, np.nan],
        },
        index=pd.MultiIndex.from_arrays(
            [
                ["Vp01", "Vp02", "Vp03", "Vp04", "Vp05"],
                ["Control", "Intervention", "Intervention", "Control", "Control"],
                ["pre", "pre", "post", "post", "pre"],
            ],
            names=["subject", "condition", "time"],
        ),
    )


def questionnaire_data_replace_missing():
    return pd.DataFrame(
        {
            "PSS_01": [4, 2, 3, np.nan, np.nan],
            "PANAS_01": [2, 1, 4, np.nan, np.nan],
        },
        index=pd.MultiIndex.from_arrays(
            [
                ["Vp01", "Vp02", "Vp03", "Vp04", "Vp05"],
                ["Control", "Intervention", "Intervention", "Control", "Control"],
                ["pre", "pre", "post", "post", "pre"],
            ],
            names=["subject", "condition", "time"],
        ),
    )


def questionnaire_data_remove_nan():
    return pd.DataFrame(
        {
            "PSS_01": [4, 2, 3, -66],
            "PANAS_01": [2, 1, 4, -66],
        },
        index=pd.MultiIndex.from_arrays(
            [
                ["Vp01", "Vp02", "Vp03", "Vp04"],
                ["Control", "Intervention", "Intervention", "Control"],
                ["pre", "pre", "post", "post"],
            ],
            names=["subject", "condition", "time"],
        ),
    )


def questionnaire_data_replace_missing_remove_nan():
    return pd.DataFrame(
        {
            "PSS_01": [4, 2, 3],
            "PANAS_01": [2, 1, 4],
        },
        index=pd.MultiIndex.from_arrays(
            [["Vp01", "Vp02", "Vp03"], ["Control", "Intervention", "Intervention"], ["pre", "pre", "post"]],
            names=["subject", "condition", "time"],
        ),
    )


def result_dict_correct():
    return {
        "Vp01": pd.DataFrame(columns=["data"], index=pd.Index(range(2), name="time")),
        "Vp02": pd.DataFrame(columns=["data"], index=pd.Index(range(2), name="time")),
        "Vp03": pd.DataFrame(columns=["data"], index=pd.Index(range(2), name="time")),
    }


def saliva_data_invalid_format():
    index = pd.MultiIndex.from_product([["Vp01", "Vp02", "Vp03"], ["S0", "S1", "S2", "S3"]], names=["ID", "value"])
    return pd.DataFrame(
        {"cortisol": [0.1, 0.2, 0.3, 0.4, 0.11, 0.21, 0.31, 0.41, 0.12, 0.22, 0.32, 0.42]},
        index=index,
    )


def saliva_data_samples():
    index = pd.MultiIndex.from_product(
        [["Vp01", "Vp02", "Vp03"], ["S0", "S1", "S2", "S3"]], names=["subject", "sample"]
    )
    return pd.DataFrame(
        {"cortisol": [0.1, 0.2, 0.3, 0.4, 0.11, 0.21, 0.31, 0.41, 0.12, 0.22, 0.32, 0.42]},
        index=index,
    )


def saliva_data_samples_days():
    index = pd.MultiIndex.from_product(
        [["Vp01", "Vp02"], ["T1", "T2"], ["S0", "S1", "S2"]],
        names=["subject", "day", "sample"],
    )
    return pd.DataFrame(
        {
            "cortisol": [
                0.1,
                0.2,
                0.3,
                0.15,
                0.25,
                0.35,
                0.11,
                0.21,
                0.31,
                0.16,
                0.26,
                0.36,
            ]
        },
        index=index,
    )


def saliva_data_samples_time():
    index = pd.MultiIndex.from_product(
        [["Vp01", "Vp02", "Vp03"], ["S0", "S1", "S2", "S3"]], names=["subject", "sample"]
    )
    return pd.DataFrame(
        {"cortisol": [0.1, 0.2, 0.3, 0.4, 0.11, 0.21, 0.31, 0.41, 0.12, 0.22, 0.32, 0.42], "time": [0, 10, 20, 30] * 3},
        index=index,
    )


def saliva_data_samples_condition():
    index = pd.MultiIndex.from_tuples(
        [
            ("Control", "Vp01", "S0"),
            ("Control", "Vp01", "S1"),
            ("Control", "Vp01", "S2"),
            ("Control", "Vp01", "S3"),
            ("Intervention", "Vp02", "S0"),
            ("Intervention", "Vp02", "S1"),
            ("Intervention", "Vp02", "S2"),
            ("Intervention", "Vp02", "S3"),
            ("Control", "Vp03", "S0"),
            ("Control", "Vp03", "S1"),
            ("Control", "Vp03", "S2"),
            ("Control", "Vp03", "S3"),
        ],
        names=["condition", "subject", "sample"],
    )
    return pd.DataFrame(
        {"cortisol": [0.1, 0.2, 0.3, 0.4, 0.11, 0.21, 0.31, 0.41, 0.12, 0.22, 0.32, 0.42]},
        index=index,
    )


def saliva_data_samples_time_condition():
    index = pd.MultiIndex.from_tuples(
        [
            ("Control", "Vp01", "S0"),
            ("Control", "Vp01", "S1"),
            ("Control", "Vp01", "S2"),
            ("Control", "Vp01", "S3"),
            ("Intervention", "Vp02", "S0"),
            ("Intervention", "Vp02", "S1"),
            ("Intervention", "Vp02", "S2"),
            ("Intervention", "Vp02", "S3"),
            ("Control", "Vp03", "S0"),
            ("Control", "Vp03", "S1"),
            ("Control", "Vp03", "S2"),
            ("Control", "Vp03", "S3"),
        ],
        names=["condition", "subject", "sample"],
    )
    return pd.DataFrame(
        {"cortisol": [0.1, 0.2, 0.3, 0.4, 0.11, 0.21, 0.31, 0.41, 0.12, 0.22, 0.32, 0.42], "time": [0, 10, 20, 30] * 3},
        index=index,
    )


class TestIoSaliva:
    @pytest.mark.parametrize(
        (
            "file_path",
            "saliva_type",
            "sample_id_col",
            "data_col",
            "id_col_names",
            "regex_str",
            "sample_times",
            "condition_list",
            "expected",
        ),
        [
            ("cortisol_plate_samples.xlsx", "cortisol", None, None, None, None, None, None, does_not_raise()),
            ("cortisol_plate_samples.xlsx", "cortisol", "sample ID", None, None, None, None, None, does_not_raise()),
            (
                "cortisol_plate_samples.xlsx",
                "cortisol",
                "sample ID",
                "cortisol (nmol/l)",
                None,
                None,
                None,
                None,
                does_not_raise(),
            ),
            (
                "cortisol_plate_samples.xlsx",
                "cortisol",
                "sample ID",
                "cortisol (nmol/l)",
                ["subject", "sample"],
                r"(Vp\d+) (S\d)",
                None,
                None,
                does_not_raise(),
            ),
            (
                "cortisol_plate_samples.xlsx",
                "cortisol",
                "sample ID",
                "cortisol (nmol/l)",
                None,
                r"(Vp\d+) (S\d)",
                None,
                None,
                does_not_raise(),
            ),
            (
                "cortisol_plate_samples.xlsx",
                "cortisol",
                "sample ID",
                "cortisol (nmol/l)",
                None,
                r"(Vp\d+) (S\d)",
                [0, 10, 20, 30],
                None,
                does_not_raise(),
            ),
            (
                "cortisol_plate_samples.xlsx",
                "cortisol",
                "sample ID",
                "cortisol (nmol/l)",
                None,
                r"(Vp\d+) (S\d)",
                None,
                ["Control", "Condition", "Control"],
                does_not_raise(),
            ),
            (
                "cortisol_plate_samples.xlsx",
                "cortisol",
                "sample ID",
                "cortisol (nmol/l)",
                None,
                r"(Vp\d+) (S\d)",
                None,
                ["Control", "Condition", "Control", "Condition"],
                pytest.raises(ValueError),
            ),
            (
                "cortisol_plate_samples.csv",
                "cortisol",
                None,
                None,
                None,
                None,
                None,
                None,
                pytest.raises(FileExtensionError),
            ),
            ("cortisol_plate_samples.xlsx", "amylase", None, None, None, None, None, None, pytest.raises(ValueError)),
            (
                "cortisol_plate_samples.xlsx",
                "cortisol",
                "sample",
                None,
                None,
                None,
                None,
                None,
                pytest.raises(ValueError),
            ),
            (
                "cortisol_plate_samples.xlsx",
                "cortisol",
                None,
                "data",
                None,
                None,
                None,
                None,
                pytest.raises(ValueError),
            ),
            (
                "cortisol_plate_samples.xlsx",
                "cortisol",
                None,
                None,
                None,
                "test",
                None,
                None,
                pytest.raises(ValueError),
            ),
            (
                "cortisol_plate_samples.xlsx",
                "cortisol",
                None,
                None,
                None,
                r"Vp\d{2} S(\d)",
                None,
                None,
                pytest.raises(ValueError),
            ),
            (
                "cortisol_plate_samples.xlsx",
                "cortisol",
                None,
                None,
                None,
                None,
                [0, 10, 20, 30, 40],
                None,
                pytest.raises(ValueError),
            ),
            (
                "cortisol_plate_samples.xlsx",
                "cortisol",
                None,
                None,
                ["subject", "day", "sample"],
                None,
                None,
                None,
                pytest.raises(ValueError),
            ),
            (
                "cortisol_plate_samples_wrong_number.xlsx",
                "cortisol",
                None,
                None,
                None,
                None,
                None,
                None,
                pytest.raises(ValueError),
            ),
        ],
    )
    def test_load_saliva_plate_raises(
        self,
        file_path,
        saliva_type,
        sample_id_col,
        data_col,
        id_col_names,
        regex_str,
        sample_times,
        condition_list,
        expected,
    ):
        with expected:
            load_saliva_plate(
                file_path=TEST_FILE_PATH.joinpath(file_path),
                saliva_type=saliva_type,
                sample_id_col=sample_id_col,
                data_col=data_col,
                id_col_names=id_col_names,
                regex_str=regex_str,
                sample_times=sample_times,
                condition_list=condition_list,
            )

    @pytest.mark.parametrize(
        ("file_path", "id_col_names", "regex_str", "expected"),
        [
            (
                "cortisol_plate_samples.xlsx",
                ["subject", "sample"],
                r"(Vp\d+) (S\d)",
                pd.MultiIndex.from_product(
                    [["Vp01", "Vp02", "Vp03"], ["S0", "S1", "S2", "S3"]], names=["subject", "sample"]
                ),
            ),
            (
                "cortisol_plate_samples.xlsx",
                ["subject", "sample"],
                r"(Vp\w+) (S\w)",
                pd.MultiIndex.from_product(
                    [["Vp01", "Vp02", "Vp03"], ["S0", "S1", "S2", "S3"]], names=["subject", "sample"]
                ),
            ),
            (
                "cortisol_plate_samples.xlsx",
                ["subject", "sample"],
                r"(Vp\d{2}) (S\d)",
                pd.MultiIndex.from_product(
                    [["Vp01", "Vp02", "Vp03"], ["S0", "S1", "S2", "S3"]], names=["subject", "sample"]
                ),
            ),
            (
                "cortisol_plate_samples.xlsx",
                ["subject", "sample"],
                r"Vp(\w+) S(\d)",
                pd.MultiIndex.from_product([["01", "02", "03"], ["0", "1", "2", "3"]], names=["subject", "sample"]),
            ),
            (
                "cortisol_plate_samples_days.xlsx",
                ["subject", "day", "sample"],
                r"(Vp\d+) (T\d) (S\d)",
                pd.MultiIndex.from_product(
                    [["Vp01", "Vp02"], ["T1", "T2"], ["S0", "S1", "S2"]],
                    names=["subject", "day", "sample"],
                ),
            ),
            (
                "cortisol_plate_samples.xlsx",
                ["subject", "sample"],
                r"(Vp\d+) (S\d+)",
                pd.MultiIndex.from_product(
                    [["Vp01", "Vp02", "Vp03"], ["S0", "S1", "S2", "S3"]], names=["subject", "sample"]
                ),
            ),
            (
                "cortisol_plate_samples_days.xlsx",
                ["subject", "day", "sample"],
                r"(Vp\d+) (T\d+) (S\d+)",
                pd.MultiIndex.from_product(
                    [["Vp01", "Vp02"], ["T1", "T2"], ["S0", "S1", "S2"]],
                    names=["subject", "day", "sample"],
                ),
            ),
            (
                "cortisol_plate_samples_days.xlsx",
                ["subject", "day", "sample"],
                r"Vp(\d+) (T\d) S(\d)",
                pd.MultiIndex.from_product(
                    [["01", "02"], ["T1", "T2"], ["0", "1", "2"]],
                    names=["subject", "day", "sample"],
                ),
            ),
        ],
    )
    def test_load_saliva_plate_regex(self, file_path, id_col_names, regex_str, expected):
        data_out = load_saliva_plate(
            TEST_FILE_PATH.joinpath(file_path), saliva_type="cortisol", id_col_names=id_col_names, regex_str=regex_str
        )
        assert_index_equal(data_out.index, expected)

    @pytest.mark.parametrize(
        ("file_path", "id_col_names", "sample_times", "condition_list", "regex_str", "expected"),
        [
            ("cortisol_plate_samples.xlsx", None, None, None, r"(Vp\d+) (S\d)", saliva_data_samples()),
            ("cortisol_plate_samples.xlsx", None, [0, 10, 20, 30], None, r"(Vp\d+) (S\d)", saliva_data_samples_time()),
            (
                "cortisol_plate_samples.xlsx",
                None,
                [0, 10, 20, 30],
                ["Control", "Intervention", "Control"],
                r"(Vp\d+) (S\d)",
                saliva_data_samples_time_condition(),
            ),
            (
                "cortisol_plate_samples.xlsx",
                None,
                [0, 10, 20, 30],
                {"Control": ["Vp01", "Vp03"], "Intervention": ["Vp02"]},
                r"(Vp\d+) (S\d)",
                saliva_data_samples_time_condition(),
            ),
            (
                "cortisol_plate_samples.xlsx",
                None,
                [0, 10, 20, 30],
                pd.DataFrame(
                    {"subject": ["Vp01", "Vp02", "Vp03"], "condition": ["Control", "Intervention", "Control"]}
                ).set_index("subject"),
                r"(Vp\d+) (S\d)",
                saliva_data_samples_time_condition(),
            ),
            (
                "cortisol_plate_samples.xlsx",
                None,
                None,
                ["Control", "Intervention", "Control"],
                r"(Vp\d+) (S\d)",
                saliva_data_samples_condition(),
            ),
            ("cortisol_plate_samples_days.xlsx", None, None, None, r"(Vp\d+) (T\d) (S\d)", saliva_data_samples_days()),
        ],
    )
    def test_load_saliva_plate(self, file_path, id_col_names, sample_times, condition_list, regex_str, expected):
        data_out = load_saliva_plate(
            TEST_FILE_PATH.joinpath(file_path),
            saliva_type="cortisol",
            id_col_names=id_col_names,
            regex_str=regex_str,
            sample_times=sample_times,
            condition_list=condition_list,
        )
        assert_frame_equal(data_out, expected.rename_axis(index={"subject": "participant"}))

    @pytest.mark.parametrize(
        ("file_path", "expected"),
        [
            ("cortisol_plate_samples_empty.xlsx", pytest.raises(ValueError)),
        ],
    )
    def test_load_saliva_plate_empty_sample(self, file_path, expected):
        with expected:
            load_saliva_plate(
                TEST_FILE_PATH.joinpath(file_path),
                saliva_type="cortisol",
            )

    @pytest.mark.parametrize(
        ("input_data", "saliva_type", "file_path", "expected"),
        [
            (saliva_data_samples(), "cortisol", "test_saliva.csv", does_not_raise()),
            (saliva_data_samples(), "cortisol", "test_saliva.xlsx", does_not_raise()),
            (saliva_data_samples(), "cortisol", "test_saliva.xls", pytest.raises(FileExtensionError)),
            (saliva_data_samples_time(), "cortisol", "test_saliva_time.csv", does_not_raise()),
            (saliva_data_samples_days(), "cortisol", "test_saliva_days.csv", does_not_raise()),
            (saliva_data_samples_condition(), "cortisol", "test_saliva_condition.csv", does_not_raise()),
            (saliva_data_samples_time_condition(), "cortisol", "test_saliva_condition.csv", does_not_raise()),
            (saliva_data_samples(), "amylase", "test_saliva.csv", pytest.raises(ValidationError)),
            (saliva_data_samples(), "cortisol", "test_saliva.txt", pytest.raises(FileExtensionError)),
            (saliva_data_invalid_format(), "cortisol", "test_saliva.csv", pytest.raises(ValidationError)),
        ],
    )
    def test_save_saliva_raises(self, input_data, saliva_type, file_path, expected, tmp_path):
        out_path = tmp_path.joinpath(file_path)
        with expected:
            save_saliva(out_path, input_data, saliva_type=saliva_type)
        if not isinstance(expected, type(does_not_raise())):
            assert not out_path.exists()

    def test_save_saliva_xlsx_roundtrip(self, tmp_path):
        data = saliva_data_samples()
        wide_path = tmp_path.joinpath("saliva_wide.xlsx")
        save_saliva(wide_path, data, saliva_type="cortisol", as_wide_format=True)
        loaded_wide = pd.read_excel(wide_path, index_col=0)
        expected_wide = data.unstack(level="sample")
        expected_wide.columns = ["_".join(col) for col in expected_wide.columns]
        assert_frame_equal(loaded_wide, expected_wide)

        long_path = tmp_path.joinpath("saliva_long.xlsx")
        save_saliva(long_path, data, saliva_type="cortisol", as_wide_format=False)
        loaded_long = pd.read_excel(long_path, index_col=[0, 1])
        assert_frame_equal(loaded_long, data)

    def test_save_saliva_cleans_up_on_failed_write(self, tmp_path, monkeypatch):
        out_path = tmp_path.joinpath("saliva.xlsx")

        def _raise(*args, **kwargs):
            raise RuntimeError("write failure")

        monkeypatch.setattr(pd.DataFrame, "to_excel", _raise)
        with pytest.raises(RuntimeError, match="write failure"):
            save_saliva(out_path, saliva_data_samples(), saliva_type="cortisol")
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize(
        ("file_path", "subject_col", "condition_col", "additional_index_cols", "sample_times", "expected"),
        [
            ("cortisol_wide_samples.xlsx", None, None, None, None, does_not_raise()),
            ("cortisol_wide_samples.csv", None, None, None, None, does_not_raise()),
            ("cortisol_wide_samples.csv", None, None, [], None, does_not_raise()),
            ("cortisol_wide_samples.csv", "subject", None, None, None, does_not_raise()),
            ("cortisol_wide_samples.csv", "subject", None, None, [0, 10, 20, 30], does_not_raise()),
            ("cortisol_wide_samples.csv", "ID", None, None, None, pytest.raises(ValidationError)),
            ("cortisol_wide_samples.csv", None, None, "day", None, pytest.raises(ValidationError)),
            ("cortisol_wide_samples_other_names.csv", None, None, None, None, pytest.raises(ValidationError)),
            ("cortisol_wide_samples_other_names.csv", "ID", None, None, None, does_not_raise()),
            ("cortisol_wide_samples.csv", None, "condition", None, None, pytest.raises(ValidationError)),
            ("cortisol_wide_samples.csv", None, None, None, [0, 10, 20, 30, 40], pytest.raises(ValueError)),
            ("cortisol_wide_samples.csv", None, None, None, [10, 0, 20, 30, 40], pytest.raises(ValueError)),
            ("cortisol_wide_samples_condition.csv", None, None, None, None, does_not_raise()),
            ("cortisol_wide_samples_condition.csv", None, "condition", None, None, does_not_raise()),
            ("cortisol_wide_samples_condition.csv", None, "Group", None, None, pytest.raises(ValidationError)),
            (
                "cortisol_wide_samples_condition_other_names.csv",
                None,
                None,
                None,
                None,
                does_not_raise(),
            ),  # works but result is not in the correct format
            (
                "cortisol_wide_samples_condition_other_names.csv",
                None,
                "condition",
                None,
                None,
                pytest.raises(ValidationError),
            ),
            (
                "cortisol_wide_samples_condition_other_names.csv",
                None,
                "Group",
                None,
                None,
                does_not_raise(),
            ),
            (
                "cortisol_wide_samples_days.csv",
                None,
                None,
                None,
                None,
                does_not_raise(),
            ),  # works but result is not in the correct format
            ("cortisol_wide_samples_days.csv", None, None, "day", None, does_not_raise()),
            ("cortisol_wide_samples_days.csv", None, None, ["day"], None, does_not_raise()),
        ],
    )
    def test_load_saliva_wide_format_raises(
        self, file_path, subject_col, condition_col, additional_index_cols, sample_times, expected
    ):
        with expected:
            load_saliva_wide_format(
                TEST_FILE_PATH.joinpath(file_path),
                saliva_type="cortisol",
                subject_col=subject_col,
                condition_col=condition_col,
                sample_times=sample_times,
                additional_index_cols=additional_index_cols,
            )

    @pytest.mark.parametrize(
        ("file_path", "subject_col", "condition_col", "sample_times", "additional_index_cols", "expected"),
        [
            ("cortisol_wide_samples.xlsx", None, None, None, None, saliva_data_samples()),
            ("cortisol_wide_samples.csv", None, None, None, None, saliva_data_samples()),
            ("cortisol_wide_samples.csv", "subject", None, None, None, saliva_data_samples()),
            ("cortisol_wide_samples.csv", "subject", None, [0, 10, 20, 30], None, saliva_data_samples_time()),
            (
                "cortisol_wide_samples_other_names.csv",
                "ID",
                None,
                None,
                None,
                saliva_data_samples().rename_axis(index={"subject": "participant"}),
            ),
            ("cortisol_wide_samples_condition.csv", None, None, None, None, saliva_data_samples_condition()),
            ("cortisol_wide_samples_condition.csv", None, "condition", None, None, saliva_data_samples_condition()),
            (
                "cortisol_wide_samples_condition_other_names.csv",
                None,
                "Group",
                None,
                None,
                saliva_data_samples_condition(),
            ),
            ("cortisol_wide_samples_days.csv", None, None, None, "day", saliva_data_samples_days()),
        ],
    )
    def test_load_saliva_wide_format(
        self, file_path, subject_col, condition_col, sample_times, additional_index_cols, expected
    ):
        data_out = load_saliva_wide_format(
            TEST_FILE_PATH.joinpath(file_path),
            saliva_type="cortisol",
            subject_col=subject_col,
            condition_col=condition_col,
            sample_times=sample_times,
            additional_index_cols=additional_index_cols,
        )
        assert_frame_equal(data_out, expected)


def _write_plate_file(file_path: Path, sample_ids, biomarker_col: str = "cortisol (nmol/l)") -> Path:
    data = pd.DataFrame({"sample ID": sample_ids, biomarker_col: np.arange(len(sample_ids), dtype=float)})
    with pd.ExcelWriter(file_path) as writer:
        data.to_excel(writer, index=False, startrow=2)
    return file_path


class TestIoPlateSampleIds:
    """Sample identifiers with more than one digit (#114)."""

    def test_default_regex_multi_digit_samples(self, tmp_path):
        sample_ids = [f"Vp{subject:02d} S{sample}" for subject in (1, 2) for sample in range(12)]
        file_path = _write_plate_file(tmp_path.joinpath("plate.xlsx"), sample_ids)

        data_out = load_saliva_plate(file_path, saliva_type="cortisol")

        expected_index = pd.MultiIndex.from_product(
            [["Vp01", "Vp02"], [f"S{sample}" for sample in range(12)]], names=["participant", "sample"]
        )
        assert_index_equal(data_out.index, expected_index)
        # "Vp01 S10" and "Vp01 S1" are distinct samples with their own values
        assert data_out.loc[("Vp01", "S1"), "cortisol"] == 1.0
        assert data_out.loc[("Vp01", "S10"), "cortisol"] == 10.0
        assert data_out.loc[("Vp02", "S11"), "cortisol"] == 23.0

    def test_day_regex_multi_digit_days(self, tmp_path):
        sample_ids = [f"Vp01 T{day} S{sample}" for day in (1, 10) for sample in (1, 10)]
        file_path = _write_plate_file(tmp_path.joinpath("plate_days.xlsx"), sample_ids)

        data_out = load_saliva_plate(file_path, saliva_type="cortisol", regex_str=r"(Vp\d+) (T\d+) (S\d+)")

        expected_index = pd.MultiIndex.from_product(
            [["Vp01"], ["T1", "T10"], ["S1", "S10"]], names=["participant", "day", "sample"]
        )
        assert_index_equal(data_out.index, expected_index)
        assert data_out["cortisol"].tolist() == [0.0, 1.0, 2.0, 3.0]

    @pytest.mark.parametrize(
        ("regex_str", "match"),
        [
            (r"(Vp\d+) (S\d)", r"\('Vp01', 'S1'\): \['Vp01 S1', 'Vp01 S10'\]"),
            (r"(Vp\d+) S(\d)", r"\('Vp01', '1'\): \['Vp01 S1', 'Vp01 S10'\]"),
        ],
    )
    def test_single_digit_regex_duplicates_raise(self, tmp_path, regex_str, match):
        sample_ids = [f"Vp01 S{sample}" for sample in range(11)]
        file_path = _write_plate_file(tmp_path.joinpath("plate.xlsx"), sample_ids)

        with pytest.raises(ValueError, match=match):
            load_saliva_plate(file_path, saliva_type="cortisol", regex_str=regex_str)

    def test_duplicate_rows_raise(self, tmp_path):
        file_path = _write_plate_file(tmp_path.joinpath("plate.xlsx"), ["Vp01 S0", "Vp01 S1", "Vp01 S1"])

        with pytest.raises(ValueError, match=r"\('Vp01', 'S1'\): \['Vp01 S1', 'Vp01 S1'\]"):
            load_saliva_plate(file_path, saliva_type="cortisol")

    def test_load_biomarker_results_default_regex_multi_character_ids(self, tmp_path):
        sample_ids = [f"VP01-T{day}-B{sample}" for day in (1, 10) for sample in (1, 10)]
        file_path = _write_plate_file(tmp_path.joinpath("biomarker.xlsx"), sample_ids)

        data_out = load_biomarker_results(file_path, biomarker_type="cortisol")

        expected_index = pd.MultiIndex.from_product(
            [["VP01"], ["T1", "T10"], ["B1", "B10"]], names=["participant", "day", "sample"]
        )
        assert_index_equal(data_out.index, expected_index)

    @pytest.mark.parametrize(
        "file_path",
        ["cortisol_plate_samples.xlsx", "cortisol_plate_samples_days.xlsx"],
    )
    def test_multi_digit_regex_unchanged_for_single_digit_ids(self, file_path):
        single, multi = (
            (r"(Vp\d+) (S\d)", r"(Vp\d+) (S\d+)")
            if "days" not in file_path
            else (r"(Vp\d+) (T\d) (S\d)", r"(Vp\d+) (T\d+) (S\d+)")
        )
        file_path = TEST_FILE_PATH.joinpath(file_path)
        assert_frame_equal(
            load_saliva_plate(file_path, saliva_type="cortisol", regex_str=multi),
            load_saliva_plate(file_path, saliva_type="cortisol", regex_str=single),
        )

    def test_example_data_unchanged(self):
        assert_frame_equal(
            get_saliva_example_plate_format(), get_saliva_example_plate_format(regex_str=r"(Vp\d+) (S\d)")
        )


@pytest.mark.parametrize(
    ("analyte", "data_col", "kwargs"),
    [
        ("crp", "CRP (µg/ml)", {}),
        ("progesterone", "progesterone (pg/ml)", {"data_col": "progesterone (pg/ml)"}),
        ("estradiol", "E2 (pmol/l)", {"data_col": "E2 (pmol/l)"}),
    ],
)
def test_load_saliva_plate_additional_analytes(tmp_path, analyte, data_col, kwargs):
    file_path = tmp_path.joinpath("plate.xlsx")
    raw = pd.DataFrame(
        {"sample ID": ["Vp01 S1", "Vp01 S2", "Vp01 S10"], data_col: [3.5, "no sample", 0.25], "other": [1, 2, 3]}
    )
    with pd.ExcelWriter(file_path) as writer:
        raw.to_excel(writer, index=False, startrow=2)

    data = load_saliva_plate(file_path, analyte, regex_str=r"(Vp\d+) (S\d+)", **kwargs)

    assert list(data.columns) == [analyte]
    assert list(data.index.get_level_values("sample")) == ["S1", "S2", "S10"]
    np.testing.assert_array_equal(data[analyte], [3.5, np.nan, 0.25])


@pytest.mark.parametrize("analyte", ["progesterone", "estradiol"])
def test_load_saliva_plate_without_default_column_raises(tmp_path, analyte):
    file_path = tmp_path.joinpath("plate.xlsx")
    file_path.touch()
    with pytest.raises(ValueError, match="'data_col'"):
        load_saliva_plate(file_path, analyte)


@pytest.mark.parametrize("analyte", ["crp", "progesterone", "estradiol"])
def test_load_saliva_wide_format_additional_analytes(tmp_path, analyte):
    file_path = tmp_path.joinpath("wide.csv")
    pd.DataFrame({"participant": ["Vp02", "Vp01"], "S1": [1.5, np.nan], "S2": [2.0, 3.0], "S10": [4.0, 5.0]}).to_csv(
        file_path, index=False
    )

    data = load_saliva_wide_format(file_path, analyte, sample_times=[0, 10, 30])

    assert list(data.columns) == [analyte, "time"]
    assert list(data.index.get_level_values("sample")) == ["S1", "S2", "S10"] * 2
    np.testing.assert_array_equal(data[analyte], [1.5, 2.0, 4.0, np.nan, 3.0, 5.0])
