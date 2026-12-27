"""Name of the index level with participant IDs: ``participant`` (default), any other name, or ``subject`` (legacy)."""

import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import biopsykit as bp
from biopsykit.classification.utils import prepare_df_sklearn
from biopsykit.io import (
    load_questionnaire_data,
    load_subject_condition_list,
    load_time_log,
    write_result_dict,
)
from biopsykit.io.biomarker import load_biomarker_results, load_saliva_plate, load_saliva_wide_format, save_saliva
from biopsykit.io.saliva import load_saliva_wide_format as load_saliva_wide_format_wrapper
from biopsykit.protocols import CAR, BaseProtocol
from biopsykit.protocols.plotting import saliva_plot
from biopsykit.saliva import auc, initial_value, max_increase, max_value, mean_se, slope, standard_features
from biopsykit.utils.data_processing import (
    add_subject_conditions,
    exclude_subjects,
    mean_per_subject_dict,
    mean_se_per_phase,
    merge_study_data_dict,
    split_subject_conditions,
)
from biopsykit.utils.dtypes import (
    is_biomarker_raw_dataframe,
    is_saliva_feature_dataframe,
    is_saliva_raw_dataframe,
    is_subject_condition_dataframe,
)
from biopsykit.utils.exceptions import ValidationError

DEPRECATED = "Using 'subject' as default name"
IDS = ["Vp01", "Vp02", "Vp03"]


def _saliva(level):
    index = pd.MultiIndex.from_product([IDS, [0, 1, 2]], names=[level, "sample"])
    values = [1.0, 3.0, 2.0, 2.0, 5.0, 4.0, 1.5, 2.5, 2.0]
    return pd.DataFrame({"cortisol": values, "time": [0, 10, 20] * 3}, index=index)


def _conditions(level):
    return pd.DataFrame({"condition": ["A", "B", "A"]}, index=pd.Index(IDS, name=level))


def _hr_data():
    time = pd.RangeIndex(4, name="time")
    return {
        vp: {
            phase: pd.DataFrame({"heart_rate_bpm": 60.0 + 10 * i + j + np.arange(4)}, index=time)
            for j, phase in enumerate(["Baseline", "Stress"])
        }
        for i, vp in enumerate(IDS)
    }


SALIVA_FUNCTIONS = [
    max_value,
    initial_value,
    max_increase,
    auc,
    lambda data, **kwargs: slope(data, sample_idx=(0, 1), **kwargs),
    standard_features,
    mean_se,
]


@pytest.fixture(autouse=True)
def _no_unexpected_deprecation():
    """Only the tests that expect it may use the legacy name."""
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=DEPRECATED, category=DeprecationWarning)
        yield


class TestSaliva:
    @pytest.mark.parametrize("func", SALIVA_FUNCTIONS)
    def test_same_result_for_all_names(self, func):
        expected = func(_saliva("participant"))
        custom = func(_saliva("vp"), participant_level="vp")
        with pytest.warns(DeprecationWarning, match=DEPRECATED):
            legacy = func(_saliva("subject"))
        assert_frame_equal(custom, expected.rename_axis(index={"participant": "vp"}))
        assert_frame_equal(legacy, expected.rename_axis(index={"participant": "subject"}))

    @pytest.mark.parametrize("func", SALIVA_FUNCTIONS)
    def test_list_of_types_forwards_name(self, func):
        assert set(func(_saliva("vp"), saliva_type=["cortisol"], participant_level="vp")) == {"cortisol"}

    @pytest.mark.parametrize("func", SALIVA_FUNCTIONS)
    def test_unknown_name_raises(self, func):
        with pytest.raises(ValidationError, match="participant"):
            func(_saliva("vp"))

    def test_explicit_legacy_name_does_not_warn(self):
        assert max_value(_saliva("subject"), participant_level="subject").index.names == ["subject"]

    def test_wrong_type_raises_validation_error(self):
        with pytest.raises(ValidationError):
            max_value({"cortisol": 1})

    def test_warning_points_to_user_code(self):
        with pytest.warns(DeprecationWarning, match=DEPRECATED) as record:
            max_value(_saliva("subject"))
        assert {w.filename for w in record if DEPRECATED in str(w.message)} == {__file__}

    @pytest.mark.skipif(sys.platform == "win32", reason="symbolic links require additional permissions on Windows")
    def test_warning_points_to_user_code_symlink(self, tmp_path):
        # package imported via a symbolic link
        link = tmp_path / "link"
        link.symlink_to(Path(bp.__file__).parents[1], target_is_directory=True)
        script = tmp_path / "script.py"
        script.write_text(
            "import warnings\n"
            "import pandas as pd\n"
            "from biopsykit.utils.data_processing import mean_se_per_phase\n"
            "index = pd.MultiIndex.from_product([['Vp01', 'Vp02'], ['A']], names=['subject', 'phase'])\n"
            "with warnings.catch_warnings(record=True) as record:\n"
            "    warnings.simplefilter('always')\n"
            "    mean_se_per_phase(pd.DataFrame({'data': [1.0, 2.0]}, index=index))\n"
            "print([w.filename for w in record if 'participant IDs' in str(w.message)] == [__file__])\n"
        )
        env = {**os.environ, "PYTHONPATH": str(link)}
        result = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, check=True)
        assert result.stdout.split()[-1] == "True"

    def test_plot(self):
        for data, kwargs in [(_saliva("participant"), {}), (_saliva("vp"), {"participant_level": "vp"})]:
            fig, _ = saliva_plot(data, saliva_type="cortisol", **kwargs)
            fig.clf()


@pytest.mark.parametrize(
    ("func", "data"),
    [
        (is_subject_condition_dataframe, _conditions),
        (lambda data, **kwargs: is_biomarker_raw_dataframe(data, "cortisol", **kwargs), _saliva),
        (lambda data, **kwargs: is_saliva_raw_dataframe(data, "cortisol", **kwargs), _saliva),
        (
            lambda data, **kwargs: is_saliva_feature_dataframe(data[["cortisol"]], "cortisol", **kwargs),
            _saliva,
        ),
    ],
)
def test_validators(func, data):
    assert func(data("participant"))
    assert func(data("vp"), participant_level="vp")
    assert not func(data("vp"), raise_exception=False)
    assert not func(data("participant"), raise_exception=False, participant_level="vp")
    with pytest.warns(DeprecationWarning, match=DEPRECATED):
        assert func(data("subject"))


class TestLoaders:
    """The index level is ``participant`` unless configured; only a file column ``subject`` keeps its name."""

    LOADERS = (
        (load_time_log, {"condition": ["A", "B"], "Start": ["10:00", "11:00"]}, {}),
        (load_questionnaire_data, {"condition": ["A", "B"], "Q_01": [1, 2]}, {}),
        (load_subject_condition_list, {"condition": ["A", "B"]}, {}),
        (load_saliva_wide_format, {"S0": [1.0, 2.0], "S1": [2.0, 3.0]}, {"saliva_type": "cortisol"}),
        (load_saliva_wide_format_wrapper, {"S0": [1.0, 2.0], "S1": [2.0, 3.0]}, {"saliva_type": "cortisol"}),
    )

    @pytest.mark.parametrize(("loader", "columns", "kwargs"), LOADERS)
    @pytest.mark.parametrize(
        ("file_col", "options", "level"),
        [
            ("participant", {}, "participant"),
            ("ID", {"subject_col": "ID"}, "participant"),
            ("ID", {"subject_col": "ID", "participant_level": "vp"}, "vp"),
            ("vp", {"participant_level": "vp"}, "vp"),
            ("subject", {"participant_level": "participant"}, "participant"),
            ("subject", {"participant_level": "subject"}, "subject"),
        ],
    )
    def test_level_name(self, tmp_path, loader, columns, kwargs, file_col, options, level):
        path = tmp_path / "data.csv"
        pd.DataFrame({file_col: ["Vp01", "Vp02"], **columns}).to_csv(path, index=False)
        data = loader(path, **kwargs, **options)
        assert data.index.names[0] == level
        assert list(data.index.get_level_values(level).unique()) == ["Vp01", "Vp02"]

    @pytest.mark.parametrize(("loader", "columns", "kwargs"), LOADERS)
    @pytest.mark.parametrize("options", [{}, {"subject_col": "subject"}])
    def test_legacy_column_keeps_name_and_warns(self, tmp_path, loader, columns, kwargs, options):
        path = tmp_path / "data.csv"
        pd.DataFrame({"subject": ["Vp01", "Vp02"], **columns}).to_csv(path, index=False)
        with pytest.warns(DeprecationWarning, match=DEPRECATED):
            data = loader(path, **kwargs, **options)
        assert data.index.names[0] == "subject"

    def test_missing_column_raises(self, tmp_path):
        path = tmp_path / "data.csv"
        pd.DataFrame({"ID": ["Vp01"], "condition": ["A"]}).to_csv(path, index=False)
        with pytest.raises(ValidationError, match="participant"):
            load_subject_condition_list(path)

    @pytest.fixture
    def plate(self, tmp_path):
        path = tmp_path / "plate.xlsx"
        ids = [f"{vp} S{s}" for vp in IDS for s in range(2)]
        data = pd.DataFrame({"sample ID": ids, "cortisol (nmol/l)": np.arange(6.0)})
        data.to_excel(path, index=False, startrow=2)
        return path

    @pytest.mark.parametrize(
        ("options", "level"),
        [
            ({}, "participant"),
            ({"participant_level": "vp"}, "vp"),
            ({"id_col_names": ["vp", "sample"], "participant_level": "vp"}, "vp"),
            ({"id_col_names": ["participant", "sample"]}, "participant"),
        ],
    )
    @pytest.mark.parametrize(
        "condition_list",
        [None, ["A", "B", "A"], {"A": ["Vp01", "Vp03"], "B": ["Vp02"]}, _conditions("participant")],
    )
    def test_plate(self, plate, options, level, condition_list):
        data = load_saliva_plate(plate, "cortisol", condition_list=condition_list, **options)
        assert list(data.index.get_level_values(level).unique()) == IDS
        if condition_list is not None:
            assert data.index.names == ["condition", level, "sample"]
            assert data.xs("Vp02", level=level).index.get_level_values("condition").unique().tolist() == ["B"]

    def test_plate_id_names_without_participant_raise(self, plate):
        with pytest.raises(ValueError, match="participant_level"):
            load_biomarker_results(plate, "cortisol", regex_str=r"(Vp\d+) (S\d+)", id_col_names=["vp", "sample"])

    def test_plate_legacy_id_names(self, plate):
        with pytest.warns(DeprecationWarning, match=DEPRECATED):
            data = load_saliva_plate(plate, "cortisol", id_col_names=["subject", "sample"])
        assert data.index.names == ["subject", "sample"]

    @pytest.mark.parametrize(("level", "options"), [("participant", {}), ("vp", {"participant_level": "vp"})])
    def test_save_saliva_wide(self, tmp_path, level, options):
        path = tmp_path / "saliva.csv"
        save_saliva(path, _saliva(level)[["cortisol"]].rename(index=str), as_wide_format=True, **options)
        assert pd.read_csv(path).columns[0] == level

    def test_write_result_dict_default(self, tmp_path):
        path = tmp_path / "result.csv"
        write_result_dict({"Vp01": pd.DataFrame({"a": [1]})}, path)
        assert pd.read_csv(path).columns[0] == "participant"


class TestDataProcessing:
    def test_exclude_subjects(self):
        for level, kwargs in [("participant", {}), ("vp", {"index_name": "vp"})]:
            result = exclude_subjects(["Vp01"], data=_saliva(level), **kwargs)
            assert list(result.index.get_level_values(level).unique()) == ["Vp02", "Vp03"]
        with pytest.warns(DeprecationWarning, match=DEPRECATED):
            exclude_subjects(["Vp01"], data=_saliva("subject"))
        with pytest.raises(ValueError, match="No 'participant' level"):
            exclude_subjects(["Vp01"], data=_saliva("vp"))

    def test_conditions(self):
        data = _saliva("participant")
        expected = add_subject_conditions(data, _conditions("participant"))
        assert_frame_equal(add_subject_conditions(data, _conditions("vp"), participant_level="vp"), expected)
        merged = merge_study_data_dict(bp.utils.data_processing.rearrange_subject_data_dict(_hr_data()))
        result = split_subject_conditions(merged, _conditions("vp"), participant_level="vp")
        assert list(result["A"]["Stress"].columns) == ["Vp01", "Vp03"]
        assert list(result["B"]["Stress"].columns) == ["Vp02"]

    def test_mean_se_per_phase(self):
        data = _saliva("participant")[["cortisol"]]
        expected = mean_se_per_phase(data)
        custom = data.rename_axis(index={"participant": "vp"})
        assert_frame_equal(mean_se_per_phase(custom, participant_level="vp"), expected)
        with pytest.raises(ValidationError):
            mean_se_per_phase(custom)

    def test_merged_study_data(self):
        study_data = bp.utils.data_processing.rearrange_subject_data_dict(_hr_data())
        merged = merge_study_data_dict(study_data)
        assert merged["Stress"].columns.names == ["participant"]
        merged = merge_study_data_dict(study_data, dict_levels=["phase", "vp"])
        assert merged["Stress"].columns.names == ["vp"]
        assert mean_per_subject_dict(merged, ["phase"], "HR").index.names == ["phase", "participant"]
        result = mean_per_subject_dict(merged, ["phase"], "HR", participant_level="vp")
        assert result.index.names == ["phase", "vp"]

    def test_prepare_df_sklearn(self):
        index = pd.MultiIndex.from_arrays([IDS, [0, 1, 0]], names=["participant", "label"])
        data = pd.DataFrame({"f": [1.0, 2.0, 3.0]}, index=index)
        assert list(prepare_df_sklearn(data)[3]) == IDS
        custom = data.rename_axis(index={"participant": "vp"})
        assert list(prepare_df_sklearn(custom, subject_col="vp")[3]) == IDS
        with pytest.warns(DeprecationWarning, match=DEPRECATED):
            prepare_df_sklearn(data.rename_axis(index={"participant": "subject"}))


class TestProtocol:
    @pytest.mark.parametrize(
        ("options", "level", "condition_level"),
        [
            ({}, "participant", "participant"),
            ({"participant_level": "vp"}, "vp", "vp"),
            ({"participant_level": "vp"}, "vp", "participant"),
        ],
    )
    def test_results(self, options, level, condition_level):
        protocol = BaseProtocol("Test", **options)
        protocol.add_hr_data(_hr_data())
        params = {"add_conditions": _conditions(condition_level)}

        protocol.compute_hr_results("hr", add_conditions=True, params=params)
        assert protocol.hr_results["hr"].index.names == ["condition", level, "phase"]
        fig, _ = protocol.hr_mean_plot("hr")
        fig.clf()

        protocol.compute_hr_above_baseline("above", "Baseline", add_conditions=True, params=params)
        above = protocol.hr_above_baseline_results["above"]
        assert above.index.names == ["condition", level, "phase"]
        assert above.notna().all(axis=None)
        assert set(above.index.get_level_values(level)) == set(IDS)

        protocol.compute_hr_ensemble("ensemble", params={"normalize_to": "Baseline"})
        assert protocol.hr_ensemble["ensemble"]["Stress"].columns.names == [level]

    @pytest.mark.parametrize(("options", "level"), [({}, "participant"), ({"participant_level": "vp"}, "vp")])
    def test_saliva(self, options, level):
        protocol = CAR(**options)
        protocol.add_saliva_data(_saliva(level), saliva_type="cortisol")
        for plot in (protocol.saliva_plot, protocol.car_saliva_plot):
            fig, _ = plot()
            fig.clf()

    def test_legacy_condition_list(self):
        protocol = BaseProtocol("Test")
        protocol.add_hr_data(_hr_data())
        with pytest.warns(DeprecationWarning, match=DEPRECATED):
            protocol.compute_hr_results("hr", add_conditions=True, params={"add_conditions": _conditions("subject")})
        assert protocol.hr_results["hr"].index.names == ["condition", "participant", "phase"]


def test_example_data_uses_default_name():
    for data in [
        bp.example_data.get_condition_list_example(),
        bp.example_data.get_saliva_example(),
        bp.example_data.get_saliva_example_plate_format(),
        bp.example_data.get_hr_result_sample(),
        bp.example_data.get_questionnaire_example(),
        bp.example_data.get_questionnaire_example_wrong_range(),
        bp.example_data.get_stats_example(),
        bp.example_data.get_time_log_example(),
    ]:
        assert "participant" in data.index.names
        assert "subject" not in data.index.names
