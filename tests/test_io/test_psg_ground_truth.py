import warnings
from pathlib import Path

import pandas as pd
import pytest

from biopsykit.io.psg import PSGRecording


def _workbook(path: Path, stages: list[str], sheet: str = "Schlafprofil", header_row: int = 7) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = pd.DataFrame({"Epoche": range(1, len(stages) + 1), "Schlafstadium": stages}).set_index("Epoche")
    with pd.ExcelWriter(path) as writer:
        body.to_excel(writer, sheet_name=sheet, startrow=header_row)
    return path


def _stages(df: pd.DataFrame) -> list[str]:
    return list(df["Schlafstadium"])


@pytest.fixture
def dataset():
    return PSGRecording({}, {})


@pytest.fixture
def layout(tmp_path):
    """Legacy layout with decoy ``subj/labels/PSG_analyse.xlsx``; alternate workbook and EDFs in ``subj/edf``."""
    decoy = _workbook(tmp_path / "subj" / "labels" / "PSG_analyse.xlsx", ["DECOY"] * 3)
    alt = _workbook(tmp_path / "subj" / "edf" / "alt.xlsx", ["N1", "N3"])
    edf = tmp_path / "subj" / "edf" / "rec.edf"
    edf.touch()
    return decoy, alt, edf


@pytest.mark.parametrize("as_type", [str, Path])
def test_explicit_file_loaded_not_decoy(dataset, layout, as_type):
    _, alt, _ = layout
    result = dataset.load_ground_truth(as_type(alt))
    assert _stages(result) == ["N1", "N3"]
    assert result.index.name == "Epoche"
    assert list(result.index) == [1, 2]


@pytest.mark.parametrize("as_type", [str, Path])
def test_missing_file_raises_where_legacy_lookup_hits_decoy(dataset, layout, as_type):
    missing = layout[1].parent / "missing.xlsx"
    with pytest.raises(FileNotFoundError, match="missing.xlsx"):
        dataset.load_ground_truth(as_type(missing))


@pytest.mark.parametrize("as_type", [str, Path])
def test_missing_edf_raises_file_not_found(dataset, layout, as_type):
    absent = layout[1].parent / "absent.edf"
    with pytest.raises(FileNotFoundError, match="absent.edf"):
        dataset.load_ground_truth(as_type(absent))


@pytest.mark.parametrize("as_type", [str, Path])
def test_existing_edf_raises_pointing_to_legacy_loader(dataset, layout, as_type):
    _, _, edf = layout
    with pytest.raises(ValueError, match="load_ground_truth_legacy"):
        dataset.load_ground_truth(as_type(edf))


@pytest.mark.parametrize("as_type", [str, Path])
def test_directory_raises_is_a_directory(dataset, layout, as_type):
    with pytest.raises(IsADirectoryError):
        dataset.load_ground_truth(as_type(layout[1].parent))


def test_wrong_sheet_raises(dataset, tmp_path):
    path = _workbook(tmp_path / "wrong.xlsx", ["W"], sheet="Other")
    with pytest.raises(ValueError, match="Schlafprofil"):
        dataset.load_ground_truth(path)


def test_header_row_is_row_eight(dataset, tmp_path):
    path = _workbook(tmp_path / "shifted.xlsx", ["W", "N1"], header_row=3)
    with pytest.raises(ValueError, match="header"):
        dataset.load_ground_truth(path)


@pytest.mark.parametrize("as_type", [str, Path])
def test_legacy_migration_from_edf(dataset, layout, as_type):
    decoy, alt, edf = layout
    assert PSGRecording.legacy_ground_truth_path(as_type(edf)) == decoy
    assert _stages(dataset.load_ground_truth_legacy(as_type(edf))) == ["DECOY"] * 3
    assert _stages(dataset.load_ground_truth(PSGRecording.legacy_ground_truth_path(as_type(edf)))) == ["DECOY"] * 3
    # the explicit file is independent of the legacy layout
    assert _stages(dataset.load_ground_truth(as_type(alt))) == ["N1", "N3"]


def test_legacy_loader_missing_warns_and_returns_empty(dataset, tmp_path):
    edf = tmp_path / "subj" / "edf" / "rec.edf"
    with pytest.warns(UserWarning, match="No ground truth found"):
        result = dataset.load_ground_truth_legacy(edf)
    assert result.empty


def test_legacy_loader_directory_is_not_reported_as_missing(dataset, tmp_path):
    edf = tmp_path / "subj" / "edf" / "rec.edf"
    (tmp_path / "subj" / "labels" / "PSG_analyse.xlsx").mkdir(parents=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(IsADirectoryError):
            dataset.load_ground_truth_legacy(edf)


def test_explicit_load_emits_no_warning(dataset, layout):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dataset.load_ground_truth(layout[1])
