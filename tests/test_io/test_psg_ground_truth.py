import warnings
from pathlib import Path

import pandas as pd
import pytest

from biopsykit.io.psg import PSGDataset


def _workbook(path: Path, stages: list[str], sheet: str = "Schlafprofil", header_row: int = 7) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = pd.DataFrame({"Epoche": range(1, len(stages) + 1), "Schlafstadium": stages}).set_index("Epoche")
    with pd.ExcelWriter(path) as writer:
        body.to_excel(writer, sheet_name=sheet, startrow=header_row)
    return path


def _instance():
    return PSGDataset.__new__(PSGDataset)


@pytest.fixture
def layout(tmp_path):
    decoy = _workbook(tmp_path / "subj" / "labels" / "PSG_analyse.xlsx", ["DECOY"] * 3)
    requested = _workbook(tmp_path / "other" / "requested.xlsx", ["W", "N2", "REM"])
    edf = tmp_path / "subj" / "edf" / "rec.edf"
    edf.parent.mkdir()
    edf.touch()
    return decoy, requested, edf


@pytest.mark.parametrize("as_type", [str, Path])
def test_explicit_file_loaded_not_decoy(layout, as_type):
    _, requested, _ = layout
    result = PSGDataset.load_ground_truth(None, as_type(requested))
    assert list(result["Schlafstadium"]) == ["W", "N2", "REM"]
    assert result.index.name == "Epoche"
    assert list(result.index) == [1, 2, 3]


def test_explicit_file_next_to_decoy_layout(layout):
    # A workbook placed such that the legacy rule would find the decoy must still win.
    decoy, _, _ = layout
    alt = _workbook(decoy.parent.parent / "edf" / "alt.xlsx", ["N1", "N3"])
    assert list(PSGDataset.load_ground_truth(None, alt)["Schlafstadium"]) == ["N1", "N3"]


@pytest.mark.parametrize("as_type", [str, Path])
def test_missing_file_raises_even_with_decoy(layout, tmp_path, as_type):
    missing = tmp_path / "other" / "missing.xlsx"
    with pytest.raises(FileNotFoundError, match="missing.xlsx"):
        PSGDataset.load_ground_truth(None, as_type(missing))


def test_wrong_sheet_raises(tmp_path):
    path = _workbook(tmp_path / "wrong.xlsx", ["W"], sheet="Other")
    with pytest.raises(ValueError, match="Schlafprofil"):
        PSGDataset.load_ground_truth(None, path)


def test_header_row_is_row_eight(tmp_path):
    path = _workbook(tmp_path / "shifted.xlsx", ["W", "N1"], header_row=3)
    with pytest.raises(ValueError, match="header"):
        PSGDataset.load_ground_truth(None, path)


def test_legacy_path_and_loader_use_project_layout(layout):
    decoy, requested, edf = layout
    assert PSGDataset.legacy_ground_truth_path(edf) == decoy
    assert PSGDataset.legacy_ground_truth_path(str(edf)) == decoy
    assert list(_instance().load_ground_truth_legacy(edf)["Schlafstadium"]) == ["DECOY"] * 3
    assert list(_instance().load_ground_truth_legacy(str(edf))["Schlafstadium"]) == ["DECOY"] * 3
    # the explicit file is independent of the legacy layout
    assert list(PSGDataset.load_ground_truth(None, requested)["Schlafstadium"]) == ["W", "N2", "REM"]


def test_legacy_loader_missing_warns_and_returns_empty(tmp_path):
    edf = tmp_path / "subj" / "edf" / "rec.edf"
    with pytest.warns(UserWarning, match="No ground truth found"):
        result = _instance().load_ground_truth_legacy(edf)
    assert result.empty


def test_explicit_load_emits_no_warning(layout):
    _, requested, _ = layout
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        PSGDataset.load_ground_truth(None, requested)
