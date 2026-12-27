"""Test Fibion loading with and without the optional EDF backend."""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from biopsykit.io.fibion import FibionRecording

EDF_PATH = Path(__file__).parent / "../test_data/fibion/ecg-synthetic.edf"


def test_fibion_optional_mne_backend(tmp_path):
    csv_path = tmp_path / "ecg-recording.csv"
    csv_path.write_text(
        "Timestamp,Sample\n1000.0,1\n1000.5,2\nFooter\nFooter\nFooter\nUTC Timestamp at start: 1000000 ms\n"
    )
    # A fresh interpreter prevents incidental imports from hiding this boundary.
    script = """
import sys
from pathlib import Path
from types import ModuleType
import pandas as pd
from biopsykit.io.fibion import FibionRecording
dataset = FibionRecording.from_csv_file(sys.argv[1])
assert "mne" not in sys.modules
assert dataset.ecg["ecg"].tolist() == [1, 2]
assert dataset.ecg.index.tolist() == [0.0, 0.5]
assert dataset.sampling_rate_hz_ecg == 2
assert dataset.start_time_unix.timestamp() == 1000
for path_type in (Path, str):
    folder_dataset = FibionRecording.from_folder(path_type(Path(sys.argv[1]).parent))
    pd.testing.assert_frame_equal(folder_dataset.ecg, dataset.ecg)
    assert folder_dataset.sampling_rate_hz_ecg == dataset.sampling_rate_hz_ecg
    assert folder_dataset.start_time_unix == dataset.start_time_unix
assert "mne" not in sys.modules

sys.modules["mne"] = None
try:
    FibionRecording.from_edf_file("ecg-recording.edf")
except ImportError as error:
    assert "biopsykit[mne]" in str(error)
    assert "bioread" not in str(error)
    assert error.__cause__ is not None
else:
    raise AssertionError("EDF loading requires MNE")

# Exercise the lazy import with a stand-in backend without needing an EDF fixture.
calls = []
class Raw:
    info = {"meas_date": pd.Timestamp("2026-01-01", tz="UTC"), "sfreq": 100}
    ch_names = ["ECG"]
    def to_data_frame(self, **kwargs):
        return pd.DataFrame({"time": [0.0, 0.01], "ECG": [1.0, 2.0]})
def read_raw_edf(path, verbose):
    calls.append((path, verbose))
    return Raw()
mne = ModuleType("mne")
io = ModuleType("mne.io")
io.read_raw_edf = read_raw_edf
mne.io = io
sys.modules["mne"] = mne
sys.modules["mne.io"] = io
dataset = FibionRecording.from_edf_file("ecg-recording.edf")
assert len(calls) == 1 and str(calls[0][0]) == "ecg-recording.edf" and calls[0][1] is False
assert dataset.sampling_rate_hz_ecg == 100
assert dataset.start_time_unix == pd.Timestamp("2026-01-01", tz="UTC")
pd.testing.assert_frame_equal(
    dataset.ecg, pd.DataFrame({"ecg": [1.0, 2.0]}, index=pd.Index([0.0, 0.01], name="time"))
)
"""
    result = subprocess.run([sys.executable, "-c", script, str(csv_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("path_type", [Path, str])
def test_fibion_load_edf_file_and_folder(path_type):
    pytest.importorskip("mne")
    # The synthetic EDF has one ECG channel sampled at 4 Hz for one second,
    # starting at midnight UTC on January 1, 2026. Its physical and digital
    # ranges are identical, so stored integers represent microvolts directly.
    expected = pd.DataFrame({"ecg": [-100.0, 0.0, 100.0, 200.0]}, index=pd.Index([0.0, 0.25, 0.5, 0.75], name="time"))
    for dataset in (
        FibionRecording.from_edf_file(path_type(EDF_PATH)),
        FibionRecording.from_folder(path_type(EDF_PATH.parent)),
    ):
        pd.testing.assert_frame_equal(dataset.ecg, expected)
        assert dataset.sampling_rate_hz_ecg == 4
        assert dataset.start_time_unix == pd.Timestamp("2026-01-01", tz="UTC")
        assert dataset.channels == ["ecg"]
