"""CSV-only Fibion loading must work without the optional EDF backend."""

import subprocess
import sys


def test_csv_works_and_edf_reports_missing_extra_without_mne(tmp_path):
    csv_path = tmp_path / "ecg-recording.csv"
    csv_path.write_text(
        "Timestamp,Sample\n1000.0,1\n1000.5,2\nFooter\nFooter\nFooter\nUTC Timestamp at start: 1000000 ms\n"
    )
    # A fresh interpreter prevents incidental imports from hiding this boundary.
    script = """
import sys
sys.modules["mne"] = None
from biopsykit.io.fibion import FibionDataset
dataset = FibionDataset.from_csv_file(sys.argv[1])
assert dataset.ecg["ecg"].tolist() == [1, 2]
assert dataset.ecg.index.tolist() == [0.0, 0.5]
assert dataset.sampling_rate_hz_ecg == 2
assert dataset.start_time_unix.timestamp() == 1000
try:
    FibionDataset.from_edf_file("ecg-recording.edf")
except ImportError as error:
    assert "biopsykit[mne]" in str(error)
    assert "bioread" not in str(error)
    assert error.__cause__ is not None
else:
    raise AssertionError("EDF loading requires MNE")
"""
    result = subprocess.run([sys.executable, "-c", script, str(csv_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_edf_backend_remains_called_with_existing_arguments():
    # Exercise the lazy import with a stand-in backend without needing an EDF fixture.
    script = """
import sys
from types import ModuleType
import pandas as pd
from biopsykit.io.fibion import FibionDataset
assert "mne" not in sys.modules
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
dataset = FibionDataset.from_edf_file("ecg-recording.edf")
assert len(calls) == 1 and str(calls[0][0]) == "ecg-recording.edf" and calls[0][1] is False
assert dataset.sampling_rate_hz_ecg == 100
assert dataset.start_time_unix == pd.Timestamp("2026-01-01", tz="UTC")
pd.testing.assert_frame_equal(
    dataset.ecg, pd.DataFrame({"ecg": [1.0, 2.0]}, index=pd.Index([0.0, 0.01], name="time"))
)
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
