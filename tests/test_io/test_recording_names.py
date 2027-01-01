"""Tests for the deprecated ``*Dataset`` names of the ``*Recording`` classes."""

import importlib
import pickle
import subprocess
import sys
import warnings

import pandas as pd
import pytest

RENAMED = [
    ("biopsykit.io.biopac", "BiopacDataset", "BiopacRecording"),
    ("biopsykit.io.eeg", "MuseDataset", "MuseRecording"),
    ("biopsykit.io.fibion", "FibionDataset", "FibionRecording"),
    ("biopsykit.io.psg", "PSGDataset", "PSGRecording"),
    ("biopsykit.io.tfm", "TFMDataset", "TFMRecording"),
]


@pytest.mark.parametrize(("module_name", "old_name", "new_name"), RENAMED)
class TestRenamedRecordings:
    def test_old_name_is_deprecated_alias(self, module_name, old_name, new_name):
        module = importlib.import_module(module_name)
        with pytest.warns(
            FutureWarning, match=f"`{old_name}` was renamed to `{new_name}`.*removed in version 1.0"
        ) as record:
            old_class = getattr(module, old_name)
        assert old_class is getattr(module, new_name)
        assert old_class.__name__ == new_name
        # the warning points to the calling code
        assert [warning.filename for warning in record] == [__file__]

    def test_from_import(self, module_name, old_name, new_name):
        namespace = {}
        with pytest.warns(FutureWarning, match=new_name):
            exec(f"from {module_name} import {old_name}", namespace)
        assert namespace[old_name] is getattr(importlib.import_module(module_name), new_name)

    def test_new_name_and_star_import_do_not_warn(self, module_name, old_name, new_name):
        namespace = {}
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            exec(f"from {module_name} import *", namespace)
        assert new_name in namespace
        assert old_name not in namespace

    def test_unknown_attribute(self, module_name, old_name, new_name):
        module = importlib.import_module(module_name)
        with pytest.raises(AttributeError, match="has no attribute 'DoesNotExist'"):
            _ = module.DoesNotExist


def test_unpickle_object_saved_with_old_name():
    from biopsykit.io.eeg import MuseRecording

    # protocol 0 stores the class reference as plain text
    pickled = pickle.dumps(MuseRecording(pd.DataFrame({"TP9": [1.0]}), tz="UTC"), protocol=0)
    assert b"MuseRecording" in pickled
    with pytest.warns(FutureWarning, match="MuseRecording"):
        recording = pickle.loads(pickled.replace(b"MuseRecording", b"MuseDataset"))
    assert type(recording) is MuseRecording
    assert recording.timezone == "UTC"


def test_warning_is_shown_by_default():
    result = subprocess.run(
        [sys.executable, "-c", "from biopsykit.io.eeg import MuseDataset"], capture_output=True, text=True, check=True
    )
    assert "FutureWarning: `MuseDataset` was renamed to `MuseRecording`" in result.stderr
