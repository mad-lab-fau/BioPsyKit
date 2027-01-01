"""Verify optional model loading with local artifacts."""

import subprocess
import sys

import pytest
import sklearn
from sklearn.linear_model import LinearRegression

from biopsykit.signals.icg.event_extraction import _pretrained_models as models


def test_icg_without_skops():
    """Import ICG and select a fitted regressor before requesting the optional loader."""
    script = """
import sys
from unittest.mock import patch
from sklearn.linear_model import LinearRegression

sys.modules["skops"] = None
from biopsykit.signals.icg.event_extraction import BPointExtractionAbelStuehler2026, get_b_point_abelstuehler2026_model

model = LinearRegression().fit([[0], [1]], [1, 2])
assert BPointExtractionAbelStuehler2026(model=model)._get_model() is model
with patch("pooch.Pooch.fetch", side_effect=AssertionError("unexpected download")):
    try:
        get_b_point_abelstuehler2026_model()
    except ImportError as error:
        assert "biopsykit[skops]" in str(error)
        assert error.__cause__.name == "skops"
    else:
        raise AssertionError("Expected an installation hint for skops")
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.fixture
def local_artifact(tmp_path, monkeypatch):
    """Replace the download and isolate the model cache between tests."""
    path = tmp_path / "model.skops"
    monkeypatch.setattr(models._POOCH, "fetch", lambda name, progressbar: str(path))
    models.get_b_point_abelstuehler2026_model.cache_clear()
    yield path
    models.get_b_point_abelstuehler2026_model.cache_clear()


@pytest.mark.parametrize("wrapped", [False, True])
def test_load_local_model(local_artifact, wrapped):
    """Both the bare regressor and the versioned artifact produce the fitted prediction."""
    sio = pytest.importorskip("skops.io")
    model = LinearRegression().fit([[0], [1]], [1, 2])
    artifact = {"model": model, "sklearn_version": sklearn.__version__} if wrapped else model
    sio.dump(artifact, local_artifact)
    loaded = models.get_b_point_abelstuehler2026_model()
    assert loaded.predict([[2]])[0] == pytest.approx(3)


def test_warn_on_training_version_mismatch(local_artifact):
    """Keep the version check for downloaded model dictionaries."""
    sio = pytest.importorskip("skops.io")
    model = LinearRegression().fit([[0], [1]], [1, 2])
    sio.dump({"model": model, "sklearn_version": "0.1"}, local_artifact)
    with pytest.warns(UserWarning, match=r"trained with scikit-learn 0\.1,"):
        loaded = models.get_b_point_abelstuehler2026_model()
    assert loaded.predict([[2]])[0] == pytest.approx(3)


class _UnregisteredModel:
    pass


def test_reject_unregistered_type(local_artifact):
    """Refuse unexpected types before deserialization."""
    sio = pytest.importorskip("skops.io")
    sio.dump(_UnregisteredModel(), local_artifact)
    with pytest.raises(ValueError, match="_UnregisteredModel"):
        models.get_b_point_abelstuehler2026_model()
