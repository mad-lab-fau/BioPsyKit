"""Tests for the raw impedance (``icg``) vs. derivative (``icg_der``) ICG input schemas (#99)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from biopsykit.signals.ecg.segmentation import HeartbeatSegmentationNeurokit
from biopsykit.signals.icg.event_extraction import (
    BPointExtractionAbelStuehler2026,
    BPointExtractionArbol2017IsoelectricCrossings,
    BPointExtractionArbol2017SecondDerivative,
    BPointExtractionArbol2017ThirdDerivative,
    BPointExtractionDebski1993SecondDerivative,
    BPointExtractionDrost2022,
    BPointExtractionForouzanfar2018,
    BPointExtractionLozano2007LinearRegression,
    BPointExtractionLozano2007QuadraticRegression,
    BPointExtractionMiljkovic2022,
    BPointExtractionPale2021,
    BPointExtractionSherwood1990,
    BPointExtractionStern1985,
    CPointExtractionScipyFindPeaks,
)
from biopsykit.signals.icg.preprocessing import IcgPreprocessingBandpass
from biopsykit.utils.dtypes import is_icg_derivative_dataframe, is_icg_raw_dataframe
from biopsykit.utils.exceptions import ValidationError

TEST_FILE_PATH = Path(__file__).parent.joinpath("../test_data/pep")
FS = 1000

DERIVATIVE_B_POINT_ALGORITHMS = [
    BPointExtractionArbol2017IsoelectricCrossings,
    BPointExtractionArbol2017SecondDerivative,
    BPointExtractionArbol2017ThirdDerivative,
    BPointExtractionDebski1993SecondDerivative,
    BPointExtractionDrost2022,
    BPointExtractionForouzanfar2018,
    BPointExtractionMiljkovic2022,
    BPointExtractionPale2021,
    BPointExtractionSherwood1990,
    BPointExtractionStern1985,
]
LOZANO_ALGORITHMS = [BPointExtractionLozano2007LinearRegression, BPointExtractionLozano2007QuadraticRegression]


@pytest.fixture(scope="module")
def pep_data():
    ecg = pd.read_csv(TEST_FILE_PATH.joinpath("pep_test_ecg.csv"), index_col=0)
    icg_der = pd.read_csv(TEST_FILE_PATH.joinpath("pep_test_icg.csv"), index_col=0)
    heartbeats = HeartbeatSegmentationNeurokit().extract(ecg=ecg, sampling_rate_hz=FS).heartbeat_list_
    c_points = CPointExtractionScipyFindPeaks().extract(icg=icg_der, heartbeats=heartbeats, sampling_rate_hz=FS).points_
    return {"icg_der": icg_der, "heartbeats": heartbeats, "c_points": c_points}


def _as_raw(icg_der: pd.DataFrame) -> pd.DataFrame:
    """Same values, labeled as raw impedance (the pre-fix code treated this exactly like a derivative)."""
    return icg_der.rename(columns={"icg_der": "icg"})


def test_validators_distinguish_schemas():
    der = pd.DataFrame({"icg_der": [0.0, 1.0]})
    raw = pd.DataFrame({"icg": [0.0, 1.0]})
    assert is_icg_derivative_dataframe(der)
    assert is_icg_raw_dataframe(raw)
    assert is_icg_derivative_dataframe(raw, raise_exception=False) is False
    assert is_icg_raw_dataframe(der, raise_exception=False) is False
    assert is_icg_derivative_dataframe(pd.DataFrame({"other": [1.0]}), raise_exception=False) is False
    assert is_icg_derivative_dataframe(der["icg_der"], raise_exception=False) is False


def test_derivative_validator_error_names_raw_input():
    with pytest.raises(ValidationError, match=r"'icg' \(raw impedance\).*not differentiated implicitly"):
        is_icg_derivative_dataframe(pd.DataFrame({"icg": [0.0, 1.0]}))
    with pytest.raises(ValidationError, match="icg_der"):
        is_icg_derivative_dataframe(pd.DataFrame({"other": [0.0, 1.0]}))


def test_c_point_rejects_raw_and_keeps_derivative_result(pep_data):
    kwargs = {"heartbeats": pep_data["heartbeats"], "sampling_rate_hz": FS}
    with pytest.raises(ValidationError, match="IcgDerivativeDataFrame"):
        CPointExtractionScipyFindPeaks().extract(icg=_as_raw(pep_data["icg_der"]), **kwargs)
    result = CPointExtractionScipyFindPeaks().extract(icg=pep_data["icg_der"], **kwargs).points_
    assert result["c_point_sample"].tolist()[:5] == [590, 1177, 1817, 2452, 3192]
    assert result["c_point_sample"].notna().all()


@pytest.mark.parametrize("algo_cls", DERIVATIVE_B_POINT_ALGORITHMS, ids=lambda c: c.__name__)
def test_b_point_rejects_raw_and_accepts_derivative(algo_cls, pep_data):
    kwargs = {"heartbeats": pep_data["heartbeats"], "c_points": pep_data["c_points"], "sampling_rate_hz": FS}
    with pytest.raises(ValidationError, match="IcgDerivativeDataFrame"):
        algo_cls().extract(icg=_as_raw(pep_data["icg_der"]), **kwargs)
    # the same values labeled as derivative are accepted
    assert len(algo_cls().extract(icg=pep_data["icg_der"], **kwargs).points_) == len(pep_data["heartbeats"])


def test_b_point_derivative_reference_values(pep_data):
    kwargs = {"heartbeats": pep_data["heartbeats"], "c_points": pep_data["c_points"], "sampling_rate_hz": FS}
    b = BPointExtractionDrost2022().extract(icg=pep_data["icg_der"], **kwargs).points_
    assert b["b_point_sample"].tolist()[:5] == [535, 1115, 1718, 2383, 3093]


LOZANO_REFERENCE_B_POINTS = [
    (BPointExtractionLozano2007LinearRegression, 1, [544, 1130, 1759]),
    (BPointExtractionLozano2007QuadraticRegression, 1, [544, 1130, 1756]),
    (BPointExtractionLozano2007LinearRegression, 3, [550, 1131, 1751]),
    (BPointExtractionLozano2007QuadraticRegression, 3, [549, 1131, 1750]),
]


@pytest.mark.parametrize(
    ("algo_cls", "window", "expected_first_three"),
    LOZANO_REFERENCE_B_POINTS,
    ids=lambda v: v.__name__ if isinstance(v, type) else str(v),
)
def test_lozano_requires_derivative_schema_like_all_b_point_algorithms(
    algo_cls, window, expected_first_three, pep_data
):
    kwargs = {"heartbeats": pep_data["heartbeats"], "c_points": pep_data["c_points"], "sampling_rate_hz": FS}
    with pytest.raises(ValidationError, match="IcgDerivativeDataFrame"):
        algo_cls(moving_average_window=window).extract(icg=_as_raw(pep_data["icg_der"]), **kwargs)
    points = algo_cls(moving_average_window=window).extract(icg=pep_data["icg_der"], **kwargs).points_
    assert len(points) == len(pep_data["heartbeats"])
    assert points["b_point_sample"].tolist()[:3] == expected_first_three


@pytest.mark.parametrize("method", IcgPreprocessingBandpass.PREPROCESSING_METHODS)
def test_preprocessing_rejects_raw_and_keeps_derivative_result(method, pep_data):
    der = pep_data["icg_der"]
    with pytest.raises(ValidationError, match="not differentiated implicitly"):
        IcgPreprocessingBandpass(method=method).clean(icg=_as_raw(der), sampling_rate_hz=FS)
    out = IcgPreprocessingBandpass(method=method).clean(icg=der, sampling_rate_hz=FS).icg_clean_
    assert list(out.columns) == ["icg_der"]
    assert np.isfinite(out["icg_der"]).all()


def test_preprocessing_butterworth_reference_values(pep_data):
    out = IcgPreprocessingBandpass().clean(icg=pep_data["icg_der"], sampling_rate_hz=FS).icg_clean_
    np.testing.assert_allclose(out["icg_der"].iloc[1000:1003], [0.1126, 0.0986, 0.0838], atol=1e-4)


def test_integrated_impedance_labeled_icg_is_not_processed(pep_data):
    """Raw impedance Z (Ohm) is the integral of -dZ/dt. Before, labeled ``icg`` it gave all-NaN C-points silently."""
    z = pd.DataFrame(
        {"icg": 25.0 - np.cumsum(pep_data["icg_der"]["icg_der"].to_numpy()) / FS}, index=pep_data["icg_der"].index
    )
    with pytest.raises(ValidationError, match="raw impedance"):
        CPointExtractionScipyFindPeaks().extract(icg=z, heartbeats=pep_data["heartbeats"], sampling_rate_hz=FS)


def test_abelstuehler2026_rejects_raw_before_loading_model(pep_data, monkeypatch):
    def _fail(self):
        raise AssertionError("the model must not be loaded for invalid input")

    monkeypatch.setattr(BPointExtractionAbelStuehler2026, "_get_model", _fail)
    kwargs = {"heartbeats": pep_data["heartbeats"], "c_points": pep_data["c_points"], "sampling_rate_hz": FS}
    raw = _as_raw(pep_data["icg_der"])
    with pytest.raises(ValidationError, match="IcgDerivativeDataFrame"):
        BPointExtractionAbelStuehler2026().extract(icg=raw, **kwargs)
    with pytest.raises(ValidationError, match="IcgDerivativeDataFrame"):
        BPointExtractionAbelStuehler2026.extract_training_features(
            icg=raw, b_points=pep_data["c_points"].rename(columns={"c_point_sample": "b_point_sample"}), **kwargs
        )
