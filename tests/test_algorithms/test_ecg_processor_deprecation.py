"""The legacy ``EcgProcessor`` warns with a ``FutureWarning`` on construction and on every public method call."""

import contextlib
import warnings

import neurokit2 as nk
import pandas as pd
import pytest

from biopsykit.example_data import get_ecg_processing_results_path_example
from biopsykit.signals.ecg import EcgProcessor

FS = 256.0


@pytest.fixture(scope="module")
def ecg_data():
    ecg = nk.ecg_simulate(duration=60, sampling_rate=int(FS), noise=0.01, random_state=42)
    index = pd.date_range("2024-01-01 10:00:00", periods=len(ecg), freq=pd.Timedelta(seconds=1 / FS), name="time")
    return pd.DataFrame({"ecg": ecg}, index=index)


@pytest.fixture(scope="module")
def legacy_rpeaks():
    path = get_ecg_processing_results_path_example() / "rpeaks_result_Vp01.xlsx"
    return pd.read_excel(path, sheet_name="Baseline", index_col=0)


def _future_warnings(record):
    # third-party libraries (neurokit, pandas) emit their own FutureWarnings
    return [w for w in record if issubclass(w.category, FutureWarning) and "EcgProcessor" in str(w.message)]


def _make_processor(ecg_data):
    with pytest.warns(FutureWarning):
        return EcgProcessor(data=ecg_data, sampling_rate=FS)


def test_constructor_warns_future_warning_at_caller(ecg_data):
    with pytest.warns(FutureWarning, match="EcgProcessor is deprecated") as record:
        EcgProcessor(data=ecg_data, sampling_rate=FS)
    warning = _future_warnings(record)[0]
    assert "EcgProcessingPipeline" in str(warning.message)
    assert "0.13.1" in str(warning.message)
    # stacklevel=2: warning is attributed to the calling code, not to the library
    assert warning.filename == __file__


def test_ecg_process_warns_once_and_attributes_to_caller(ecg_data):
    processor = _make_processor(ecg_data)
    with pytest.warns(FutureWarning, match="EcgProcessor.ecg_process") as record:
        processor.ecg_process()
    # the internal call of correct_outlier must not warn again
    assert len(_future_warnings(record)) == 1
    assert _future_warnings(record)[0].filename == __file__
    assert "0.15.0" in str(_future_warnings(record)[0].message)
    assert set(processor.rpeaks) == {"Data"}


@pytest.mark.parametrize("method", ["outlier_corrections", "outlier_params_default"])
def test_parameterless_classmethods_warn(method):
    with pytest.warns(FutureWarning, match=f"EcgProcessor.{method}") as record:
        result = getattr(EcgProcessor, method)()
    assert len(_future_warnings(record)) == 1
    assert result


def test_correct_outlier_and_correct_rpeaks_warn(ecg_data, legacy_rpeaks):
    processor = _make_processor(ecg_data)
    with pytest.warns(FutureWarning, match="EcgProcessor.ecg_process"):
        processor.ecg_process()
    with pytest.warns(FutureWarning, match="EcgProcessor.correct_outlier") as record:
        # the legacy logic cannot re-correct already processed results; the deprecation must be raised regardless
        with contextlib.suppress(Exception):
            EcgProcessor.correct_outlier(processor, key="Data")
    assert len(_future_warnings(record)) == 1
    with pytest.warns(FutureWarning, match="EcgProcessor.correct_rpeaks") as record:
        corrected = EcgProcessor.correct_rpeaks(rpeaks=legacy_rpeaks, sampling_rate=FS)
    assert len(_future_warnings(record)) == 1
    assert "R_Peak_Idx" in corrected


def test_hrv_process_and_batch_process_warn_once(ecg_data, legacy_rpeaks):
    with pytest.warns(FutureWarning, match="EcgProcessor.hrv_process") as record:
        # hrv_process calls correct_rpeaks internally, which must not warn again
        hrv = EcgProcessor.hrv_process(rpeaks=legacy_rpeaks, sampling_rate=FS)
    assert len(_future_warnings(record)) == 1
    assert "HRV_MeanNN" in hrv

    processor = _make_processor(ecg_data)
    with pytest.warns(FutureWarning, match="EcgProcessor.ecg_process"):
        processor.ecg_process()
    with pytest.warns(FutureWarning, match="EcgProcessor.hrv_batch_process") as record:
        batch = processor.hrv_batch_process(hrv_types=["hrv_time"])
    assert len(_future_warnings(record)) == 1
    assert list(batch.index) == ["Data"]


def test_rsp_methods_warn(ecg_data):
    processor = _make_processor(ecg_data)
    with pytest.warns(FutureWarning, match="EcgProcessor.ecg_process"):
        processor.ecg_process()
    with pytest.warns(FutureWarning, match="EcgProcessor.ecg_estimate_rsp") as record:
        rsp = EcgProcessor.ecg_estimate_rsp(processor, key="Data")
    assert len(_future_warnings(record)) == 1
    with pytest.warns(FutureWarning, match="EcgProcessor.rsa_process") as record:
        # the RSA estimate itself may fail for the short simulated signal; the deprecation must still be raised
        with contextlib.suppress(Exception):
            EcgProcessor.rsa_process(processor.ecg_result["Data"], rsp, sampling_rate=FS)
    assert len(_future_warnings(record)) == 1


def test_warning_is_not_a_deprecation_warning(ecg_data):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        EcgProcessor(data=ecg_data, sampling_rate=FS)
    assert [w.category for w in record] == [FutureWarning]
