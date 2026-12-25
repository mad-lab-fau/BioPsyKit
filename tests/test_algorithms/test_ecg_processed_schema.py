"""Current-schema ECG validators accept real extractor/pipeline output and keep the legacy ones unchanged."""

import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from biopsykit.example_data import get_ecg_example
from biopsykit.signals.ecg import EcgProcessingPipeline
from biopsykit.signals.ecg.event_extraction import RPeakExtractionNeurokit
from biopsykit.utils.dtypes import (
    ECG_PROCESSED_DATAFRAME_COLUMNS,
    is_ecg_processed_dataframe,
    is_ecg_raw_dataframe,
    is_ecg_result_dataframe,
    is_r_peak_dataframe,
    is_r_peak_result_dataframe,
)
from biopsykit.utils.exceptions import ValidationError

FS = 256.0


@pytest.fixture(scope="module")
def ecg():
    data, fs = get_ecg_example()
    assert fs == FS
    return data[["ecg"]].iloc[: int(30 * FS)]


@pytest.fixture(scope="module")
def extractor(ecg):
    return RPeakExtractionNeurokit().extract(ecg=ecg, sampling_rate_hz=FS)


@pytest.fixture(scope="module")
def pipeline(ecg):
    pipe = EcgProcessingPipeline.get_default_biopsykit_pipeline(compute_hrv=False, handle_missing_events="ignore")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pipe.run(SimpleNamespace(ecg=ecg, sampling_rate_hz=FS))


def test_extractor_output_is_current_schema(extractor, ecg):
    processed = extractor.ecg_processed_
    assert is_ecg_processed_dataframe(processed, require_annotations=True)
    assert list(processed.columns) == ECG_PROCESSED_DATAFRAME_COLUMNS
    assert is_r_peak_result_dataframe(extractor.points_, require_rr_interval=True)
    assert is_ecg_raw_dataframe(ecg)


def test_pipeline_outputs_are_current_schema(pipeline):
    assert is_ecg_processed_dataframe(pipeline.ecg_processed_, require_annotations=True)
    assert is_ecg_processed_dataframe(pipeline.ecg_clean_)
    assert is_r_peak_result_dataframe(pipeline.rpeaks_, require_rr_interval=True)
    assert is_r_peak_result_dataframe(pipeline.rpeaks_raw_, require_rr_interval=True)


def test_empty_results_are_current_schema(ecg):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        short = RPeakExtractionNeurokit().extract(ecg=ecg.iloc[:10], sampling_rate_hz=FS)
    assert len(short.points_) == 0
    assert is_ecg_processed_dataframe(short.ecg_processed_, require_annotations=True)
    assert is_r_peak_result_dataframe(short.points_, require_rr_interval=True)


def test_legacy_validators_reject_current_and_vice_versa(extractor):
    processed = extractor.ecg_processed_
    assert is_ecg_result_dataframe(processed, raise_exception=False) is False
    assert is_r_peak_dataframe(extractor.points_, raise_exception=False) is False
    legacy = pd.DataFrame(
        {c: np.zeros(3) for c in ["ECG_Raw", "ECG_Clean", "ECG_Quality", "ECG_R_Peaks", "R_Peak_Outlier"]}
    )
    assert is_ecg_result_dataframe(legacy)
    assert is_ecg_processed_dataframe(legacy, raise_exception=False) is False
    with pytest.raises(ValidationError, match="legacy ECG result column"):
        is_ecg_processed_dataframe(legacy)


def test_missing_and_invalid_columns(extractor):
    processed = extractor.ecg_processed_
    assert is_ecg_processed_dataframe(processed[["ecg"]])
    with pytest.raises(ValidationError, match="r_peak_indicator"):
        is_ecg_processed_dataframe(processed[["ecg"]], require_annotations=True)
    assert is_ecg_processed_dataframe(processed.drop(columns="ecg"), raise_exception=False) is False
    assert is_ecg_processed_dataframe(processed.assign(ecg="a"), raise_exception=False) is False
    assert is_ecg_processed_dataframe(processed.assign(ecg=True), raise_exception=False) is False
    assert is_ecg_processed_dataframe(processed.assign(ecg_quality=1j), raise_exception=False) is False
    assert is_ecg_processed_dataframe(np.zeros(3), raise_exception=False) is False
    with pytest.raises(ValidationError, match="to be a EcgProcessedDataFrame"):
        is_ecg_processed_dataframe(np.zeros(3))


def test_duplicate_and_multiindex_columns(extractor):
    processed = extractor.ecg_processed_
    duplicated = pd.concat([processed, processed[["ecg"]]], axis=1)
    with pytest.raises(ValidationError, match="duplicated"):
        is_ecg_processed_dataframe(duplicated)
    multi = processed.copy()
    multi.columns = pd.MultiIndex.from_product([["a"], processed.columns])
    assert is_ecg_processed_dataframe(multi, raise_exception=False) is False
    assert (
        is_r_peak_result_dataframe(
            extractor.points_.set_axis(pd.MultiIndex.from_product([["a"], extractor.points_.columns]), axis=1),
            raise_exception=False,
        )
        is False
    )


def test_row_multiindex_and_nan_are_structure_valid(extractor):
    processed = extractor.ecg_processed_.iloc[:20].copy()
    processed.iloc[3, :] = pd.NA
    processed.index = pd.MultiIndex.from_arrays([["s"] * 20, range(20)], names=["subject", "i"])
    assert is_ecg_processed_dataframe(processed, require_annotations=True)
