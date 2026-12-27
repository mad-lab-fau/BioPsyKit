"""Regression tests for #97: heartbeat, Q-peak and B-point tables are matched by heartbeat ID."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from biopsykit.signals.ecg.event_extraction import QPeakExtractionMartinez2004Neurokit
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
from biopsykit.signals.icg.outlier_correction import (
    OutlierCorrectionDummy,
    OutlierCorrectionForouzanfar2018,
    OutlierCorrectionLinearInterpolation,
)
from biopsykit.signals.pep import PepExtraction
from biopsykit.utils.dtypes import is_b_point_dataframe, is_pep_result_dataframe
from biopsykit.utils.exceptions import ValidationError

TEST_FILE_PATH = Path(__file__).parent.parent / "test_data" / "pep"
FS = 1000


def _ids(values):
    return pd.Index(values, name="heartbeat_id")


@pytest.fixture
def minimal_tables():
    """The minimal tables of the issue example (valid for the three dataframe validators)."""
    idx = _ids([0])
    h = pd.DataFrame({"start_sample": [0], "end_sample": [100], "r_peak_sample": [40]}, index=idx).astype("Int64")
    q = pd.DataFrame({"q_peak_sample": [30]}, index=idx).astype("Int64")
    b = pd.DataFrame({"b_point_sample": [60]}, index=idx).astype("Int64")
    return h, q, b


@pytest.fixture
def enriched_tables():
    """Three beats with all optional columns, as written by the producers (PEP: 300, 400, 600 ms at 100 Hz)."""
    idx = _ids([10, 20, 30])
    h = pd.DataFrame(
        {
            "start_time": [0.0, 1.0, 2.0],
            "start_sample": [0, 100, 200],
            "end_sample": [100, 200, 300],
            "r_peak_sample": [40, 140, 240],
            "rr_interval_sample": [100, 100, 100],
        },
        index=idx,
    ).astype({"start_sample": "Int64", "end_sample": "Int64", "r_peak_sample": "Int64", "rr_interval_sample": "Int64"})
    q = pd.DataFrame({"q_peak_sample": [30, 130, 230], "nan_reason": [None] * 3}, index=idx).astype(
        {"q_peak_sample": "Int64", "nan_reason": "object"}
    )
    b = pd.DataFrame({"b_point_sample": [60, 170, 290], "nan_reason": [None] * 3}, index=idx).astype(
        {"b_point_sample": "Int64", "nan_reason": "object"}
    )
    return h, q, b


@pytest.fixture(scope="module")
def producer_tables():
    """Run the real producers: segmentation, Q-peak, C-point and B-point extraction on the test recording."""
    ecg = pd.read_csv(TEST_FILE_PATH / "pep_test_ecg.csv", index_col=0)
    icg = pd.read_csv(TEST_FILE_PATH / "pep_test_icg.csv", index_col=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        heartbeats = HeartbeatSegmentationNeurokit().extract(ecg=ecg, sampling_rate_hz=FS).heartbeat_list_
        q = QPeakExtractionMartinez2004Neurokit().extract(ecg=ecg, heartbeats=heartbeats, sampling_rate_hz=FS).points_
        c = CPointExtractionScipyFindPeaks().extract(icg=icg, heartbeats=heartbeats, sampling_rate_hz=FS).points_
        b = BPointExtractionForouzanfar2018().extract(icg=icg, heartbeats=heartbeats, c_points=c, sampling_rate_hz=FS)
    return heartbeats, q, c, b.points_


def test_minimal_tables_are_accepted(minimal_tables):
    """Tables that pass the three validators are accepted; absent diagnostics stay missing (nothing is invented)."""
    h, q, b = minimal_tables

    result = (
        PepExtraction().extract(heartbeats=h, q_peak_samples=q, b_point_samples=b, sampling_rate_hz=100).pep_results_
    )

    assert result.loc[0, "pep_sample"] == 30
    assert result.loc[0, "pep_ms"] == 300.0
    assert result[["rr_interval_sample", "rr_interval_ms", "heart_rate_bpm", "nan_reason"]].isna().all(axis=None)
    assert "heartbeat_start_time" not in result.columns
    is_pep_result_dataframe(result)


def test_enriched_tables_keep_diagnostics(enriched_tables):
    """Optional columns are passed through with the documented units (ms from samples and sampling rate)."""
    h, q, b = enriched_tables

    result = (
        PepExtraction().extract(heartbeats=h, q_peak_samples=q, b_point_samples=b, sampling_rate_hz=100).pep_results_
    )

    assert result["pep_ms"].tolist() == [300.0, 400.0, 600.0]
    assert result["rr_interval_ms"].tolist() == [1000.0] * 3
    assert result["heart_rate_bpm"].tolist() == [60.0] * 3
    assert result["heartbeat_start_time"].tolist() == [0.0, 1.0, 2.0]


@pytest.mark.parametrize("missing", ["q", "b", "both"])
def test_missing_nan_reason_is_handled_consistently(enriched_tables, missing):
    """Dropping ``nan_reason`` from an event table never changes the PEP values; reasons of the other table remain."""
    h, q, b = enriched_tables
    q = q.assign(q_peak_sample=pd.array([30, pd.NA, 230], dtype="Int64"), nan_reason=[None, "no_q_peak", None])
    b = b.assign(b_point_sample=pd.array([60, 170, pd.NA], dtype="Int64"), nan_reason=[None, None, "c_point_nan"])
    full = PepExtraction().extract(heartbeats=h, q_peak_samples=q, b_point_samples=b, sampling_rate_hz=100).pep_results_
    q_in = q.drop(columns="nan_reason") if missing in ("q", "both") else q
    b_in = b.drop(columns="nan_reason") if missing in ("b", "both") else b

    result = (
        PepExtraction()
        .extract(heartbeats=h, q_peak_samples=q_in, b_point_samples=b_in, sampling_rate_hz=100)
        .pep_results_
    )

    pd.testing.assert_frame_equal(result.drop(columns="nan_reason"), full.drop(columns="nan_reason"))
    expected = full["nan_reason"].copy()
    if missing in ("q", "both"):
        expected.loc[20] = None
    if missing in ("b", "both"):
        expected.loc[30] = None
    assert result["nan_reason"].fillna("none").tolist() == expected.fillna("none").tolist()


def test_producer_to_consumer_pipeline(producer_tables):
    """Real producer output flows through the validators into the PEP result; values are pinned."""
    heartbeats, q, _, b = producer_tables

    result = (
        PepExtraction()
        .extract(heartbeats=heartbeats, q_peak_samples=q, b_point_samples=b, sampling_rate_hz=FS)
        .pep_results_
    )

    assert result.index.equals(heartbeats.index)
    assert len(result) == 15
    # 1000 Hz: one sample is one millisecond
    pd.testing.assert_series_equal(result["pep_ms"], result["pep_sample"] / FS * 1000, check_names=False)
    assert result["pep_ms"].isna().sum() == 0
    # pinned values of the first, a middle, and the last heartbeat (Q-peak, B-point and PEP in samples)
    expected = {0: (423, 486, 63), 5: (3693, 3791, 98), 14: (9572, 9662, 90)}
    for beat, (q_sample, b_sample, pep_sample) in expected.items():
        assert result.loc[beat, ["q_peak_sample", "b_point_sample", "pep_sample"]].tolist() == [
            q_sample,
            b_sample,
            pep_sample,
        ]
    assert result["rr_interval_sample"].equals(heartbeats["rr_interval_sample"].astype("Int64"))


def test_reordered_tables_are_matched_by_id(producer_tables):
    """Shuffling the rows of the event tables does not change which heartbeat a PEP value belongs to."""
    heartbeats, q, _, b = producer_tables
    algorithm = PepExtraction()
    expected = algorithm.extract(
        heartbeats=heartbeats, q_peak_samples=q, b_point_samples=b, sampling_rate_hz=FS
    ).pep_results_

    result = (
        algorithm.clone()
        .extract(
            heartbeats=heartbeats,
            q_peak_samples=q.iloc[::-1],
            b_point_samples=b.sample(frac=1, random_state=0),
            sampling_rate_hz=FS,
        )
        .pep_results_
    )

    pd.testing.assert_frame_equal(result, expected)


def test_reordered_heartbeats_define_result_order(enriched_tables):
    """The result follows the order of ``heartbeats`` and keeps each beat's values."""
    h, q, b = enriched_tables

    result = (
        PepExtraction()
        .extract(heartbeats=h.iloc[::-1], q_peak_samples=q, b_point_samples=b, sampling_rate_hz=100)
        .pep_results_
    )

    assert result.index.tolist() == [30, 20, 10]
    assert result["pep_ms"].tolist() == [600.0, 400.0, 300.0]


@pytest.mark.parametrize("table", ["heartbeats", "q_peak_samples", "b_point_samples"])
@pytest.mark.parametrize("problem", ["duplicate", "missing", "extra"])
def test_invalid_heartbeat_ids_raise(enriched_tables, table, problem):
    """Duplicate, missing or additional IDs raise instead of silently producing NaN or dropping beats."""
    tables = dict(zip(["heartbeats", "q_peak_samples", "b_point_samples"], enriched_tables))
    t = tables[table]
    if problem == "duplicate":
        t = t.set_axis(_ids([10, 10, 30]))
    elif problem == "missing":
        t = t.iloc[:-1]
    else:
        t = pd.concat([t, t.iloc[[0]].set_axis(_ids([99]))])
    tables[table] = t

    with pytest.raises(ValidationError, match="heartbeat IDs"):
        PepExtraction().extract(**tables, sampling_rate_hz=100)


def test_empty_heartbeats_with_events_raise(enriched_tables):
    """Event tables with IDs that do not exist in empty heartbeats are an error, not an empty result."""
    h, q, b = enriched_tables

    with pytest.raises(ValidationError, match="heartbeat IDs"):
        PepExtraction(handle_missing_events="ignore").extract(
            heartbeats=h.iloc[:0], q_peak_samples=q, b_point_samples=b, sampling_rate_hz=100
        )


@pytest.mark.parametrize(
    "corrector", [OutlierCorrectionDummy, OutlierCorrectionLinearInterpolation, OutlierCorrectionForouzanfar2018]
)
def test_outlier_correction_accepts_minimal_b_points(corrector, producer_tables):
    """Correctors do not require the optional ``nan_reason`` column and do not add it."""
    heartbeats, _, c, b = producer_tables
    minimal = b[["b_point_sample"]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # force at least one outlier so that the full correction path (not the early return) is used
        shifted = minimal.copy()
        shifted.iloc[len(shifted) // 2, 0] = shifted.iloc[len(shifted) // 2, 0] - 150
        result = corrector().correct_outlier(b_points=shifted, c_points=c, sampling_rate_hz=FS).points_

    assert "b_point_sample" in result.columns
    assert "nan_reason" not in result.columns
    assert result.index.equals(b.index)
    assert is_b_point_dataframe(result)


@pytest.mark.parametrize("corrector", [OutlierCorrectionLinearInterpolation, OutlierCorrectionForouzanfar2018])
def test_outlier_correction_matches_c_points_by_id(corrector, producer_tables):
    """The storage order of the C-points does not matter; IDs must be unique and identical."""
    _, _, c, b = producer_tables
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = corrector().correct_outlier(b_points=b, c_points=c, sampling_rate_hz=FS).points_
        reordered = corrector().correct_outlier(b_points=b, c_points=c.iloc[::-1], sampling_rate_hz=FS).points_
    pd.testing.assert_frame_equal(reordered, expected)

    bad_inputs = {
        "duplicate": c.set_axis(_ids([c.index[0]] * len(c))),
        "missing": c.iloc[:-1],
        "extra": pd.concat([c, c.iloc[[0]].set_axis(_ids([10_000]))]),
    }
    for bad in bad_inputs.values():
        with pytest.raises(ValidationError, match="heartbeat IDs"):
            corrector().correct_outlier(b_points=b, c_points=bad, sampling_rate_hz=FS)


def test_missing_and_dtype_mismatched_ids_have_consistent_messages(enriched_tables):
    """Missing IDs get their own message, and IDs that print alike but differ in dtype say so."""
    h, q, b = enriched_tables
    with pytest.raises(ValidationError, match=r"q_peak_samples must not have missing heartbeat IDs.*1 heartbeat"):
        PepExtraction().extract(
            heartbeats=h,
            q_peak_samples=q.set_axis(pd.Index([10, 20, pd.NA], dtype="Int64", name="heartbeat_id")),
            b_point_samples=b,
            sampling_rate_hz=100,
        )
    with pytest.raises(ValidationError, match=r"b_point_samples must not have missing heartbeat IDs"):
        PepExtraction().extract(
            heartbeats=h,
            q_peak_samples=q,
            b_point_samples=b.set_axis(
                pd.MultiIndex.from_tuples([(1, 10), (1, 20), (1, None)], names=["phase", "heartbeat_id"])
            ),
            sampling_rate_hz=100,
        )
    with pytest.raises(ValidationError, match=r"dtypes differ \(heartbeats: int64, q_peak_samples: (object|str)\)"):
        PepExtraction().extract(
            heartbeats=h,
            q_peak_samples=q.set_axis(_ids(["10", "20", "30"])),
            b_point_samples=b,
            sampling_rate_hz=100,
        )


def test_subset_of_heartbeats_needs_matching_event_tables(enriched_tables):
    """A heartbeat subset (e.g., one phase) raises with the full event tables; subsetting them with ``.loc`` works."""
    h, q, b = enriched_tables
    subset = h.iloc[:2]
    with pytest.raises(ValidationError, match=r"additional in q_peak_samples: \[30\]"):
        PepExtraction().extract(heartbeats=subset, q_peak_samples=q, b_point_samples=b, sampling_rate_hz=100)

    result = (
        PepExtraction()
        .extract(
            heartbeats=subset,
            q_peak_samples=q.loc[subset.index],
            b_point_samples=b.loc[subset.index],
            sampling_rate_hz=100,
        )
        .pep_results_
    )

    assert result["pep_ms"].tolist() == [300.0, 400.0]


class _ZeroModel:
    """Stub regressor with the ``predict`` interface of the pretrained Abel-Stuehler model (no download)."""

    def predict(self, x):
        return np.zeros(len(x))


def _b_point_algorithms():
    return {
        "abelstuehler2026": lambda: BPointExtractionAbelStuehler2026(
            model=_ZeroModel(), handle_missing_events="ignore"
        ),
        "arbol2017_isoelectric": lambda: BPointExtractionArbol2017IsoelectricCrossings(handle_missing_events="ignore"),
        "arbol2017_second": lambda: BPointExtractionArbol2017SecondDerivative(handle_missing_events="ignore"),
        "arbol2017_third": lambda: BPointExtractionArbol2017ThirdDerivative(handle_missing_events="ignore"),
        "debski1993": lambda: BPointExtractionDebski1993SecondDerivative(handle_missing_events="ignore"),
        "drost2022": lambda: BPointExtractionDrost2022(handle_missing_events="ignore"),
        "forouzanfar2018": lambda: BPointExtractionForouzanfar2018(handle_missing_events="ignore"),
        "lozano2007_linear": lambda: BPointExtractionLozano2007LinearRegression(handle_missing_events="ignore"),
        "lozano2007_linear_window": lambda: BPointExtractionLozano2007LinearRegression(
            moving_average_window=3, handle_missing_events="ignore"
        ),
        "lozano2007_quadratic": lambda: BPointExtractionLozano2007QuadraticRegression(handle_missing_events="ignore"),
        "lozano2007_quadratic_window": lambda: BPointExtractionLozano2007QuadraticRegression(
            moving_average_window=3, handle_missing_events="ignore"
        ),
        "miljkovic2022": lambda: BPointExtractionMiljkovic2022(handle_missing_events="ignore"),
        "pale2021": lambda: BPointExtractionPale2021(handle_missing_events="ignore"),
        "sherwood1990": lambda: BPointExtractionSherwood1990(handle_missing_events="ignore"),
        "stern1985": lambda: BPointExtractionStern1985(handle_missing_events="ignore"),
    }


@pytest.fixture(scope="module")
def icg_signal():
    return pd.read_csv(TEST_FILE_PATH / "pep_test_icg.csv", index_col=0)


@pytest.mark.parametrize("name", list(_b_point_algorithms()))
def test_b_point_extractors_match_c_points_by_id(name, producer_tables, icg_signal):
    """All B-point extractors give identical results for reordered C-points and reject mismatching C-point IDs."""
    heartbeats, _, c, _ = producer_tables
    make = _b_point_algorithms()[name]

    def run(c_points):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return make().extract(icg=icg_signal, heartbeats=heartbeats, c_points=c_points, sampling_rate_hz=FS).points_

    expected = run(c)
    pd.testing.assert_frame_equal(run(c.iloc[::-1]), expected)
    bad_inputs = {
        "duplicate": c.set_axis(_ids([c.index[0]] * len(c))),
        "missing": c.iloc[:-1],
        "extra": pd.concat([c, c.iloc[[0]].set_axis(_ids([10_000]))]),
    }
    for bad in bad_inputs.values():
        with pytest.raises(ValidationError, match="heartbeat IDs"):
            run(bad)


def test_abelstuehler_training_features_match_c_points_by_id(producer_tables, icg_signal):
    """The training feature extraction of the Abel-Stuehler B-point algorithm validates C-point IDs as well."""
    heartbeats, _, c, b = producer_tables

    with pytest.raises(ValidationError, match="heartbeat IDs"):
        BPointExtractionAbelStuehler2026.extract_training_features(
            icg=icg_signal, heartbeats=heartbeats, c_points=c.iloc[:-1], b_points=b, sampling_rate_hz=FS
        )


@pytest.mark.parametrize(
    ("algorithm", "expected"),
    [
        (
            BPointExtractionLozano2007LinearRegression,
            [550, 1131, 1751, 2423, 3121, 3815, 4475, 5142, 5829, 6543, 7257, 7945, 8553, 9133, 9682],
        ),
        (
            BPointExtractionLozano2007QuadraticRegression,
            [549, 1131, 1750, 2422, 3121, 3814, 4475, 5143, 5829, 6543, 7258, 7946, 8554, 9133, 9682],
        ),
    ],
)
def test_lozano_window_b_points_are_pinned_for_reversed_c_points(algorithm, expected, producer_tables, icg_signal):
    """With ``moving_average_window=3`` reversed C-points give the reference B-points (samples, 1000 Hz), not NaN."""
    heartbeats, _, c, _ = producer_tables

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = (
            algorithm(moving_average_window=3)
            .extract(icg=icg_signal, heartbeats=heartbeats, c_points=c.iloc[::-1], sampling_rate_hz=FS)
            .points_
        )

    assert result["b_point_sample"].tolist() == expected
