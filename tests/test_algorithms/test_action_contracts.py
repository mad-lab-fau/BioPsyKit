"""Shared action contract for tpcp algorithms of the ECG, ICG, PEP and EEG modules.

Every case describes one real algorithm with two different synthetic inputs ``a`` and ``b``. The same checks run for
all cases:

* the action returns the instance itself and changes neither the configuration (including nested algorithms and
  containers) nor its inputs,
* a clone shares no mutable configuration with the original and executing it leaves the original without results,
* reusing an instance gives the same results as independent instances, every result is a new object, and earlier
  results are not modified,
* the results for ``a`` and ``b`` match values that follow from the construction of the signals.

To cover another algorithm, add a ``_Case`` to ``CASES``.
"""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from tpcp import BaseTpcpObject

from biopsykit.signals.ecg import EcgProcessingPipeline
from biopsykit.signals.ecg.event_extraction import RPeakExtractionNeurokit
from biopsykit.signals.ecg.hrv_extraction import HrvExtraction
from biopsykit.signals.ecg.outlier_correction import (
    RPeakOutlierCorrection,
    RPeakOutlierDetectionChain,
    RPeakOutlierDetectionPhysiological,
)
from biopsykit.signals.ecg.preprocessing import EcgPreprocessingNeurokit
from biopsykit.signals.eeg import EegBandPower
from biopsykit.signals.icg.event_extraction import BPointExtractionDrost2022, CPointExtractionScipyFindPeaks
from biopsykit.signals.icg.preprocessing import IcgPreprocessingBandpass
from biopsykit.signals.pep import PepExtraction

FS = 250


@dataclass
class _Case:
    """One algorithm, two inputs and the expectations for their results."""

    factory: Callable[[], BaseTpcpObject]
    action: str
    inputs: Callable[[str], dict]
    results: tuple[str, ...]
    check: Callable[[BaseTpcpObject, str], None]
    # a parameter (nested path) and a new value, used to show that a clone is independent
    reconfigure: tuple[str, object] | None = None


def _time_index(n_samples):
    return pd.date_range("2024-01-01 12:00:00", periods=n_samples, freq=pd.Timedelta(seconds=1 / FS), tz="UTC")


def _bumps(centers, n_samples, width, height=1.0):
    samples = np.arange(n_samples)
    return height * sum(np.exp(-0.5 * ((samples - center) / width) ** 2) for center in centers)


# R-peaks of the synthetic ECG: one every 0.8 s ("a", 75 bpm) or every 1.2 s ("b", 50 bpm)
ECG_PEAKS = {"a": np.arange(100, 3000, 200), "b": np.arange(100, 3000, 300)}


def _ecg(key):
    return pd.DataFrame({"ecg": _bumps(ECG_PEAKS[key], 3000, width=3)}, index=_time_index(3000))


def _rpeaks(rr_ms):
    """R-peak table with the given RR intervals."""
    samples = np.concatenate([[0], np.cumsum(np.asarray(rr_ms) / 1000 * FS)])[:-1].astype(int) + 100
    return pd.DataFrame(
        {
            "r_peak_time": _time_index(int(samples[-1]) + 1)[samples],
            "r_peak_sample": pd.array(samples, dtype="Int64"),
            "rr_interval_ms": pd.array(rr_ms, dtype="Float64"),
            "heart_rate_bpm": pd.array(60000 / np.asarray(rr_ms), dtype="Float64"),
            "r_peak_quality": pd.array([1.0] * len(rr_ms), dtype="Float64"),
        },
        index=pd.RangeIndex(len(rr_ms), name="heartbeat_id"),
    )


# one RR interval outside of the physiological range (45-200 bpm), at different positions
RR_WITH_OUTLIER = {
    "a": [800.0, 800.0, 2000.0, 800.0, 800.0, 800.0],
    "b": [1000.0, 1000.0, 1000.0, 1000.0, 200.0, 1000.0],
}
OUTLIER_POSITION = {"a": 2, "b": 4}


def _outlier_inputs(key):
    ecg = pd.DataFrame({"ecg": np.zeros(2000)}, index=_time_index(2000))
    return {"ecg": ecg, "rpeaks": _rpeaks(RR_WITH_OUTLIER[key]), "sampling_rate_hz": FS}


def _check_outliers(algorithm, key):
    expected = [position == OUTLIER_POSITION[key] for position in range(6)]
    assert algorithm.points_["is_outlier"].tolist() == expected


def _correction_inputs(key):
    inputs = _outlier_inputs(key)
    mask = pd.DataFrame({"is_outlier": False}, index=inputs["rpeaks"].index)
    mask.iloc[OUTLIER_POSITION[key], 0] = True
    return {"ecg": inputs["ecg"], "rpeaks": inputs["rpeaks"], "outlier_detection_results": mask}


def _check_correction(algorithm, key):
    # linear interpolation between two identical neighbours restores the regular RR interval
    regular = 800 if key == "a" else 1000
    np.testing.assert_allclose(algorithm.points_["rr_interval_ms"].astype(float), regular)
    assert algorithm.points_["r_peak_outlier"].sum() == 1


# the RR interval of the last R-peak is not used: five times the first and four times the second value remain
HRV_RR = {"a": [800.0, 900.0] * 5, "b": [600.0, 640.0] * 5}


def _check_hrv(algorithm, key):
    assert algorithm.hrv_extracted_["HRV_MeanNN"].iloc[0] == pytest.approx(
        (5 * 800 + 4 * 900) / 9 if key == "a" else (5 * 600 + 4 * 640) / 9
    )
    # all successive differences have the same magnitude
    assert algorithm.hrv_extracted_["HRV_RMSSD"].iloc[0] == pytest.approx(100 if key == "a" else 40)


def _check_preprocessing(algorithm, key):
    clean = algorithm.ecg_clean_["ecg"].to_numpy()
    # the high-pass filter removes the offset of the input and keeps the R-peak positions
    assert np.mean(clean) == pytest.approx(0, abs=0.01)
    for peak in ECG_PEAKS[key][1:-1]:
        assert peak - 10 + np.argmax(clean[peak - 10 : peak + 11]) == peak


def _check_rpeaks(algorithm, key):
    detected = algorithm.points_["r_peak_sample"].to_numpy(dtype=int)
    np.testing.assert_allclose(detected, ECG_PEAKS[key], atol=1)
    rr_ms = algorithm.points_["rr_interval_ms"].iloc[:-1].to_numpy(dtype=float)
    np.testing.assert_allclose(rr_ms, 800 if key == "a" else 1200, atol=8)


def _check_pipeline(pipeline, key):
    _check_rpeaks(SimpleNamespace(points_=pipeline.rpeaks_), key)
    assert pipeline.hrv_extracted_["HRV_MeanNN"].iloc[0] == pytest.approx(800 if key == "a" else 1200, abs=4)


def _pipeline():
    return EcgProcessingPipeline(
        preprocessing_algo=EcgPreprocessingNeurokit(method="neurokit"),
        r_peak_algo=RPeakExtractionNeurokit(),
        outlier_detection_algo=RPeakOutlierDetectionChain([("physiological", RPeakOutlierDetectionPhysiological())]),
        outlier_correction_algo=RPeakOutlierCorrection(imputation_type="moving_average", imputation_params=None),
        hrv_extraction_algo=HrvExtraction(["time"]),
    )


ICG_FREQUENCY = {"a": 5.0, "b": 10.0}


def _icg_sine(key):
    time = np.arange(2000) / FS
    signal = 3.0 + np.sin(2 * np.pi * ICG_FREQUENCY[key] * time)
    return pd.DataFrame({"icg_der": signal}, index=_time_index(2000))


def _check_icg_preprocessing(algorithm, key):
    time = np.arange(2000) / FS
    # pass band of the 0.5-25 Hz filter: the offset is removed, the oscillation is kept
    np.testing.assert_allclose(
        algorithm.icg_clean_["icg_der"].to_numpy()[500:1500],
        np.sin(2 * np.pi * ICG_FREQUENCY[key] * time)[500:1500],
        atol=0.03,
    )


HEARTBEATS = pd.DataFrame(
    {
        "start_sample": [0, 250, 500],
        "end_sample": [250, 500, 750],
        "r_peak_sample": [50, 300, 550],
    },
    index=pd.RangeIndex(3, name="heartbeat_id"),
)
C_POINTS = {"a": [100, 352, 604], "b": [110, 360, 610]}
# distance between the B-point (onset of the linear rise) and the C-point in samples
B_TO_C = {"a": 20, "b": 30}


def _icg_beats(key):
    """ICG derivative that rises linearly from zero at the B-point to its maximum at the C-point."""
    signal = np.zeros(750)
    for c_point in C_POINTS[key]:
        onset = c_point - B_TO_C[key]
        signal[onset : c_point + 1] = np.linspace(0, 5, B_TO_C[key] + 1)
        signal[c_point : c_point + 11] = np.linspace(5, 0, 11)
    return pd.DataFrame({"icg_der": signal}, index=_time_index(750))


def _check_c_points(algorithm, key):
    assert algorithm.points_["c_point_sample"].tolist() == C_POINTS[key]


def _b_point_inputs(key):
    c_points = pd.DataFrame({"c_point_sample": C_POINTS[key]}, index=HEARTBEATS.index)
    return {"icg": _icg_beats(key), "heartbeats": HEARTBEATS.copy(), "c_points": c_points, "sampling_rate_hz": FS}


def _check_b_points(algorithm, key):
    expected = [c_point - B_TO_C[key] for c_point in C_POINTS[key]]
    assert algorithm.points_["b_point_sample"].tolist() == expected


def _pep_inputs(key):
    r_peaks = HEARTBEATS["r_peak_sample"]
    q_peaks = pd.DataFrame({"q_peak_sample": r_peaks - 10}, index=HEARTBEATS.index)
    b_points = pd.DataFrame({"b_point_sample": [c - B_TO_C[key] for c in C_POINTS[key]]}, index=HEARTBEATS.index)
    return {
        "heartbeats": HEARTBEATS.copy(),
        "q_peak_samples": q_peaks,
        "b_point_samples": b_points,
        "sampling_rate_hz": FS,
    }


def _check_pep(algorithm, key):
    # B-point minus Q-peak in samples, 4 ms per sample
    expected = {"a": [160.0, 168.0, 176.0], "b": [160.0, 160.0, 160.0]}[key]
    assert algorithm.pep_results_["pep_ms"].tolist() == expected


# the two recordings differ in the dominant frequency, the sampling rate and the time of the first sample
EEG_FREQUENCY = {"a": 10.0, "b": 20.0}
EEG_SAMPLING_RATE = {"a": 250, "b": 200}
EEG_START = {"a": "2024-01-01 12:00:00", "b": "2024-03-15 08:30:00"}


def _eeg_index(key):
    period = pd.Timedelta(seconds=1 / EEG_SAMPLING_RATE[key])
    return pd.date_range(EEG_START[key], periods=2000, freq=period, tz="UTC")


def _eeg_inputs(key):
    time = np.arange(2000) / EEG_SAMPLING_RATE[key]
    signal = np.sin(2 * np.pi * EEG_FREQUENCY[key] * time)
    data = pd.DataFrame({"ch0": signal, "ch1": 2 * signal}, index=_eeg_index(key))
    return {"data": data, "sampling_rate_hz": EEG_SAMPLING_RATE[key]}


def _check_band_power(algorithm, key):
    dominant = "alpha" if key == "a" else "beta"
    assert list(algorithm.band_power_.columns) == ["alpha", "beta"]
    np.testing.assert_allclose(algorithm.band_power_.sum(axis=1), 1)
    assert (algorithm.band_power_[dominant] > 0.99).all()

    # Welch windows of 256 samples with an overlap of 0.9 s: they start every 31 (250 Hz) or 76 (200 Hz) samples
    step = {"a": 31, "b": 76}[key]
    start_sample = np.arange(0, 2000 - 256 + 1, step)
    index = _eeg_index(key)
    start = index[start_sample]
    end = index[start_sample + 255]
    center = start + (end - start) / 2
    windows = algorithm.windows_
    assert windows["start_sample"].tolist() == start_sample.tolist()
    assert windows["end_sample"].tolist() == (start_sample + 256).tolist()
    for column, expected in (("start", start), ("center", center), ("end", end)):
        assert windows[column].tolist() == expected.tolist()
    assert algorithm.band_power_.index.tolist() == center.tolist()
    # FFT bins of 256 points between 0.5 Hz and the Nyquist frequency
    frequencies = np.arange(129) * EEG_SAMPLING_RATE[key] / 256
    np.testing.assert_allclose(algorithm.freqs_, frequencies[frequencies >= 0.5])


CASES = {
    "ecg_preprocessing": _Case(
        factory=lambda: EcgPreprocessingNeurokit(method="neurokit"),
        action="clean",
        inputs=lambda key: {"ecg": _ecg(key) + 2.0, "sampling_rate_hz": FS},
        results=("ecg_clean_",),
        check=_check_preprocessing,
        reconfigure=("method", "biosppy"),
    ),
    "ecg_rpeak_extraction": _Case(
        factory=RPeakExtractionNeurokit,
        action="extract",
        inputs=lambda key: {"ecg": _ecg(key), "sampling_rate_hz": FS},
        results=("points_", "ecg_processed_"),
        check=_check_rpeaks,
        reconfigure=("method", "pantompkins1985"),
    ),
    "ecg_outlier_detection_chain": _Case(
        factory=lambda: RPeakOutlierDetectionChain([("physiological", RPeakOutlierDetectionPhysiological())]),
        action="detect_outlier",
        inputs=_outlier_inputs,
        results=("points_", "outlier_masks_"),
        check=_check_outliers,
        reconfigure=("detectors__physiological__hr_thresholds", (40, 180)),
    ),
    "ecg_outlier_correction": _Case(
        factory=lambda: RPeakOutlierCorrection(imputation_type="linear_interpolation"),
        action="correct_outlier",
        inputs=_correction_inputs,
        results=("points_", "ecg_processed_"),
        check=_check_correction,
        reconfigure=("imputation_type", "moving_average"),
    ),
    "ecg_hrv": _Case(
        factory=lambda: HrvExtraction(["time"]),
        action="extract",
        inputs=lambda key: {"rpeaks": _rpeaks(HRV_RR[key]), "sampling_rate_hz": FS},
        results=("hrv_extracted_",),
        check=_check_hrv,
        reconfigure=("hrv_types", ["frequency"]),
    ),
    "ecg_pipeline": _Case(
        factory=_pipeline,
        action="run",
        inputs=lambda key: {"datapoint": SimpleNamespace(ecg=_ecg(key), sampling_rate_hz=FS)},
        results=("rpeaks_", "ecg_processed_", "hrv_extracted_"),
        check=_check_pipeline,
        reconfigure=("outlier_detection_algo__detectors__physiological__hr_thresholds", (40, 180)),
    ),
    "icg_preprocessing": _Case(
        factory=IcgPreprocessingBandpass,
        action="clean",
        inputs=lambda key: {"icg": _icg_sine(key), "sampling_rate_hz": FS},
        results=("icg_clean_",),
        check=_check_icg_preprocessing,
        reconfigure=("method", "elliptic"),
    ),
    "icg_c_points": _Case(
        factory=CPointExtractionScipyFindPeaks,
        action="extract",
        inputs=lambda key: {"icg": _icg_beats(key), "heartbeats": HEARTBEATS.copy(), "sampling_rate_hz": FS},
        results=("points_",),
        check=_check_c_points,
        reconfigure=("window_c_correction", 5),
    ),
    "icg_b_points": _Case(
        factory=BPointExtractionDrost2022,
        action="extract",
        inputs=_b_point_inputs,
        results=("points_",),
        check=_check_b_points,
        reconfigure=("handle_missing_events", "ignore"),
    ),
    "pep": _Case(
        factory=PepExtraction,
        action="extract",
        inputs=_pep_inputs,
        results=("pep_results_",),
        check=_check_pep,
        reconfigure=("handle_negative_pep", "keep"),
    ),
    "eeg_band_power": _Case(
        factory=lambda: EegBandPower({"alpha": [8, 13], "beta": [13, 30]}),
        action="extract",
        inputs=_eeg_inputs,
        results=("band_power_", "windows_", "freqs_"),
        check=_check_band_power,
        reconfigure=("freq_bands", {"theta": [4, 8]}),
    ),
}

_REQUIRES_MNE = pytest.mark.skipif(find_spec("mne") is None, reason="EEG band power needs the 'mne' extra")


@pytest.fixture(params=[pytest.param(name, marks=[_REQUIRES_MNE] if name.startswith("eeg_") else []) for name in CASES])
def case(request):
    return CASES[request.param]


def _snapshot(value):
    """Comparable copy of a configuration value; nested algorithms are replaced by their type and parameters."""
    if isinstance(value, BaseTpcpObject):
        return type(value), {name: _snapshot(v) for name, v in value.get_params(deep=False).items()}
    if isinstance(value, list | tuple):
        return type(value), [_snapshot(v) for v in value]
    if isinstance(value, dict):
        return {name: _snapshot(v) for name, v in value.items()}
    return deepcopy(value)


def _mutable_objects(value):
    """All algorithms, lists and dicts of a configuration."""
    if isinstance(value, BaseTpcpObject):
        yield value
        children = value.get_params(deep=False).values()
    elif isinstance(value, dict):
        yield value
        children = value.values()
    elif isinstance(value, list | tuple):
        if isinstance(value, list):
            yield value
        children = value
    else:
        return
    for child in children:
        yield from _mutable_objects(child)


def _inputs(case, key):
    """Inputs of a case, with metadata in the ``attrs`` of every dataframe."""
    inputs = case.inputs(key)
    for value in inputs.values():
        for item in vars(value).values() if isinstance(value, SimpleNamespace) else [value]:
            if isinstance(item, pd.DataFrame):
                item.attrs = {"recording": key, "units": {"time": "s"}}
    return inputs


def _assert_equal(actual, expected):
    """Compare inputs or results including dataframe ``attrs``, which pandas assertions ignore."""
    if isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(actual, expected)
        assert actual.attrs == expected.attrs
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected, strict=True)
    elif isinstance(expected, SimpleNamespace):
        _assert_equal(vars(actual), vars(expected))
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for name, value in expected.items():
            _assert_equal(actual[name], value)
    else:
        assert actual == expected


def _run(algorithm, case, inputs):
    return getattr(algorithm, case.action)(**inputs)


def _results(algorithm, case):
    return {name: getattr(algorithm, name) for name in case.results}


@pytest.mark.parametrize("key", ["a", "b"])
def test_action_returns_self_and_keeps_configuration_and_inputs(case, key):
    algorithm = case.factory()
    configuration = _snapshot(algorithm)
    objects = list(_mutable_objects(algorithm))
    inputs = _inputs(case, key)
    inputs_before = deepcopy(inputs)

    assert _run(algorithm, case, inputs) is algorithm

    assert _snapshot(algorithm) == configuration
    assert [id(obj) for obj in _mutable_objects(algorithm)] == [id(obj) for obj in objects]
    _assert_equal(inputs, inputs_before)
    case.check(algorithm, key)


def test_clone_is_isolated(case):
    original = case.factory()
    configuration = _snapshot(original)
    clone = original.clone()

    assert _snapshot(clone) == configuration
    assert not {id(obj) for obj in _mutable_objects(original)} & {id(obj) for obj in _mutable_objects(clone)}

    _run(clone, case, _inputs(case, "a"))
    for name in case.results:
        assert not hasattr(original, name)

    clone.set_params(**dict([case.reconfigure]))
    assert _snapshot(clone) != configuration
    assert _snapshot(original) == configuration


def test_reuse_matches_independent_executions(case):
    independent = {key: _results(_run(case.factory(), case, _inputs(case, key)), case) for key in ("a", "b")}
    # the two inputs must give different results, otherwise stale results could not be detected
    with pytest.raises(AssertionError):
        _assert_equal(independent["a"], independent["b"])

    reused = case.factory()
    first = _results(_run(reused, case, _inputs(case, "a")), case)
    first_copy = deepcopy(first)

    second = _results(_run(reused, case, _inputs(case, "b")), case)

    _assert_equal(second, independent["b"])
    _assert_equal(first, first_copy)
    _assert_equal(first, independent["a"])
    for name in case.results:
        assert second[name] is not first[name]
