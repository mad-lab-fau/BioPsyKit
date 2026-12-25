import warnings
from typing import ClassVar, Protocol

import numpy as np
import pandas as pd
from tpcp import Parameter, Pipeline
from typing_extensions import Self

from biopsykit.signals._base_extraction import HANDLE_MISSING_EVENTS, _check_handle_missing_events
from biopsykit.signals.ecg._rpeak_validation import (
    _assert_min_rpeaks,
    _validate_ecg_input,
    _validate_sampling_rate_hz,
    _validate_step,
)
from biopsykit.signals.ecg.event_extraction import BaseEcgExtraction, RPeakExtractionNeurokit
from biopsykit.signals.ecg.hrv_extraction import HrvExtraction
from biopsykit.signals.ecg.outlier_correction import (
    BaseRPeakOutlierDetection,
    RPeakOutlierCorrection,
    RPeakOutlierCorrectionHrvLipponen2019,
    RPeakOutlierDetectionBerntson1990,
    RPeakOutlierDetectionChain,
    RPeakOutlierDetectionCorrelation,
    RPeakOutlierDetectionPhysiological,
    RPeakOutlierDetectionQuality,
    RPeakOutlierDetectionRRDiffIntervalStatistics,
    RPeakOutlierDetectionRRIntervalStatistics,
)
from biopsykit.signals.ecg.outlier_correction._outlier_detection_chain import _validate_outlier_mask
from biopsykit.signals.ecg.preprocessing import BaseEcgPreprocessing, EcgPreprocessingNeurokit
from biopsykit.utils.dtypes import EcgRawDataFrame
from biopsykit.utils.exceptions import (
    EcgProcessingError,
    InsufficientRPeaksError,
    InsufficientSignalDurationError,
    ValidationError,
)

__all__ = ["EcgDatapoint", "EcgProcessingPipeline"]


class EcgDatapoint(Protocol):
    """One ECG recording with its sampling rate in Hz.

    A single-recording tpcp Dataset or a lightweight recording object can expose these attributes.

    Attributes
    ----------
    ecg : pandas.DataFrame
        ECG recording to process.
    sampling_rate_hz : float
        Finite positive sampling rate of the ECG stream in Hz.
    """

    @property
    def ecg(self) -> pd.DataFrame:
        """ECG recording to process."""
        ...

    @property
    def sampling_rate_hz(self) -> float:
        """Finite positive sampling rate of the ECG stream in Hz."""
        ...


class EcgProcessingPipeline(Pipeline):
    """Process ECG using one outlier detector or an explicit named detector chain.

    ``outlier_detection_algo`` accepts a BaseRPeakOutlierDetection, including RPeakOutlierDetectionChain,
    or None to flag no outliers. Lists must be wrapped explicitly in a chain. Detector parameters remain
    recursively configurable through native tpcp ``get_params``/``set_params``. Correction is applied once
    after detection. The executed detector is retained in ``outlier_detection_algo_`` and its combined
    boolean mask in ``outlier_mask_``.

    ``ecg_clean_`` contains only preprocessing output; ``ecg_processed_`` contains the final ECG with
    extractor annotations and correction results. ``rpeaks_hrv_`` records the peaks supplied to HRV
    extraction, or the HRV correction output when only that step is enabled. Disabled HRV outputs are None.
    Configured algorithms remain unexecuted; corresponding attributes ending in ``_`` expose executed clones.
    The pipeline's ``handle_missing_events`` policy is forwarded to all supporting cloned steps.
    Results are replaced together on success and cleared before each run, including failed reruns.

    The configuration and the ECG are validated before any processing (also before the preprocessing), in every
    ``handle_missing_events`` mode: a missing, wrongly typed or incompatible step (e.g., ``r_peak_algo=None``, a
    ``HrvExtraction`` as ``outlier_correction_algo``, or a custom algorithm whose action method cannot be called
    with the keyword arguments the pipeline passes, such as ``extract(ecg, sampling_rate_hz)``), an invalid
    parameter value or type of any step (including nested detectors), and an invalid ``handle_missing_events`` raise
    :class:`ValueError`. An ECG that is not a dataframe with exactly one real-valued numeric column ``ecg``
    (strings, booleans, MultiIndex columns, ...) raises :class:`~biopsykit.utils.exceptions.ValidationError`,
    infinite ECG values raise :class:`ValueError`; NaN is allowed.

    Too few R-peaks follow ``handle_missing_events``. The minimum depends on the configured steps: the outlier
    correction needs 3 R-peaks, the Lipponen HRV correction, time-domain HRV and most outlier detectors need 2, and
    the correlation detector and frequency-domain or nonlinear HRV need 4. The largest minimum of all configured
    steps applies (with ``"raise"``, all steps; otherwise the detection and correction steps, see below).

    * ``"raise"``: right after the extraction, the extracted R-peaks are checked against the largest minimum of all
      configured steps; :class:`~biopsykit.utils.exceptions.InsufficientRPeaksError` is raised (no partial results are
      published). The same error is raised if the outlier correction leaves too few R-peaks for the HRV steps.
    * ``"warn"`` and ``"ignore"``: if the detection itself yields too few R-peaks (or the outlier detection or
      correction cannot run), ``rpeaks_`` and ``rpeaks_hrv_`` are empty typed frames, ``ecg_processed_`` has no
      R-peak indicators, ``outlier_mask_`` is returned without outliers (or as computed if only the correction
      failed), ``rpeaks_raw_`` keeps the detected R-peaks, and ``hrv_extracted_`` is one row of NaN (``None`` if HRV
      extraction is disabled). If the detection and correction succeed but too few R-peaks remain for the HRV
      steps, the detected R-peaks, outlier mask and corrected R-peaks are kept and only ``hrv_extracted_`` is NaN
      (e.g. the first 1024 samples of ``get_ecg_example()`` at 256 Hz: 5 detected, 3 corrected R-peaks, NaN HRV).
      ``"warn"`` additionally emits a warning that states which of these results were kept; ``"ignore"`` is silent.
      The same holds for the warnings of the extractor on partly missing samples or a failed quality estimation:
      they are emitted with ``"warn"`` and ``"raise"`` and suppressed with ``"ignore"``.

    The preprocessing (:class:`~biopsykit.signals.ecg.preprocessing.EcgPreprocessingNeurokit`) has its own minimum
    duration and sampling rate per method (``"neurokit"``: 0.5 s and 50 Hz); it raises
    :class:`~biopsykit.utils.exceptions.InsufficientSignalDurationError` or
    :class:`~biopsykit.utils.exceptions.EcgProcessingError` in every mode, because nothing can be processed without a
    cleaned signal. An all-NaN ECG gives an all-NaN cleaned signal, so the extractor decides.

    An ECG shorter than the minimum duration of a step raises
    :class:`~biopsykit.utils.exceptions.InsufficientSignalDurationError`, except for the R-peak extraction, where the
    policy applies (an error with ``"raise"``, empty results with ``"warn"``/``"ignore"``; see
    :class:`~biopsykit.signals.ecg.event_extraction.RPeakExtractionNeurokit`). The correlation outlier detector
    (4 s) raises in every mode, because the pipeline cannot continue without its outlier mask. An empty ECG raises
    with ``"raise"``; otherwise the extractor decides.

    See :doc:`/guides/outlier_detection_chain` for detector configuration and
    :doc:`/guides/ecg_pipeline_results` for stage outputs and result lifecycle.
    """

    preprocessing_algo: Parameter[BaseEcgPreprocessing]
    r_peak_algo: Parameter[BaseEcgExtraction]
    outlier_detection_algo: Parameter[BaseRPeakOutlierDetection | None]
    outlier_correction_algo: Parameter[RPeakOutlierCorrection]
    hrv_r_peak_correction_algo: Parameter[RPeakOutlierCorrectionHrvLipponen2019 | None]
    hrv_extraction_algo: Parameter[HrvExtraction | None]

    handle_missing_events: Parameter[HANDLE_MISSING_EVENTS]

    _RESULT_ATTRS: ClassVar[tuple[str, ...]] = (
        "ecg_raw_",
        "ecg_clean_",
        "ecg_processed_",
        "rpeaks_raw_",
        "rpeaks_",
        "rpeaks_hrv_",
        "hrv_extracted_",
        "preprocessing_algo_",
        "r_peak_algo_",
        "outlier_detection_algo_",
        "outlier_mask_",
        "outlier_correction_algo_",
        "hrv_r_peak_correction_algo_",
        "hrv_extraction_algo_",
    )

    ecg_raw_: EcgRawDataFrame
    ecg_clean_: EcgRawDataFrame
    ecg_processed_: pd.DataFrame

    rpeaks_raw_: pd.DataFrame
    rpeaks_: pd.DataFrame
    rpeaks_hrv_: pd.DataFrame | None
    hrv_extracted_: pd.DataFrame | None
    outlier_detection_algo_: BaseRPeakOutlierDetection | None
    outlier_mask_: pd.DataFrame
    preprocessing_algo_: BaseEcgPreprocessing
    r_peak_algo_: BaseEcgExtraction
    outlier_correction_algo_: RPeakOutlierCorrection
    hrv_r_peak_correction_algo_: RPeakOutlierCorrectionHrvLipponen2019 | None
    hrv_extraction_algo_: HrvExtraction | None

    def __init__(
        self,
        *,
        preprocessing_algo: BaseEcgPreprocessing,
        r_peak_algo: BaseEcgExtraction,
        outlier_detection_algo: BaseRPeakOutlierDetection | None,
        outlier_correction_algo: RPeakOutlierCorrection,
        hrv_r_peak_correction_algo: RPeakOutlierCorrectionHrvLipponen2019 | None = None,
        hrv_extraction_algo: HrvExtraction | None = None,
        handle_missing_events: HANDLE_MISSING_EVENTS = "raise",
    ):
        self.preprocessing_algo = preprocessing_algo
        self.r_peak_algo = r_peak_algo
        self.outlier_detection_algo = outlier_detection_algo
        self.outlier_correction_algo = outlier_correction_algo
        self.hrv_r_peak_correction_algo = hrv_r_peak_correction_algo
        self.hrv_extraction_algo = hrv_extraction_algo

        self.handle_missing_events = handle_missing_events

    @classmethod
    def get_default_biopsykit_pipeline(
        cls,
        compute_hrv: bool = True,
        r_peak_imputation_type: str = "linear_interpolation",
        handle_missing_events: HANDLE_MISSING_EVENTS = "raise",
    ) -> Self:
        preprocessing_algo = EcgPreprocessingNeurokit(method="neurokit")
        r_peak_algo = RPeakExtractionNeurokit(handle_missing_events)
        outlier_detection_algo = RPeakOutlierDetectionChain(
            detectors=[
                ("berntson", RPeakOutlierDetectionBerntson1990()),
                ("physiological", RPeakOutlierDetectionPhysiological()),
                ("correlation", RPeakOutlierDetectionCorrelation()),
                ("quality", RPeakOutlierDetectionQuality()),
                ("rr_statistics", RPeakOutlierDetectionRRIntervalStatistics()),
                ("rr_diff_statistics", RPeakOutlierDetectionRRDiffIntervalStatistics()),
            ]
        )
        outlier_correction_algo = RPeakOutlierCorrection(imputation_type=r_peak_imputation_type)
        hrv_r_peak_correction_algo = None
        hrv_extraction_algo = None
        if compute_hrv:
            hrv_r_peak_correction_algo = RPeakOutlierCorrectionHrvLipponen2019()
            hrv_extraction_algo = HrvExtraction()

        return cls(
            preprocessing_algo=preprocessing_algo,
            r_peak_algo=r_peak_algo,
            outlier_detection_algo=outlier_detection_algo,
            outlier_correction_algo=outlier_correction_algo,
            hrv_r_peak_correction_algo=hrv_r_peak_correction_algo,
            hrv_extraction_algo=hrv_extraction_algo,
            handle_missing_events=handle_missing_events,
        )

    def run(self, datapoint: EcgDatapoint) -> Self:
        """Run the pipeline on the given datapoint.

        The pipeline will first preprocess the ECG data, then extract the R-peaks, and finally apply outlier correction
        to the R-peaks. The results will be stored in the attributes of the class.

        Parameters
        ----------
        datapoint : EcgDatapoint
            One ECG recording with ``ecg`` and ``sampling_rate_hz`` attributes. Sampling-rate attributes
            are checked in order: ``sampling_rate_hz``, ``sampling_rate_hz_ecg`` (BIOPAC/Fibion),
            ``sampling_rate_ecg``, ``fs``, and ``sampling_rate``. Missing attributes and ``None`` values
            are skipped. All supplied aliases must be real numbers representable as finite positive floats
            and agree with each other. Booleans, dates and durations are invalid rates. Rates of other streams
            such as ``sampling_rate_hz_acc`` are ignored.

        Returns
        -------
        Self
            The instance of the class with the results set.

        Raises
        ------
        ValueError
            If a step is missing or has the wrong type (e.g., ``r_peak_algo=None``), a parameter of any step is invalid
            (all steps are validated before any processing, in every mode), ``handle_missing_events`` is invalid, or
            the ECG contains infinite values.
        EcgProcessingError
            If no ECG sampling rate is supplied, any supplied rate is invalid (including booleans),
            aliases disagree, the ECG attribute is missing, the rate is below the minimum of the preprocessing method,
            or a backend (e.g., NeuroKit) fails on valid input.
        ValidationError
            If the ECG is not a dataframe with exactly one real-valued numeric column ``ecg`` (e.g., a NumPy array,
            strings, booleans, MultiIndex columns).
        InsufficientSignalDurationError
            If the ECG is empty and ``handle_missing_events="raise"``, or too short for the preprocessing or the
            correlation detector (every mode) or for the R-peak extraction (``"raise"``).
        InsufficientRPeaksError
            If too few R-peaks are available for a configured step and ``handle_missing_events="raise"``.
        """
        # A failed rerun must not expose outputs from the previous recording.
        for name in self._RESULT_ATTRS:
            self.__dict__.pop(name, None)
        _check_handle_missing_events(self.handle_missing_events)
        self._validate_steps()
        sampling_rate = self._get_sampling_rate(datapoint)

        # Preprocess the ECG data
        if not hasattr(datapoint, "ecg"):
            raise EcgProcessingError("The given datapoint does not have an 'ecg' attribute.")

        ecg = datapoint.ecg

        if not isinstance(ecg, pd.DataFrame):
            raise ValidationError(f"The ECG of the datapoint must be a dataframe, got {type(ecg).__name__}.")
        _validate_ecg_input(ecg, single_column=True)
        if len(ecg) == 0 and self.handle_missing_events == "raise":
            raise InsufficientSignalDurationError("The given ECG data is empty.")

        ecg_raw = ecg.copy(deep=True)
        (
            preprocessing_algo,
            r_peak_algo,
            outlier_detection_algo,
            outlier_correction_algo,
            hrv_r_peak_correction_algo,
            hrv_extraction_algo,
        ) = self._clone_and_validate_steps()

        preprocessing_algo.clean(ecg=ecg_raw.copy(deep=True), sampling_rate_hz=sampling_rate)
        ecg_clean = preprocessing_algo.ecg_clean_.copy(deep=True)
        r_peak_algo.extract(ecg=ecg_clean.copy(deep=True), sampling_rate_hz=sampling_rate)
        rpeaks_raw = r_peak_algo.points_.copy(deep=True)
        # Some custom extractors only return points; NeuroKit also provides useful ECG annotations.
        ecg_with_events = getattr(r_peak_algo, "ecg_processed_", ecg_clean).copy(deep=True)

        outlier_mask, rpeaks, ecg_processed, rpeaks_hrv, hrv_extracted = self._process_rpeaks(
            rpeaks_raw,
            ecg_clean.index,
            ecg_with_events,
            sampling_rate,
            (
                outlier_detection_algo,
                outlier_correction_algo,
                hrv_r_peak_correction_algo,
                hrv_extraction_algo,
            ),
        )

        # Publish one complete result set only after all enabled steps have succeeded.
        self.__dict__.update(
            ecg_raw_=ecg_raw,
            ecg_clean_=ecg_clean,
            ecg_processed_=ecg_processed,
            rpeaks_raw_=rpeaks_raw,
            rpeaks_=rpeaks,
            rpeaks_hrv_=rpeaks_hrv,
            hrv_extracted_=hrv_extracted,
            preprocessing_algo_=preprocessing_algo,
            r_peak_algo_=r_peak_algo,
            outlier_detection_algo_=outlier_detection_algo,
            outlier_mask_=outlier_mask,
            outlier_correction_algo_=outlier_correction_algo,
            hrv_r_peak_correction_algo_=hrv_r_peak_correction_algo,
            hrv_extraction_algo_=hrv_extraction_algo,
        )
        return self

    def _process_rpeaks(self, rpeaks_raw, ecg_index, ecg_with_events, sampling_rate, steps):
        """Outlier detection, correction and HRV for the extracted R-peaks (see the class docstring for too few)."""
        outlier_detection_algo, outlier_correction_algo, hrv_r_peak_correction_algo, hrv_extraction_algo = steps
        # Under "raise", the largest minimum of all steps is checked right after the extraction (before any step runs).
        # Otherwise too few R-peaks for the HRV steps only give NaN HRV and keep the (valid) R-peaks.
        detection_steps = (outlier_detection_algo, outlier_correction_algo)
        hrv_steps = (hrv_r_peak_correction_algo, hrv_extraction_algo)
        required = self._required_rpeaks(
            detection_steps + hrv_steps if self.handle_missing_events == "raise" else detection_steps
        )
        outlier_mask = pd.DataFrame(False, index=rpeaks_raw.index, columns=["is_outlier"])
        try:
            _assert_min_rpeaks(rpeaks_raw, required, type(self).__name__)
        except InsufficientRPeaksError as e:
            self._handle_too_few_rpeaks(e, "The pipeline returns empty R-peaks (rpeaks_raw_ keeps the detected ones).")
            rpeaks = self._empty_rpeaks(ecg_index)
            ecg_processed = self._empty_ecg_processed(ecg_with_events)
            rpeaks_hrv, hrv_extracted = self._empty_hrv(hrv_r_peak_correction_algo, hrv_extraction_algo)
        else:
            try:
                if outlier_detection_algo is not None:
                    outlier_detection_algo.detect_outlier(
                        ecg=ecg_with_events.copy(deep=True),
                        rpeaks=rpeaks_raw.copy(deep=True),
                        sampling_rate_hz=sampling_rate,
                    )
                    outlier_mask = _validate_outlier_mask(
                        outlier_detection_algo.points_, rpeaks_raw.index, "outlier_detection_algo"
                    ).to_frame("is_outlier")
                # Correct R-peak outliers
                outlier_correction_algo.correct_outlier(
                    ecg=ecg_with_events.copy(deep=True),
                    rpeaks=rpeaks_raw.copy(deep=True),
                    outlier_detection_results=outlier_mask.copy(deep=True),
                )
                rpeaks = outlier_correction_algo.points_.copy(deep=True)
                ecg_processed = outlier_correction_algo.ecg_processed_.copy(deep=True)
            except InsufficientRPeaksError as e:
                self._handle_too_few_rpeaks(
                    e, "rpeaks_ is empty; rpeaks_raw_ and outlier_mask_ keep the detected R-peaks and outliers."
                )
                rpeaks = self._empty_rpeaks(ecg_index)
                ecg_processed = self._empty_ecg_processed(ecg_with_events)
                rpeaks_hrv, hrv_extracted = self._empty_hrv(hrv_r_peak_correction_algo, hrv_extraction_algo)
            else:
                rpeaks_hrv, hrv_extracted = self._run_hrv(
                    rpeaks, sampling_rate, hrv_r_peak_correction_algo, hrv_extraction_algo
                )
        return outlier_mask, rpeaks, ecg_processed, rpeaks_hrv, hrv_extracted

    @staticmethod
    def _get_sampling_rate(datapoint: EcgDatapoint) -> float:
        """Resolve ECG rate aliases without masking missing values or conflicting metadata."""
        aliases = ("sampling_rate_hz", "sampling_rate_hz_ecg", "sampling_rate_ecg", "fs", "sampling_rate")
        rates = {}
        sampling_rate = None
        for alias in aliases:
            value = getattr(datapoint, alias, None)
            if value is None:
                continue
            rate = _validate_sampling_rate_hz(value, alias)
            if sampling_rate is None:
                sampling_rate = rate
            rates[alias] = value
        if sampling_rate is None:
            raise EcgProcessingError(f"No valid ECG sampling rate found. Tried: {aliases}.")
        if len(set(rates.values())) > 1:
            raise EcgProcessingError(f"Conflicting ECG sampling rate attributes: {rates}.")
        return sampling_rate

    def _step_specs(self) -> tuple:
        """Name, step, expected base class, step kind (see ``STEP_KEYWORDS``), optional flag and rejected classes."""
        return (
            ("preprocessing_algo", self.preprocessing_algo, BaseEcgPreprocessing, "clean", False, ()),
            ("r_peak_algo", self.r_peak_algo, BaseEcgExtraction, "extract_rpeaks", False, (HrvExtraction,)),
            (
                "outlier_detection_algo",
                self.outlier_detection_algo,
                BaseRPeakOutlierDetection,
                "detect_outlier",
                True,
                (),
            ),
            (
                "outlier_correction_algo",
                self.outlier_correction_algo,
                RPeakOutlierCorrection,
                "correct_outlier",
                False,
                (RPeakOutlierCorrectionHrvLipponen2019,),
            ),
            (
                "hrv_r_peak_correction_algo",
                self.hrv_r_peak_correction_algo,
                RPeakOutlierCorrectionHrvLipponen2019,
                "correct_outlier_hrv",
                True,
                (RPeakOutlierCorrection,),
            ),
            (
                "hrv_extraction_algo",
                self.hrv_extraction_algo,
                HrvExtraction,
                "extract_hrv",
                True,
                (BaseEcgExtraction,),
            ),
        )

    def _validate_steps(self) -> None:
        """Validate the type and the parameters of every configured step before any cloning or processing.

        Every invalid configuration is a ``ValueError`` in every ``handle_missing_events`` mode: a missing or wrongly
        typed step, or an invalid parameter value or type (also in nested detectors).
        """
        specs = self._step_specs()
        for name, step, expected, action, optional, reject in specs:
            hint = " Wrap several detectors in an explicit RPeakOutlierDetectionChain." if "detection" in name else ""
            _validate_step(name, step, expected, action, optional=optional, reject=reject, hint=hint)
        for _, step, *_ in specs:
            if step is not None:
                getattr(step, "_assert_params", lambda: None)()

    def _clone_and_validate_steps(self) -> tuple:
        """Clone all (already validated) steps and forward the pipeline policy."""
        return tuple(self._clone_step(step) for _, step, *_ in self._step_specs())

    def _handle_too_few_rpeaks(self, error: InsufficientRPeaksError, consequence: str) -> None:
        """Apply ``handle_missing_events``: raise the error, or warn (``"warn"``); the caller continues as described."""
        if self.handle_missing_events == "raise":
            raise error
        if self.handle_missing_events == "warn":
            warnings.warn(
                f"{error} {consequence} If you want to ignore this warning, set handle_missing_events to 'ignore'.",
                UserWarning,
                stacklevel=3,
            )

    @staticmethod
    def _required_rpeaks(steps) -> int:
        return max((getattr(step, "_required_rpeaks", lambda: 0)() for step in steps if step is not None), default=0)

    @staticmethod
    def _empty_rpeaks(index: pd.Index) -> pd.DataFrame:
        """Empty R-peaks in the schema of ``RPeakOutlierCorrection`` (typed, index ``heartbeat_id``)."""
        return pd.DataFrame(
            {
                "r_peak_time": pd.Series(dtype=index.dtype),
                "r_peak_sample": pd.Series(dtype="Int64"),
                "rr_interval_ms": pd.Series(dtype="Float64"),
                "heart_rate_bpm": pd.Series(dtype="Float64"),
                "r_peak_quality": pd.Series(dtype="Float64"),
                "r_peak_outlier": pd.Series(dtype="Int64"),
            },
            index=pd.RangeIndex(0, name="heartbeat_id"),
        )

    @staticmethod
    def _empty_hrv_rpeaks() -> pd.DataFrame:
        return pd.DataFrame({"r_peak_sample": pd.Series(dtype="Int64")}, index=pd.RangeIndex(0, name="heartbeat_id"))

    @staticmethod
    def _nan_hrv(extraction) -> pd.DataFrame:
        nan_result = getattr(extraction, "_nan_result", None)
        return nan_result() if nan_result is not None else pd.DataFrame()

    @staticmethod
    def _empty_ecg_processed(ecg: pd.DataFrame) -> pd.DataFrame:
        """ECG annotations without R-peaks: no R-peak indicators or outliers and no heart rate."""
        ecg = ecg.copy(deep=True)
        for column in ("r_peak_indicator", "r_peak_outlier"):
            if column in ecg.columns:
                ecg[column] = pd.Series(0, index=ecg.index).astype(ecg[column].dtype)
        return ecg.assign(heart_rate_bpm=np.nan)

    def _empty_hrv(self, correction, extraction):
        if correction is None and extraction is None:
            return None, None
        return self._empty_hrv_rpeaks(), None if extraction is None else self._nan_hrv(extraction)

    def _run_hrv(self, rpeaks, sampling_rate, correction, extraction):
        if correction is None and extraction is None:
            return None, None
        rpeaks_hrv = rpeaks.copy(deep=True)
        hrv_extracted = None
        try:
            if correction is not None:
                correction.correct_outlier(rpeaks=rpeaks_hrv, sampling_rate_hz=sampling_rate)
                rpeaks_hrv = correction.points_.copy(deep=True)
            if extraction is not None:
                extraction.extract(rpeaks=rpeaks_hrv.copy(deep=True), sampling_rate_hz=sampling_rate)
                hrv_extracted = extraction.hrv_extracted_.copy(deep=True)
        except InsufficientRPeaksError as e:
            self._handle_too_few_rpeaks(
                e, "The detected R-peaks, outliers and corrected R-peaks are kept; hrv_extracted_ is NaN."
            )
            if hrv_extracted is None and extraction is not None:
                hrv_extracted = self._nan_hrv(extraction)
            if correction is not None and getattr(correction, "points_", None) is None:
                rpeaks_hrv = self._empty_hrv_rpeaks()
        return rpeaks_hrv, hrv_extracted

    def _clone_step(self, algorithm):
        """Apply the pipeline policy only to cloned steps that expose a corresponding tpcp parameter."""
        if algorithm is None:
            return None
        try:
            executed = algorithm.clone()
        except Exception as e:
            raise ValueError(f"A step of the pipeline cannot be configured: {e}") from e
        policies = {
            name: self.handle_missing_events
            for name in executed.get_params(deep=True)
            if name.split("__")[-1] == "handle_missing_events"
        }
        executed.set_params(**policies)
        return executed
