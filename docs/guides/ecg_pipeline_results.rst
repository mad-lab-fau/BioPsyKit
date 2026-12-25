:orphan:

ECG pipeline results and lifecycle
==================================

``EcgProcessingPipeline`` keeps each signal-processing stage available separately:

* ``ecg_raw_``: a copy of the input recording.
* ``ecg_clean_``: preprocessing output, before peak extraction and correction.
* ``ecg_processed_``: final ECG, including extractor annotations when supplied and
  the correction stage's heart-rate and outlier results.
* ``rpeaks_raw_``: extracted peaks before outlier correction.
* ``outlier_mask_``: the boolean detection mask aligned with ``rpeaks_raw_``.
* ``rpeaks_``: peaks after general outlier correction.
* ``rpeaks_hrv_``: peaks used for HRV extraction, after optional HRV-specific
  correction. If only HRV correction is enabled, its output is retained here.
  If both HRV steps are disabled, this is ``None``.
* ``hrv_extracted_``: extracted HRV features, or ``None`` when extraction is disabled.

Migration: code that previously read the final annotated ECG from ``ecg_clean_``
must use ``ecg_processed_``. ``ecg_clean_`` now consistently means preprocessing
output. Extractor annotations such as ``r_peak_indicator`` describe the original
detected events; correction does not regenerate those indicators.

Custom peak extractors that only expose ``points_`` remain supported. When no
``ecg_processed_`` is supplied, correction receives a copy of ``ecg_clean_``.

Executed algorithms
-------------------

Every configured algorithm is cloned before execution. Configured parameters stay
unchanged, and executed children are available as:

* ``preprocessing_algo_``
* ``r_peak_algo_``
* ``outlier_detection_algo_``
* ``outlier_correction_algo_``
* ``hrv_r_peak_correction_algo_``
* ``hrv_extraction_algo_``

Disabled children are represented by ``None``. Inspect these executed children for
their intermediate results. Pipeline output DataFrames are separate copies of
child outputs.

The pipeline's ``handle_missing_events`` parameter is forwarded to every cloned
child that exposes that parameter, including nested detector chains. The pipeline
policy takes precedence over a configured child's policy for this execution;
the configured child itself remains unchanged (an invalid policy of a child is still an error). This forwarding does not change
the individual algorithms' behavior when no events are detected.

Too few R-peaks
---------------

With ``handle_missing_events="raise"``, too few R-peaks raise
``InsufficientRPeaksError``. With ``"warn"`` and ``"ignore"``, the result depends on the stage that lacks R-peaks:

* The detection yields too few R-peaks (or the outlier detection/correction cannot run): ``rpeaks_`` and
  ``rpeaks_hrv_`` are empty, ``rpeaks_raw_`` keeps the detected R-peaks, and ``hrv_extracted_`` is NaN.
* Only the HRV steps lack R-peaks (e.g. the first 1024 samples of ``get_ecg_example()`` at 256 Hz: 5 detected, 3
  corrected R-peaks): detected R-peaks, outlier mask, and corrected R-peaks are kept; only ``hrv_extracted_`` is NaN.

``"warn"`` states in its warning which results were kept; ``"ignore"`` does not warn. Invalid parameters of any step
raise ``ValueError`` before processing in every mode.

Missing ECG samples
-------------------

Missing samples (NaN gaps) in the input ECG stay missing in every stage; they are never filled silently:

* ``ecg_clean_`` is NaN at the missing samples. Gaps are filled only for filtering, so samples next to a gap can
  contain small filter transients.
* R-peaks are detected on a gap-filled copy; R-peaks in gaps are discarded. ``rr_interval_ms`` and
  ``heart_rate_bpm`` of the R-peak before a gap are NaN in ``rpeaks_raw_`` and ``rpeaks_`` (the outlier correction
  imputes only outliers), and the heart rate and signal quality in ``ecg_processed_`` are NaN at missing samples.
* ``rpeaks_hrv_`` marks RR intervals that span a gap with NaN in ``rr_interval_ms``; the HRV-specific correction runs
  separately on each gap-free segment.
* ``hrv_extracted_`` excludes RR intervals that span gaps and differences of successive RR intervals across gaps.
  Frequency-domain features interpolate the RR series across gaps.

A false R-peak can be detected shortly after a gap; the outlier detection handles it like any other.

Repeated and failed runs
------------------------

Each run first clears the previous result set. The configuration and the ECG are validated before any stage runs.
Outputs and executed children are published together once all enabled stages have finished: either successfully, or
with the empty/NaN results described above for too few R-peaks under ``"warn"`` and ``"ignore"``. A run that raises
(invalid configuration or input, or ``"raise"`` with too few R-peaks) therefore exposes neither stale results from a
previous recording nor partial results from the failed execution. Exceptions still propagate.
Subsequent successful runs use fresh child clones and replace all optional
outputs, including setting disabled outputs to ``None``.
