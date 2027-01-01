# Changelog

## Unreleased

### Breaking changes

- `biopsykit.io`, `biopsykit.io.biomarker`, `biopsykit.io.ecg`: **Breaking** Excel writers
  (`write_pandas_dict_excel`, `write_result_dict`, `save_saliva`, and `write_hr_phase_dict`) now require `.xlsx`
  for Excel output and raise `FileExtensionError` for `.xls` paths before opening files (#110). Previously, `.xls`
  paths passed extension validation and wrote `xlsxwriter` XLSX output under a `.xls` filename. Excel readers
  (`is_excel_file`, `load_pandas_dict_excel`, and other loaders) still accept both `.xls` and `.xlsx`. The `.xlsx`
  writers now use a temporary-file context manager that removes partial output on write errors, preserves existing
  target files when an overwrite fails, and applies POSIX umask or existing target file permissions.
- `biopsykit.protocols.cft`: The `CFT` protocol methods (`baseline_hr`, `extract_cft_interval`, `onset`,
  `peak_bradycardia`, `mean_bradycardia`, `poly_fit`, `compute_cft_parameter`, `cft_plot`) and `CftFeatureExtraction`
  now use the same input format, interval convention, and code (#137). Both accept heartbeat-level data of one
  recording (columns `r_peak_time`, `heart_rate_bpm`); the `CFT` methods additionally accept a time-indexed heart rate
  series (`DatetimeIndex`, `TimedeltaIndex`, or a numeric index in seconds), converted by the new
  `heart_rate_to_heartbeats` (exported from `biopsykit.protocols`; use it to pass such a series to
  `CftFeatureExtraction`). The `CFT` methods and `CftFeatureExtraction` give identical features for the same data
  (`onset` and `peak_brady` are called `onset_time` and `peak_brady_time` in the algorithm).

  Intervals are selected by absolute time and are half-open `[start, end)` relative to the first heartbeat, as already
  in `CftFeatureExtraction` (the same rule as the subphase splitting, #131, after #168). Before, the `CFT` methods used
  `.loc[start:end]` and `between_time`: a heartbeat exactly at `cft_start` was part of the baseline and the CFT
  interval, a heartbeat exactly at `cft_start + cft_duration` was part of the CFT interval, and in recordings longer
  than 24 h the same time of day on another day was selected, too. Numeric second indices failed in
  `compute_cft_parameter`, `onset`, `peak_bradycardia`, `poly_fit`, and `cft_plot`.

  Latencies (`onset_latency`, `peak_brady_latency`) and the time zero of the polynomial fit of the `CFT` methods are
  now relative to `cft_start` instead of the first heartbeat of the CFT interval. A recording without onset gives NaN
  onset features instead of an `IndexError`, `peak_brady_slope` is NaN for a latency of 0, `poly_fit` raises a
  `FeatureComputationError` for fewer than three distinct beat times, and the baseline is the mean of `heart_rate_bpm`
  (not of the first column). `extract_cft_interval` returns the rows of the input. On `get_mist_hr_example()["MIST3"]`
  with `CFT()` (60/120/60 s) no beat lies on a boundary: baseline (86.570 bpm), mean and peak bradycardia, and the
  onset time are unchanged, `onset_latency` changes from 7.305 s to 7.875 s and `peak_brady_latency` from 27.433 s to
  28.003 s (the exposure starts 0.570 s before its first beat), and the dependent slopes and polynomial coefficients
  change slightly.

  Missing times (`NaT`/`NaN` in `r_peak_time` or the time index) are no longer dropped silently or rejected, in both
  APIs. No time is invented: a heartbeat without time lies between its nearest observed neighbours, which bounds the
  intervals it can belong to. Features that depend on a heartbeat whose interval membership is unknown are NaN (e.g.,
  a missing time between the baseline and exposure makes the baseline and all exposure features NaN, a missing time
  after the last certain exposure beat makes mean, peak, and polynomial fit NaN but keeps the onset), all other
  features and all other groups are unchanged. A missing time of the first heartbeat (the origin) makes all features
  of that recording NaN. Before, `CftFeatureExtraction` excluded such beats from every interval without notice (e.g.,
  a missing time inside the exposure changed the mean heart rate), and the `CFT` methods failed or selected by time of
  day. `extract_cft_interval` and `cft_plot` raise a `ValueError` naming the affected positions. Results for data
  without missing times are unchanged. Infinite and non-increasing observed times raise a `ValueError` in the `CFT`
  methods. Missing heart rates keep their existing behavior (NaN values are ignored by baseline and exposure means, a
  baseline of `[100, NaN]` is 100 bpm).
- `biopsykit.utils.data_processing`, `biopsykit.protocols`: **Breaking** subphases are now half-open `[start, end)`
  and `resample_sec` starts at 0 s (#131). Version 0.15.0 split subphases `(start, end]` (a sample exactly on a
  boundary belonged to the earlier subphase, only a subphase starting at 0 included `t = 0`) and `resample_sec`
  returned the times `1, ..., N` s. Now a subphase includes the sample at `start` and excludes the sample at `end`, so
  a boundary sample belongs to the later subphase and `t = 0` to the first one, for datetime and numeric times, for
  subphases given as durations and as `(start, end)` tuples, and also for the last subphase (a sample exactly at its
  end is not part of it; set the duration of the last subphase to 0 to keep all samples until the end of the data).
  `resample_sec` returns the times `0, ..., N-1` s (`N` is the duration rounded up, the first value of the data is at
  0 s and nothing is extrapolated beyond the last sample), so the number of rows is unchanged and a subphase of `d`
  seconds contains `d` samples. This applies to `split_dict_into_subphases`, `split_dataframe_into_subphases`,
  `resample_sec`, `resample_dict_sec`, `BaseProtocol.compute_hr_results` / `compute_hr_ensemble` (with
  `resample_sec=True`), and `compute_hrv_results` (R-peaks via `r_peak_time`). It is the rule `CftFeatureExtraction`
  already used.

  Results change where a sample lies on a boundary or is resampled. On `get_hr_subject_data_dict_example()`
  (Vp01/Vp02, phases Preparation, Talk, Math) with `compute_hr_results` and the subphases `{"Start": 20, "Middle": 30,
  "End": 10}` all 18 means of version 0.15.0 change (the 6 "Middle" means by at most 0.72 bpm, the others by up to
  1.03 bpm, e.g., Vp01 Math Start 97.687 to 96.658 bpm, Vp02 Math Middle 107.517 to 108.238 bpm; mean absolute change
  0.34 bpm). Phase means of the resampled example data change by at most 0.23 bpm. Normalized subphase results
  (`hr_result_{Vp01,Vp02}.xlsx` via `legacy_convert_hr_data`, `normalize_to="Baseline"`, subphases 20/30/10) change by
  up to 1.074 percentage points (Vp01 Stress Start). The shapes of `compute_hr_ensemble` are unchanged (first index
  0 s instead of 1 s); normalized ensembles (`normalize_to="Preparation"`, `get_hr_subject_data_dict_example()`)
  change by up to 0.142 at the same time labels, because the baseline mean moved. HRV results of the example R-peaks
  are unchanged because no R-peak lies on a boundary. HR above baseline (`compute_hr_above_baseline`) is unchanged for
  two reasons: the method splits per-beat data without `resample_sec`, and no beat lies on a boundary. Migration:
  results pinned against 0.15.0 must be updated; code that indexed resampled data by `1..N` must use `0..N-1`; to
  include a sample exactly at the end of the last subphase, use a last duration of 0.
- `biopsykit.signals.icg`, `biopsykit.utils.dtypes`: Raw ICG (impedance, column `icg`) and the ICG derivative (column
  `icg_der`) are now distinct schemas (#99). `IcgPreprocessingBandpass.clean`, `CPointExtractionScipyFindPeaks` and all
  B-point algorithms (including the Lozano et al. (2007) regressions, which do not read the signal values) require the
  column `icg_der` and raise a `ValidationError` (a `ValueError`) for a DataFrame with only `icg`. Before, the check
  accepted both and the single column was silently renamed to `icg_der`, so the same values gave identical C-/B-points
  and a filtered output labeled `icg_der` whether they were labeled raw or derivative (a synthetic impedance in Ohm, the
  integral of the `tests/test_data/pep` derivative, gave no C-point in any of the 15 heartbeats). Results for `icg_der`
  input are unchanged. There is no implicit differentiation: compute the derivative yourself (e.g.,
  `-np.gradient(z, 1 / fs)` for the usual -dZ/dt sign, so that the C-point is the positive maximum) and pass it as
  `icg_der`. `is_icg_raw_dataframe` now accepts only `icg`; use `is_icg_derivative_dataframe` for `icg_der`. The cleaned
  output of `IcgPreprocessingBandpass` is still labeled `icg_der`. The units are not checked (the peak prominence of
  `CPointExtractionScipyFindPeaks` is 1 in signal units, i.e., Ohm/s).
- `biopsykit.io.psg`: `PSGRecording.load_ground_truth(path)` loads the workbook given in `path` (str or Path), as
  documented (#108). Before, `path` was treated as a file inside the `edf` folder of a project layout: a str raised
  `AttributeError: 'str' object has no attribute 'parents'`, and a Path loaded `<path>/../../labels/PSG_analyse.xlsx`
  instead of the selected file (silently another recording's labels if that file existed, otherwise a warning and an
  empty DataFrame). Sheet `Schlafprofil`, `header=7`, and the first column as index are unchanged. A missing file now
  raises `FileNotFoundError` instead of warning and returning an empty DataFrame, an existing directory raises
  `IsADirectoryError`, and an existing `.edf` file raises a `ValueError` that points to the legacy loader. To keep the
  old behavior, use the new `PSGRecording.load_ground_truth_legacy(edf_path)` (same discovery, warning, and empty
  result) or `PSGRecording.legacy_ground_truth_path(edf_path)` to get the workbook path.
- `biopsykit.utils.array_handling`: `sliding_window_view` and `sliding_window` return `(n_windows, window_length, 1)`
  instead of `(n_windows, window_length)` for a 2-D input with a single column (the column axis is no longer
  squeezed). Use `data[:, 0]` of the 1-D input or `result[..., 0]` if the old shape is needed. `sliding_windows_imu`
  returns an integer instead of a floating point index for integer index labels (#101).
- `biopsykit.signals.imu.RestPeriods`, `biopsykit.signals.imu.WearDetection`: `predict` raises a `ValueError` for a
  `Series` or an array that is not 2-D with three columns, and `RestPeriods.predict` for a DataFrame without
  the columns `acc_x`, `acc_y`, `acc_z` (before, a `KeyError`). A `Series` was accepted by `WearDetection` before
  and treated as a single axis (#101).
- `biopsykit.signals.pep`, `biopsykit.signals.icg`: `PepExtraction.extract`, the B-point extractors, and the B-point
  outlier correctors `OutlierCorrectionLinearInterpolation` and `OutlierCorrectionForouzanfar2018` raise a
  `ValidationError` if the heartbeat IDs of the input tables differ (#97, #153). Before, `PepExtraction` accepted a
  subset of heartbeats (e.g., one phase) together with the full Q-peak and B-point tables, and missing Q- or B-points
  gave NaN. Migration: select the same heartbeats in all tables, e.g., `q_peaks.loc[heartbeats.index]`. Results for
  tables with identical IDs in the same order are unchanged. Details: see Bugfixes.
- `biopsykit.plotting`: `feature_boxplot` and `multi_feature_boxplot` raise a `ValueError` for some inputs that were
  accepted before (#115, #157): NaN, `None`, or out-of-range p-values of annotated box pairs, `test` or
  `perform_stat_test=True` together with box pairs, and, for `multi_feature_boxplot`, a number of `axs` that differs
  from the number of features. Migration: remove box pairs without a defined p-value, pass only `pairs` and `pvalues`
  (e.g., from `StatsPipeline.sig_brackets`), and pass one axes per feature. Details: see Bugfixes.

- The participant index level is called `participant` instead of `subject` by default, and no function requires a level
  called `subject` anymore. **Breaking** for code that accesses the level by name (e.g.,
  `.xs("Vp01", level="subject")`, `groupby("subject")`, `reset_index()["subject"]`) in the output of:
  - the loaders `load_time_log`, `load_subject_condition_list`, `load_questionnaire_data`, `load_saliva_plate`,
    `load_saliva_wide_format`, `load_biomarker_results`, and all example data loaders in `biopsykit.example_data`. The
    column given by `subject_col` (e.g., `ID`) is renamed to `participant`. Only a column that is already called
    `subject` in the file keeps its name (deprecated, see below) unless `participant_level` is given.
  - `mean_per_subject_dict` and `merge_study_data_dict` with default level names, and the results of the protocol
    classes (`compute_hr_results`, `compute_hrv_results`, ...).
  - `biopsykit.io.write_result_dict`, whose default is now `index_name="participant"`: the first column of the exported
    file has a different name.

  The HRV warnings of the protocols name the `participant` instead of the `subject`. Numerical results do not change.
  Migration: use `participant` in your code, or keep the old name with `participant_level="subject"`. Function,
  type, and parameter names (`subject_col`, `exclude_subjects`, `SubjectDataDict`, ...) are unchanged.
- **Deprecated:** Data with an index level (or column) `subject` are still accepted if there is no level
  `participant`, and the results keep the name `subject`, but a `DeprecationWarning` is emitted. Rename the level to
  `participant` or pass its name explicitly.

### New Features

- `biopsykit.io`: New base class `BaseRecording` for all recordings (#174). It provides `start_time` (pandas timestamp or
  `None`), `timezone`, `sampling_rates_hz` (per datastream), `sampling_rate_hz` (common rate or `None`) and
  `data_as_df(index=..., datastreams=...)`. Classes for other devices can inherit from it.
  Biopac, Fibion, Muse and PSG support both keywords and keep their original positional calls. Select exact stream
  names from `sampling_rates_hz` to combine only streams with the same rate. For example, on a mixed-rate PSG recording,
  `recording.data_as_df(index="time", datastreams="ECG")` uses the ECG rate. Combining different rates raises
  `ValueError` without resampling.
- `biopsykit.io.tfm`: `TFMRecording.from_mat_file` reads the names and clock times of the recorded phases (`phases`) and
  sets the sampling rates (ECG: 1000 Hz, ICG: 500 Hz). `data_as_df(phase=...)` selects a phase (#174).
- The name of the participant index level is configurable via the new parameter `participant_level` (default `None`:
  `participant`, or the deprecated `subject`) in the validators `is_subject_condition_dataframe`,
  `is_biomarker_raw_dataframe`, `is_saliva_raw_dataframe`, `is_saliva_feature_dataframe`, in `biopsykit.saliva`
  (`max_value`, `initial_value`, `max_increase`, `auc`, `slope`, `standard_features`, `mean_se`), the data loaders of
  `biopsykit.io`, `save_saliva`, `mean_per_subject_dict`, `mean_se_per_phase`, `add_subject_conditions`,
  `split_subject_conditions`, `saliva_plot`, `saliva_feature_boxplot`, and `BaseProtocol`.
- `biopsykit.saliva`, `biopsykit.protocols`: Support `crp`, `progesterone`, and `estradiol` in saliva column
  suggestions, protocol saliva plots (including the combined legend and `CAR.car_saliva_plot`), and saliva feature
  boxplots (#38). Default labels contain no unit. Other compounds, ratios, and derived values are excluded from the
  suggestions by a limited list of words, so check the suggested columns or pass `col_pattern`. For these analytes,
  `saliva_feature_boxplot` restricts long-format data to the requested `feature`, and both feature boxplot functions
  set feature tick labels only if `x` is `saliva_feature`, following `order`. `load_saliva_plate` raises a
  `ValueError` that asks for `data_col` for `progesterone` and `estradiol`.
- `biopsykit.saliva.utils`: For pairs of saliva types that include `crp`, `progesterone`, or `estradiol`,
  `extract_saliva_columns` raises a `ValueError` if an inferred column pattern selects a column that is also selected
  for the other type (#38). Explicit `col_pattern` selections may still overlap.
- `biopsykit.utils.dtypes`: New `EcgProcessedDataFrame`, `ECG_PROCESSED_DATAFRAME_COLUMNS` and
  `is_ecg_processed_dataframe(data, require_annotations=True, raise_exception=True)` validate the current processed
  ECG schema (`ecg_processed_` of `RPeakExtractionNeurokit`, `RPeakOutlierCorrection` and `EcgProcessingPipeline`:
  `ecg`, `r_peak_indicator`, `ecg_quality`, `r_peak_outlier`, `heart_rate_bpm`; all required by default, so raw ECG is
  rejected; `require_annotations=False` requires only `ecg`, e.g., for a pipeline with a custom extractor without
  `ecg_processed_`). The legacy `EcgResultDataFrame` /
  `is_ecg_result_dataframe` (`ECG_Raw`, ...) and `RPeakDataFrame` / `is_r_peak_dataframe` (`R_Peak_Idx`,
  `RR_Interval` in seconds) are unchanged and used by the deprecated `EcgProcessor`; their documentation now points
  to the current types (`RR_Interval` s -> `rr_interval_ms` ms, see `legacy_convert_rpeak_data`) (#98).
- `biopsykit.utils.dtypes`: New `IcgDerivativeDataFrame` and `is_icg_derivative_dataframe` for the ICG derivative
  (column `icg_der`, first time derivative of the thoracic impedance, usually in Ohm/s, with the C-point as positive
  maximum, i.e., -dZ/dt). Units and sign cannot be checked from the data (#99).
- `biopsykit.signals.eeg`: New `EegBandPower` algorithm (and `DEFAULT_FREQ_BANDS`) computes (relative) band power in
  Welch windows via `extract(data, sampling_rate_hz=...)` and returns `band_power_` (indexed by window center) and
  `windows_` (`start`, `center`, `end` timestamps and `start_sample`, `end_sample`), derived from the actual Welch
  settings and the sample timestamps. The timezone of the input is preserved. With default parameters, the band power
  values are identical to `EegProcessor.relative_band_energy`, whose `eeg_result` timestamps are unchanged (evenly
  spaced from the first to the last input timestamp, always converted to `Europe/Berlin`, so they do not match the
  windows; e.g., 10 s at 250 Hz: 73 windows 0.124 s apart, legacy spacing 0.1388 s). `center` is the exact midpoint
  between the first and last sample of a window (not rounded to the index resolution). NaN samples and missing
  timestamps (`NaT`) give NaN power and `NaT` coordinates only for the windows that contain them. Gaps inside a window
  and a `sampling_rate_hz` that differs from the index spacing are not detected (the caller is responsible for the
  sampling rate). Without `mne`, `extract` raises an `ImportError` (`biopsykit[mne]` extra) (#119).
- `biopsykit.questionnaires.utils`: `zero_pad_columns` has a new keyword argument `subset` to zero-pad only the selected
  columns; the padding width is determined from these columns only. An empty `subset` leaves all labels unchanged and
  unknown labels raise a `KeyError` before the dataframe is changed. The default (`None`) still pads all columns (#41).

### Bugfixes

- `biopsykit.questionnaires`: `psqi` uses the limits of the
  [scoring rules of the University of Pittsburgh](https://www.sleep.pitt.edu/sites/default/files/assets/Instrument%20Materials/Exhibit%20A-PSQI%20scoring.pdf)
  (#176). **Results change:**
  - `SleepDuration`: exactly 7 h gives 0 (was 1) and exactly 6 h gives 1 (was 2), so the total index of these
    participants is one point lower. Non-integer durations (e.g., 6.5 h) no longer raise a `TypeError`.
  - `HabitualSleepEfficiency`: the efficiency is not rounded to full percent before scoring, e.g., 84.7 % gives 1
    (was 0). Values above 84.5 %, 74.5 %, and 64.5 % but below 85 %, 75 %, and 65 % score one point
    higher.
  - A sleep latency of 0 min and a sleep duration of 0 h are scored. Before, the affected components were missing and
    the total index was the sum of the others. Non-integer latencies are accepted, too.
  - Missing (NaN) answers to questions 1-9 are no longer ignored: `SleepDisturbances` (questions 5b-5i),
    `DaytimeDysfunction` (questions 8 and 9), and `TotalIndex` are missing if any value they are computed from is
    missing. Before, the available values were summed, so these scores could be too low. Only a missing question 5j
    still counts as 0.
  - A missing (NaN) sleep duration, bedtime, or getting up time gives missing components for this participant only.
    Before, a missing duration raised an error and a missing time gave a score computed from an invalid time in bed.
  - Negative or infinite latencies and durations raise a `ValueRangeError`. Before, a negative value could shift the
    scores of all participants in the table.
- `biopsykit.questionnaires`, `biopsykit.metadata`: The item range validation (e.g., in `pss`, `invert`, `bmi`) only
  checks observed values. A table, a subscale, or a participant without any observed item no longer raises
  `ValueRangeError` (before, an entirely missing table raised it and emitted two "All-NaN axis" `RuntimeWarning`s
  while a missing participant row passed); the scores of these entries are NaN, all other results are unchanged
  (#106). Observed items must be finite (`inf`/`-inf` raise `ValueRangeError` with a dedicated message) and within the
  score range, where the bounds (e.g., `0`) are valid. Nullable data (`Int64`, `Float64`, `pd.NA`, `None`) is handled
  like NaN (before, `pd.NA` in object columns raised `TypeError`). `decimal.Decimal` items are still supported and
  compared exactly with the bounds. Strings (including numeric strings such as `"1"`, which are never converted) and
  complex numbers (before, the imaginary part was silently ignored for complex dtypes) raise `ValueRangeError`, or
  return `False` for `raise_exception=False` (before, a `TypeError` for strings and objects). An empty table is valid
  (before, a `ValueError` from NumPy). Shape checks (e.g., the number of columns) are unchanged. Scoring rules for
  partially missing items are unchanged.
- `biopsykit.signals.pep`, `biopsykit.signals.icg` (#97): `PepExtraction.extract` accepts the minimal
  heartbeat, Q-peak and B-point tables (columns `start_sample`, `end_sample`, `r_peak_sample`, `q_peak_sample`,
  `b_point_sample`) that the validators in `biopsykit.utils.dtypes` accept. Before, it raised `KeyError: 'start_time'`
  (and for `rr_interval_sample` and `nan_reason`). Optional columns are used if present: without `rr_interval_sample`
  the result columns `rr_interval_sample`, `rr_interval_ms` and `heart_rate_bpm` are missing values (not
  reconstructed), `start_time` is passed through as `heartbeat_start_time` only if present, and a missing `nan_reason`
  gives no reason. The three tables are matched by `heartbeat_id` and the result follows the order of `heartbeats`.
  Duplicated, missing, or additional heartbeat IDs raise a `ValidationError` (before: missing IDs gave silent NaN PEP
  values, additional IDs were dropped silently, duplicates failed with a pandas error). This also applies to a subset
  of heartbeats (e.g., one phase) combined with the full Q-peak and B-point tables, which used to return the results of
  the subset: pass `q.loc[heartbeats.index]` and `b.loc[heartbeats.index]` instead. Empty `heartbeats` with non-empty
  event tables used to return an empty result and now raise as well. Missing (NaN/NA) heartbeat IDs are rejected, and
  the error message names differing ID dtypes (e.g., `"0"` versus `0`). The same check applies to the C-points of all
  B-point extractors (`BPointExtraction*`, including `BPointExtractionAbelStuehler2026.extract_training_features`) and
  of `OutlierCorrectionLinearInterpolation` and `OutlierCorrectionForouzanfar2018`. Before, C-points were matched by
  label: duplicated or missing IDs raised a pandas error or `KeyError`, additional IDs were ignored silently, and
  `BPointExtractionLozano2007LinearRegression` and `BPointExtractionLozano2007QuadraticRegression` with
  `moving_average_window > 1` selected the C-point windows by label slices, so C-points in a different row order gave
  different B-points (with `moving_average_window=3`, all B-points were NaN for reversed C-points of the PEP test
  recording). All three outlier correctors accept B-points without `nan_reason`. PEP values for valid,
  consistently labeled inputs are unchanged.
- `biopsykit.signals.imu`, `biopsykit.utils.array_handling`: `find_static_moments`, `sliding_windows_imu`, `RestPeriods.predict`,
  and `WearDetection.predict` accept `numpy.ndarray` input as documented (#101). Arrays have the shape
  `(n_samples, 3)` (`find_static_moments`: 2 or 3 columns; `sliding_windows_imu`: any number of columns, a 1-D array or
  `Series` has one axis) with columns in the order x, y, z; `RestPeriods` and `WearDetection` treat them like a
  DataFrame with the columns `acc_x`, `acc_y`, `acc_z` and a `RangeIndex`, so the sample position is the time. Other
  shapes and a `Series` raise a `ValueError`. `sliding_window_view` (and `sliding_window`) no longer squeeze the result:
  the shape is always `(n_windows, window_length)` or `(n_windows, window_length, n_columns)`, also for one window
  (before, `(window_length,)`, which made `find_static_moments`, `sliding_windows_imu`, `WearDetection.predict`, and
  `find_first_static_window_multi_sensor` fail with an `AxisError`, `IndexError`, or `ValueError` for recordings of
  exactly one window) and for no window (empty input, or input shorter than the window without padding; before, an
  error): an empty `(0, window_length[, n_columns])` array. `find_static_moments` returns
  an empty interval table for these inputs, `find_first_static_window_multi_sensor` raises its documented
  `ValueError("No static window was found")`, and `sliding_windows_imu` and `WearDetection.predict` return empty
  tables. Results for recordings with several windows are unchanged.
- `biopsykit.signals.imu`: `sliding_windows_imu` and `RestPeriods.predict` keep the type of the index of the input.
  Windows of `sliding_windows_imu` are labelled by the index entry of their first sample. Before, the labels were
  converted to floating point numbers: integer labels became floats (`0.0, 10.0, ...`) and `DatetimeIndex` labels
  (naive and timezone-aware) were rounded to about 100 ns (e.g., `08:00:00.123000064` instead of `08:00:00.123`).
  `RestPeriods.predict` raised an `OutOfBoundsDatetime` error for every nanosecond-resolution `DatetimeIndex` (the
  default of `pd.date_range`); it now returns timestamps for naive and timezone-aware recordings. Indexes with
  microsecond resolution (such as the one of `get_sleep_imu_example`) worked before and are unchanged.
- `biopsykit.signals.imu.RestPeriods`: `predict` returns an empty dataframe with the columns `start`, `end`,
  `total_duration` (no row; datetime or integer `start`/`end` as for a result) if no rest period can be determined:
  the recording is too short for a 5 minute angle estimate (e.g., `np.ones((100, 3))`; before, an `IndexError`), the
  angle is undefined, or no window is classified as rest (e.g., a constant signal; before, a `ValueError`). Successful
  results are unchanged. `predict_pipeline_acceleration` returns `{}` in this case (before, an `IndexError`).
  For an index that is not a `DatetimeIndex`, `start` and `end` are minutes since the first sample computed from the
  sample positions. Before, they were computed from the index labels, which gave the same values only for a
  `RangeIndex` starting at 0 without gaps; for data cut to a wear block (`iloc` slice that keeps its labels) they
  were offset by the start of the block, so the bed interval of `predict_pipeline_acceleration` for a `RangeIndex`
  (an `AttributeError` before, see `WearDetection`) would have been wrong.
- `biopsykit.signals.imu.WearDetection`: `predict` works for non-datetime indexes (before, an `AttributeError`
  for recordings of more than one window). `start` and `end` are zero-based sample positions as half-open interval
  `[start, end)` (slice with `data.iloc[start:end]`; the last, incomplete window ends at `len(data)`), consistent
  with the other interval tables (#63). For datetime indexes the output is unchanged: timestamps of the first and the
  last sample of the window (`end` inclusive).
- `biopsykit.plotting.lineplot`: Raw (not preaggregated) `y` values of object dtype holding finite `Decimal` values
  and categorical columns with real, non-boolean numeric categories are aggregated to mean and standard error by their
  numeric value (as float64), identical to float input. Before, they raised a `TypeError` (`unsupported operand
  type(s) for -: 'float' and 'decimal.Decimal'` or `category dtype does not support aggregation 'mean'`), although
  the same values already worked as preaggregated `mean` and `se` columns. Categories are never aggregated by their
  codes. `Decimal("NaN")`, `None`, and `pd.NA` count as missing and propagate as NaN. Non-numeric values (e.g.,
  strings, also numeric strings), complex values, and boolean or non-numeric categories raise a `TypeError`, and
  infinite or float-overflowing `Decimal` values and integers a `ValueError`, naming the column, before a figure is
  created. The input data is not modified. Raw object columns of Python numbers are now converted to float64 before
  aggregation, so they give bit-identical results to float64 input; this can change the last digits (e.g., for 1000
  values of `default_rng(0).normal(size=1000) * 1e3` in 5 phases of 200 values the mean of the first phase changes
  from 15.263139659940608 to 15.263139659940594, largest difference of mean and error bars 5.7e-14). Float, integer,
  nullable, and preaggregated input is otherwise unchanged.
- `biopsykit.plotting`: `feature_boxplot` and `multi_feature_boxplot` validate all features, axes, box pairs and
  p-values before creating a figure or drawing on supplied axes, so an invalid setting (also of a later feature)
  leaves existing axes untouched and no new figure behind (#115). `multi_feature_boxplot` raises a `ValueError` if
  the number of `axs` differs from the number of features (previously, surplus features or axes were silently
  dropped), if `axs` contains an axes twice, axes of different figures or of a subfigure, if `features` is empty, if a
  dict `order` lacks a feature, or if a feature has no non-missing `y` values (previously a seaborn error after
  earlier features were drawn). Box pairs that name unavailable categories, p-values that do not match the box pairs
  (also p-values without box pairs), or are not numbers between 0 and 1 (previously accepted, e.g. `1.5`) raise a
  `ValueError`. Annotated box pairs now require defined p-values: NaN or `None` p-values raise a `ValueError` naming
  the pairs (previously, NaN drew no bracket). `test` or `perform_stat_test=True` together with box pairs raises a
  `ValueError`: tests were never computed inside the plot (without p-values this already failed, with p-values
  `test` was ignored); pass the p-values, e.g., from `StatsPipeline.sig_brackets`.
- `biopsykit.plotting`: `multi_feature_boxplot` matches the keys of the `pairs`/`pvalues` dicts to features by exact
  name instead of substring matching and aligns pairs and p-values by the same key. Previously, feature `"hr"` also
  took the brackets of `"hrv"` and the p-values depended on the insertion order of the dicts (#115). Tuple keys still
  refer to all features they contain, keys of unplotted features are ignored.
- `biopsykit.classification`: `compute_additional_metrics` and
  `SklearnPipelinePermuter.compute_additional_metrics` (and thus `SklearnPipelinePermuter.metric_summary(
  additional_metrics=...)`) now share one metric lookup and one fold aggregation (#112). Supported are scalar
  scikit-learn metrics of the form `func(y_true, y_pred)` that are computed from the true and the hard predicted labels
  of each fold (e.g., `"accuracy"`, `"f1"`, `"matthews_corrcoef"`). A metric is the name of a function in
  `sklearn.metrics` or that name without the suffix `_score`; an unknown name or a non-function member of
  `sklearn.metrics` (e.g., `cluster`) raises a `ValueError`. Non-scalar functions (e.g., `confusion_matrix`,
  `roc_curve`) are not supported and fail with the error of the called function (`TypeError` or `ValueError`).
  Probabilities or decision scores are not available, so metrics that expect them (e.g., `roc_auc_score`, `log_loss`,
  `brier_score_loss`) are computed from hard labels and do not measure the quality of predicted probabilities; calls
  that worked before keep working with the same values. The existing output column names are kept: the function returns
  `mean_test_<sklearn name>`/`std_test_<sklearn name>` (e.g., `mean_test_accuracy_score`), the permuter method strips a
  trailing `_score` (e.g., `mean_test_accuracy`). Names without an `_score` equivalent (e.g., `matthews_corrcoef`),
  which the permuter method rejected before, now work there and are named like in the function. Values,
  `pos_label`/`zero_division` handling, fold order and the mean/std over folds are unchanged (a fold with an undefined
  score is still skipped by the mean/std, and a column that collides with an existing scoring column still fails on
  join). Both entry points no longer fail with `unknown is not supported` when all outer folds have the same size
  (`metric_summary` stores the fold labels as an object array whose numeric folds scikit-learn cannot classify); object
  folds that hold only numbers are converted to a numeric array, string and mixed labels and the stored summary are
  not changed. If this conversion, or the comparison of a converted fold with a list, tuple or array of the other
  labels, would go through `float64` and merge integer labels above `2**53`, a `ValueError` is raised instead of a
  changed score. The function no longer emits a pandas `FutureWarning` from `DataFrame.stack`.
- `biopsykit.signals`, `biopsykit.signals.ecg`: The public namespaces now export all their subpackages (#104).
  `biopsykit.signals` lists `pep` in `__all__` and imports it, so `signals.pep` and `from biopsykit.signals import *`
  work without an explicit `import biopsykit.signals.pep`. `biopsykit.signals.ecg` lists `aggregation` and
  `outlier_correction` in `__all__` and imports both (before, `ecg.aggregation` raised `AttributeError` unless imported
  explicitly, and `ecg.outlier_correction` only worked as a side effect of other imports). Explicit dotted imports behave
  as before. Optional backends (e.g., `mne`) are still not imported at package import.
- `biopsykit.signals.imu.wear_detection`, `biopsykit.sleep.sleep_processing_pipeline`:
  `WearDetection.get_major_wear_block` returns `None` instead of raising `ValueError: attempt to get argmax of an empty
  sequence` if the wear detection result is empty or contains no wear block (e.g., all non-wear data, #102).
  `WearDetection.cut_to_wear_block(data, None)` returns empty data, and `predict_pipeline_acceleration` returns an empty
  dict for such input (as for other inputs without a usable result) instead of raising. Results for data with at least
  one wear block are unchanged; code that calls `get_major_wear_block` itself must check for `None`.
- `biopsykit.stats.multicoll`: `remove_multicollinearity_correlation` also removes features with an absolute
  correlation of exactly 1 with a preceding feature (e.g., duplicated or rescaled columns); the first of these columns
  is kept. Before, all of them were kept, so the selected features change for data with perfectly correlated columns.
  Example: for `a = [1, 2, 3, 4, 5]`, `b = 2 * a`, `c = [2, 1, 5, 3, 4]` and the default threshold, the result has the
  columns `a`, `c` instead of `a`, `b`, `c` (#164).
- `biopsykit.utils.data_processing`: `exclude_subjects` removes all listed subjects that exist in a dataframe even if
  some of the passed IDs do not exist in it (it still warns). Before, no subject was removed from that dataframe, so
  results computed after such an exclusion can change (#165).
- `biopsykit.signals.rsp`: `RspProcessor.rsp_compute_rate` returns NaN if fewer than two valid respiration cycles are
  detected (e.g., constant or empty signals, or a single breath). Before, it raised an `IndexError` or `ValueError`.
  Results for signals with two or more valid cycles are unchanged (#103).
- `biopsykit.saliva`: Feature extraction and column-pattern utilities support non-string analyte sequences,
  including tuples, consistently with lists. Column patterns are paired one-to-one with analytes, and mismatched
  lengths raise `ValueError`. A single regex string is accepted for exactly one analyte (#113).

### Changes

- `biopsykit.io`: **Deprecated** `start_time_unix` (Biopac, Fibion, PSG), `PSGRecording.start_time_datetime` and
  `PSGRecording.sampling_rate` now emit `FutureWarning` and will be removed in version 1.0 (#174). Use `start_time`
  and `sampling_rate_hz`. For PSG Unix seconds use `recording.start_time.timestamp()` when the start is known.
  The old getters preserve their return types. Per-stream attributes such as `sampling_rate_hz_ecg` remain available
  without warnings.
- `biopsykit.io.tfm`: **Breaking:** `TFMRecording.data_as_df` returns a DataFrame like the other recordings instead of a
  dictionary with the raw signals (#174). Phases are joined in recording order, pauses remain visible as gaps in the
  time index. ECG and ICG have different sampling rates, so select them separately, e.g.
  `{name: recording.data_as_df(datastreams=name) for name in recording.channels}`. The channel attributes (e.g.
  `recording.ecg_1`) of recordings loaded from MAT files are DataFrames instead of arrays.
- `biopsykit.io`: The classes that hold a single recording of a device were renamed from `*Dataset` to `*Recording`, so
  that they are not confused with `tpcp.Dataset`, which is an index over many datapoints:
  - `biopsykit.io.biopac`: `BiopacDataset` -> `BiopacRecording`
  - `biopsykit.io.eeg`: `MuseDataset` -> `MuseRecording`
  - `biopsykit.io.fibion`: `FibionDataset` -> `FibionRecording`
  - `biopsykit.io.psg`: `PSGDataset` -> `PSGRecording`
  - `biopsykit.io.tfm`: `TFMDataset` -> `TFMRecording`

  Only the names changed. The old names are deprecated: they still refer to the same classes (imports, `isinstance`
  checks, and unpickling keep working), but emit a `FutureWarning` and will be removed in version 1.0.

### Internal Changes

- Documentation: The user guide describes the current entry points, data formats, units, and migration steps with
  standalone examples, replacing the placeholder page (#105).
- Tests: Shared action contract tests cover ECG, ICG, PEP, and EEG algorithms: unchanged configuration and inputs,
  isolated clones, chainable actions, and fresh results on reuse (#105).

## Version 0.15.0 - December 25, 2026

### Dependencies

- `biopsykit`: NumPy 2 is required (`numpy>=2,<3`; 0.14.0 required `numpy>=1.26,<2`). Matplotlib must be
  `>=3.9,<4` (0.14.0: `<3.9`), which makes BioPsyKit compatible with packages that need matplotlib 3.9 or newer.
- `biopsykit`: NeuroKit2 `>=0.2.13,<0.3`, pandas `>=2.2.2,<3`, SciPy `>=1.13,<2`, scikit-learn `>=1.5,<2`, and the
  optional `mne` extra `>=1.10.0,<2`.
- `biopsykit`: Python `>=3.10,<4.0` (tested with 3.10 to 3.13).
- `biopsykit`: `ts2vg` is no longer installed; install it separately for NeuroKit's visibility-graph detectors.
  Further new or raised minimum versions: see Changes.
- This release contains many breaking changes, please read the section "Breaking changes" before upgrading.

### Breaking changes

- `biopsykit.saliva`: Initial value, maximum increase, standard features (argmax) and mean/SE now use
  the same default sample ordering as AUC and slope. This can change results for previously misordered samples.

- `biopsykit.classification`: `predictions_as_df` and `predict_proba_from_estimator` have a new parameter
  `include_outer_fold`. With the default `None`, the index level `outer_fold` (position of the split in
  `outer_cv.split()`) is appended if at least one sample was tested in more than one outer fold (e.g.,
  `RepeatedStratifiedKFold`), so that the repeated rows of a sample can be told apart (the repetition is
  `outer_fold // n_splits`). Before, these exports contained duplicate index entries per sample. For splitters that do
  not partition the samples (e.g., `ShuffleSplit`), pass `include_outer_fold=True` to get the same output schema for
  every draw. Outputs of non-repeated CV are unchanged (#111).
- `biopsykit.signals.icg`: `IcgPreprocessingBandpass.clean` uses one fixed minimum for all methods (class constants
  `MIN_DURATION_S = 1.0` and `MIN_SAMPLING_RATE_HZ = 100.0`), aligned with ECG (#138, #100). A signal with fewer than
  `ceil(1 s * sampling_rate_hz)` samples raises `InsufficientSignalDurationError` (a `ValueError`). This affects short
  finite signals that were filtered before (e.g., 99 samples at 100 Hz, for all methods) and short signals that #127
  returned as all-NaN. A sampling rate below 100 Hz raises a `ValueError` (before, `butterworth` needed more than
  50 Hz and `elliptic` more than 80 Hz). `sampling_rate_hz` must be a finite positive real number (not `bool`) and is
  validated first, also for empty and one-sample input; `method` is validated before the empty-input shortcut. Empty
  input still returns an empty frame, and entirely missing short signals return an all-NaN frame. For `savgol`,
  missing values now give NaN for exactly the affected outputs (interior outputs whose 61-sample window contains a
  NaN; the first/last 30 outputs if a NaN lies in the first/last 61 samples), including on NumPy/SciPy versions
  where the edge fit previously raised an error. Butterworth and elliptic filters still propagate NaN to the
  whole output. Filling missing samples for `savgol` can change the dtype inferred by SciPy for sparse input.
  Integer filtering is corrected as described under Bugfixes.
- `biopsykit.signals.icg`: The B-point outlier detection of `OutlierCorrectionForouzanfar2018` and
  `OutlierCorrectionLinearInterpolation` (`BaseBPointOutlierCorrection.detect_b_point_outlier`) now follows
  Forouzanfar et al. (2018): a B-point is an outlier if its *absolute* deviation from the median exceeds 3 times the
  *scaled* MAD (MAD x 1.4826, as MATLAB's `isoutlier`), i.e., if it occurs too early or too late (#95). Before, only
  positive deviations (B-points too early) were flagged, the threshold used the unscaled MAD (about 1.48 times tighter
  than published), and a single missing B-point made the MAD NaN, so no finite outlier was detected in that cycle.
  Median and MAD are now computed from finite values only; missing B-points are still returned for imputation; infinite
  values raise a `ValueError`. Both algorithms now emit a `UserWarning` when they stop at their maximum number of
  correction cycles (29 and 199) while outliers are still detected (before, they stopped silently). Results change for
  most inputs. On the PEP test data (`tests/test_data/pep/pep_test_ecg.csv`/`pep_test_icg.csv`, 1000 Hz, 15 heartbeats;
  `HeartbeatSegmentationNeurokit`, `CPointExtractionScipyFindPeaks`, `BPointExtractionForouzanfar2018`,
  `QPeakExtractionMartinez2004Neurokit`, `PepExtraction`, all defaults), 7 (linear interpolation) and 8 (Forouzanfar)
  instead of 4 and 3 B-points are corrected and the mean PEP changes from 92.0 to 87.7 ms and from 91.8 to 86.9 ms;
  both converge after 3 cycles. A B-point shifted 100 samples later is now corrected (3891 to 3788/3787; detected value
  3791; mean PEP 110.0 to 91.5 ms and 100.7 to 91.7 ms) instead of being kept (PEP 198 ms). Known limitation (as in the
  published method): the stationarization baseline is computed with the outliers included, so neighbors of a large
  outlier can be over-corrected. For a B-point shifted 100 samples earlier, its neighbors move up to 52 samples
  earlier and the mean PEP drops from 90.6 to 71.0 ms (linear interpolation) and from 89.8 to 72.7 ms (Forouzanfar).
- `biopsykit.io.psg`: `PSGDataset.load_data` (and therefore `load_data_folder` and `from_edf_file`) selects
  datastreams by substring, like `pandas.DataFrame.filter(like=...)`, and raises the documented `ValueError` when a
  requested datastream matches no channel of the EDF file (#109). Each entry of `datastreams` selects all channels
  whose name contains it (case-sensitive), e.g. `"EEG"` loads `"EEG Fpz"` and `"EEG Cz"`; exact channel names keep
  working. The error message names the unmatched datastreams and lists the available ones. Before, the error was
  caught, the available channels were printed, and a partial result with only the found datastreams was returned, and
  MNE `pick` selectors loaded only the *first* matching channel under the requested key (e.g. channel types such as
  `"eeg"`, `"data"`/`"all"`, or integer positions such as `0`). Now, a requested datastream that matches no channel
  name raises instead of silently giving fewer datastreams, a substring loads all matching channels under their
  channel names, an empty `datastreams` list raises `ValueError` (pass `None` to load all), and non-string entries
  raise `ValueError`. Values of loaded channels are unchanged.

- `biopsykit.utils.data_processing`, `biopsykit.protocols`: one boundary convention for all subphase splitting, so that
  every sample belongs to exactly one subphase (#131). Subphases are half-open `(start, end]` relative to the origin
  (first timestamp for datetime, 0 for numeric times), and a subphase starting at 0 is closed at its start (the sample
  at `t = 0` belongs to the first subphase). A boundary sample belongs only to the *earlier* subphase; an open-ended last
  subphase (duration 0) still lasts until (and includes) the last valid time. The rule applies to
  `split_dict_into_subphases`, `split_dataframe_into_subphases`, `BaseProtocol.compute_hr_results` /
  `compute_hr_ensemble` / HR and HRV above baseline, and `compute_hrv_results` (R-peaks, `r_peak_time`), for fixed
  durations, open-ended and `(start, end)` tuple subphases (per tuple; gaps belong to no subphase, overlaps to both).
  Before, `DatetimeIndex` data and R-peaks were inclusive at both ends and counted a sample exactly on a boundary in
  both adjacent subphases. Results change only where a sample lies exactly on a boundary of datetime HR data or
  R-peaks (e.g., 1 Hz datetime data on a grid including the boundary seconds, R-peaks at integer boundary times);
  numeric data (e.g. the default `resample_sec=True` path with index `1..N`) are unchanged. On the example data
  (per-beat HR and R-peaks of Vp01/Vp02, MIST HR) no sample lies on a boundary, so results are unchanged. For
  `get_hr_subject_data_dict_example()` (Vp01/Vp02, phases Preparation, Talk, Math) resampled to 1 Hz and placed on a
  datetime grid starting at 0 s, with subphases `{"Start": 20, "Middle": 30, "End": 10}`, 12 duplicated boundary
  samples (2 per phase, 6 phases) are removed (377 to 365 samples), 12 of 18 subphase means change (the "Start"
  means do not), and the largest change is -1.003 bpm (Vp01 Math End, 91.193 to 90.190). Subphase plot spans and
  markers (`hr_ensemble_plot`) are unchanged. Missing-time and validation rules are unchanged.

- `biopsykit.utils.data_processing`: `split_dict_into_subphases` and `get_subphase_durations` no longer interpret
  subphase boundaries as row positions (#129). Data without time information (neither `DatetimeIndex` nor numeric index
  named `time`/`time_s`/`time_sec`/`seconds`/`sec`/`t`) now raise a `ValueError` instead of being sliced by rows.
  Unnamed or differently named numeric indices (incl. `RangeIndex`) are rejected because they cannot be told apart from
  row positions; pass the times via the new `time_column` of `split_dataframe_into_subphases`. `get_subphase_durations` takes an
  optional `time_column`, never returns row counts, and raises a `ValueError` for an open-ended last subphase (duration 0) if
  `data` has no time information. Subphases are split half-open `(start, end]` relative to the origin (see the
  boundary convention entry above, #131), reproducing the former row-based results for 1 Hz data with index `1..N`
  (as returned by `resample_sec`); for a zero-based 1 Hz index `0..N-1`, old `iloc[a:b]` was `[a, b)`, so results
  differ by one row at the boundaries (e.g., HR `[70, 80, 90, 100]` at `0..3 s` with `{"A": 2, "B": 0}`: A/B were
  75/95 bpm, now 80/100 bpm). Infinite and non-increasing
  times raise a `ValueError` in the splitting and in `get_subphase_durations` alike; the end of an open-ended last
  subphase is never before its start, and `hr_ensemble_plot` uses seconds instead of row counts for all markers. Its x-axis is validated (finite, strictly
  increasing) and `DatetimeIndex` data (any resolution: ns, us, ms, s; also in `hr_ensemble_plot_df`) are drawn as elapsed seconds since the
  first timestamp; explicitly named
  non-time indices (e.g. `sample`, `time_ms`) raise a `ValueError`, unnamed numeric indices stay accepted as seconds.
- `biopsykit.utils.exceptions`: `EcgProcessingError` now derives from `ValueError` instead of `Exception`. Existing
  `except EcgProcessingError` handlers keep working, but handlers catching `ValueError` around ECG processing now
  also catch it.
- `biopsykit.signals.ecg`, `biopsykit.protocols`, `biopsykit.utils.exceptions`: uniform error contract for the ECG
  processing steps (#123, #100). Every invalid-input error is a `ValueError`; the class depends on the cause and
  is documented in the "Raises" section of each step:
  wrong type or schema (not a dataframe, missing or non-numeric columns, duplicate index) raises `ValidationError`;
  an invalid parameter value (`method`, `hrv_types`, thresholds, `imputation_type`, `handle_missing_events`) raises
  `ValueError` before any processing; an invalid sampling rate raises `EcgProcessingError` in every step that takes
  one (now also `HrvExtraction`, `RPeakOutlierCorrectionHrvLipponen2019`, all outlier detectors, and
  `RPeakExtractionNeurokit`); a signal shorter than the minimum of a step raises `InsufficientSignalDurationError`;
  too few R-peaks raise `InsufficientRPeaksError` (also for an R-peak extraction that finds at most 3 R-peaks);
  an unexpected NeuroKit failure on valid input raises `EcgProcessingError` with the cause chained, and is never
  swallowed. Behavior changes:
  `ValidationError` now derives from `ValueError` instead of `Exception` (`except ValueError` handlers around code that
  validates data now also catch it; all `except ValueError` sites in BioPsyKit were checked and none wraps BioPsyKit
  validation code). `InsufficientRPeaksError` is added to `biopsykit.utils.exceptions.__all__`.
  `RPeakExtractionNeurokit` validates `method` (new `SUPPORTED_METHODS`) and `sampling_rate_hz` up front, independent
  of `handle_missing_events` (an invalid `method` was swallowed under `"warn"`/`"ignore"`, #123); it needs at least
  `MIN_DURATION_S = 1` s of signal (before: a raw NeuroKit `TypeError` for about 0.5 s or less, and an error for every
  signal below about 4 s, see below). With `handle_missing_events`: a too short or empty signal raises
  `InsufficientSignalDurationError` (before: `EcgProcessingError`) or, for `"warn"`/`"ignore"`, returns an empty typed
  result; a signal of only missing values, or at most 3 detected R-peaks, raises `InsufficientRPeaksError` (before:
  `EcgProcessingError`, a superclass, so existing handlers keep working). If only the NeuroKit signal quality
  estimation fails (signals below about 4 s), the detected R-peaks are kept with `r_peak_quality` and `ecg_quality`
  set to NaN and a warning (before: an error, or empty results under `"warn"`/`"ignore"`); a failing peak detection
  raises `EcgProcessingError` in every mode (before: empty results under `"warn"`/`"ignore"`). Signals with some
  missing samples warn with the number of missing samples; the detection itself is unchanged.
  `RPeakOutlierDetectionQuality` no longer yields missing values for beats without quality: such beats are not outliers
  and one warning names how many were skipped. `RPeakOutlierDetectionCorrelation` raises
  `InsufficientSignalDurationError` for an ECG shorter than 4 s (before: a raw NeuroKit `ValueError`), so
  `EcgProcessingPipeline` with the default correlation detector needs at least 4 s of ECG.
  `HrvExtraction` raises `ValueError` instead of `TypeError` for an invalid `hrv_types` and returns NaN for all HRV
  parameters (one row) if `r_peak_sample` contains missing values (before: NeuroKit dropped the missing R-peaks
  silently); infinite or non-increasing samples raise `ValueError`. `EcgProcessingPipeline.run` raises
  `ValidationError` for an ECG that is not a dataframe (before: a raw `TypeError`) and `InsufficientSignalDurationError`
  instead of `EcgProcessingError` for an empty ECG (`"raise"`); too few R-peaks raise `InsufficientRPeaksError` with
  `handle_missing_events="raise"`. With `"warn"` or `"ignore"` the pipeline returns instead of raising (`"warn"` emits a
  warning, `"ignore"` is silent): if the detection yields too few R-peaks, `rpeaks_`/`rpeaks_hrv_` are empty typed
  frames, `rpeaks_raw_` keeps the detected R-peaks and HRV is NaN; if only the HRV steps lack R-peaks, detected and
  corrected R-peaks and the outlier mask are kept and only HRV is NaN. The extractor's quality-failure and
  partly-missing-sample warnings are suppressed with `"ignore"`. All step parameters of the
  pipeline are validated before any processing in every mode (before: invalid `quality_threshold`, `imputation_type`,
  `hrv_types` were ignored under `"warn"`/`"ignore"` when no R-peaks were found), and every invalid parameter,
  including a wrong Python type, raises `ValueError` (before: `TypeError`/`AttributeError`, e.g. for
  `outlier_detection_algo=[]`, `detectors=[("x", 1)]`, `imputation_params=42`, `hr_thresholds=None`, non-numeric
  thresholds; NaN/inf thresholds are invalid, also `rr_diff_statistics_threshold=nan`). Data of a wrong type or
  schema raises `ValidationError`: string or non-numeric ECG values, MultiIndex columns, outlier masks that are not
  boolean or contain missing values, outlier times missing from the ECG index, and a chain called without an ECG
  dataframe or with an empty frame (required columns are checked before the R-peak count). Infinite ECG values raise
  `ValueError` (before: an empty result). `RPeakExtractionNeurokit` has per-method minimum durations
  (`METHOD_MIN_DURATION_S`: `manikandan`/`manikandan2012` 3 s, `khamis`/`khamis2016`/`unsw` 4 s; default 1 s) that
  follow the duration policy (`InsufficientSignalDurationError` or empty results) instead of an `EcgProcessingError`,
  and counts distinct R-peak positions (a flat signal with `method="rodrigues"` returned 39 duplicate positions; at most
  3 distinct positions are `InsufficientRPeaksError`, non-increasing or duplicate positions with enough distinct
  peaks are an `EcgProcessingError`). Remaining NeuroKit calls (HRV extraction, correlation segmentation, Lipponen
  correction, interpolations) raise `EcgProcessingError` with the cause chained; constant RR intervals make the
  nonlinear HRV fail in NeuroKit and raise `EcgProcessingError` for any number of R-peaks.
  `RPeakOutlierDetectionCorrelation` checks `ceil(4 * sampling_rate_hz)` samples (before: `int(fs) * 4`, which is shorter
  than 4 s at a non-integer rate).
  The pipeline checks every step's class (`ValueError` for a missing step such as `r_peak_algo=None`, or an algorithm of
  another step such as a `HrvExtraction` as `outlier_correction_algo`) before cloning or running anything; one shared
  numeric validator covers all thresholds (`ValueError` for timedelta/datetime values, bools, NaN/inf, numbers too large
  for a float, and wrong types), and `handle_missing_events` is validated for any object (`pd.NA`, `None`, lists).
  The step check compares the signature of the action method with the keyword arguments the pipeline passes
  (`extract(ecg, sampling_rate_hz)`, `detect_outlier(ecg, rpeaks, sampling_rate_hz)`, ...), also in
  `compute_hrv_from_rpeaks`, `correct_rpeaks_for_hrv` and `resolve_hrv_algos` (via `inspect.signature(...).bind`, so required
  positional-only parameters are rejected too), and for every detector inside an `RPeakOutlierDetectionChain`, including
  nested chains: an incompatible algorithm such as
  `QPeakExtractionVanLien2013` as `r_peak_algo` or `hrv_extraction_algo` is a `ValueError` before any processing
  (before: a raw `TypeError` during the run, or silently accepted when no R-peaks were found); compatible custom
  algorithms (e.g., an extractor that only sets `points_`) keep working. `imputation_params["window_size"]` rejects
  `timedelta64`/`datetime64` values, which passed the integer check.
  `HrvExtraction` parameters and algorithm types are validated before the Lipponen correction runs in
  `compute_hrv_results` and `compute_hrv_from_rpeaks`. One shared ECG validator (dataframe, exactly one non-MultiIndex
  numeric non-boolean column `ecg`, NaN allowed) is applied at the pipeline input (before preprocessing), in
  `RPeakExtractionNeurokit`, `RPeakOutlierDetectionCorrelation`, `RPeakOutlierDetectionChain` and
  `RPeakOutlierCorrection`: `ValidationError` for strings, dicts, booleans, complex values and MultiIndex columns,
  `ValueError` for infinite values (before: `TypeError`, `IndexError`, `AttributeError`, or silent acceptance); a
  duplicate `r_peak_time` column in `RPeakOutlierCorrection` is a `ValidationError`. `RPeakExtractionNeurokit` derives
  `r_peak_time` from the detected positions and raises `EcgProcessingError` if NeuroKit's indicator array does not mark
  exactly these positions (before: shifted or all-zero indicators gave wrong or fabricated times); R-peaks of the example
  ECGs are unchanged. `RPeakOutlierDetectionQuality` has a new parameter `handle_missing_events` (default `"warn"`,
  unchanged behavior); the pipeline forwards its policy, so `"ignore"` is silent.
  A phase without any R-peak in `compute_hrv_results` now also warns.
  `BaseProtocol.compute_hrv_results` and `compute_hrv_from_rpeaks` return a NaN row and a warning naming subject and
  phase (and subphase) for a phase with too few R-peaks instead of aborting the whole run with
  `InsufficientRPeaksError`; all other phases are unchanged. R-peaks, `ecg_processed_`, outlier results and HRV of
  normal-length recordings are unchanged (`get_ecg_example()` and `get_ecg_example_02()`, bit-for-bit).
- `biopsykit.questionnaires.sssq`: Default to the English three-factor SSSQ. For the German six-factor SSSQ-G,
  call `sssq(data, language="german")` or `sssq_g(data)`. German score columns now use the `SSSQ_G_` prefix.
  The German Worry subscale now includes item 23, which changes its calculated scores.
- `biopsykit.signals.imu.static_moment_detection.find_static_moments`: Interval ends are now exclusive, matching slices
  `[start:end]`. Convert saved outputs from earlier versions by adding one to their `end` column.
- `HeartbeatSegmentationNeurokit`: Fixed-length heartbeat ends are now exclusive, and padded, incomplete segments
  are discarded. Convert saved fixed-length outputs by adding one to `end_sample` and removing intervals outside
  the recording. Existing variable-length heartbeat ends and boolean-mask interval outputs are already exclusive;
  do not increment those ends or newly generated outputs. Remove compensating `end + 1` operations in consumers.
- `biopsykit.signals.imu.feature_extraction.static_moments`: `static_moment_duration` and `compute_features` now
  require the keyword argument `sampling_rate_hz`. Durations measure sample coverage `(end - start) / sampling_rate_hz`;
  datetime spacing must agree with that sampling rate. This changes duration statistics and the 60-second subset.
- `mean_orientation`: Output rows retain the input interval index, or use `interval_id` for array inputs,
  instead of using interval length as the index.
- `EcgProcessingPipeline`: Replace `outlier_detection_algos` with `outlier_detection_algo`. Pass one detector, a
  `RPeakOutlierDetectionChain` of named detectors, or `None`. ([#66](https://github.com/mad-lab-fau/BioPsyKit/pull/66))
- `EcgProcessingPipeline`: Read the final annotated ECG from `ecg_processed_`. `ecg_clean_` now contains preprocessing
  output, and `rpeaks_hrv_` exposes the peaks used for HRV. Failed runs clear prior results.
  ([#67](https://github.com/mad-lab-fau/BioPsyKit/pull/67))
- `biopsykit.signals.ecg`: Added the public structural `EcgDatapoint` protocol (`ecg`, `sampling_rate_hz`).
  `EcgProcessingPipeline.run` previously used the first present attribute in the order `fs`, `sampling_rate`,
  `sampling_rate_hz`, `sampling_rate_ecg`. It now checks `sampling_rate_hz`, `sampling_rate_hz_ecg` (BIOPAC/Fibion),
  `sampling_rate_ecg`, `fs`, `sampling_rate` in that order, skipping missing and `None` values and ignoring other
  stream rates. All supplied aliases must agree and contain real numbers representable as finite positive floats
  (excluding booleans, dates and durations). Missing, invalid or conflicting ECG rates raise `EcgProcessingError`
  before preprocessing. Remove or reconcile conflicting attributes and prefer `sampling_rate_hz` for ECG recordings.
- `compute_sleep_endpoints()` supports variable epoch lengths and reports durations in minutes. Bed intervals and
  bouts now have exclusive ends. Add one epoch to legacy inclusive bed ends. `total_sleep_duration` spans first to
  last sleep, and sleep efficiency uses time in bed.
  ([#64](https://github.com/mad-lab-fau/BioPsyKit/pull/64))
- For non-integer rate ratios, `downsample()` processes each channel along time axis 0 on the requested sampling
  grid. Rates must be finite and positive, and the output rate must not exceed the input rate.
- `biopsykit.io.psg`: EDF header clocks and naive starts are interpreted as local times in the recording timezone
  and converted to UTC. Ordinary EDF/EDF+ recordings retain their previous UTC and local datetime instants.
  Genuinely timezone-aware inputs (including RawArray with a UTC measurement date) now yield corrected timestamps.
  For EDF recordings, the Raw object's `info["meas_date"]` returned by `load_data_raw()` and `start_time_datetime`
  now represent the corrected UTC instant. Ambiguous or nonexistent local EDF header clocks raise a `ValueError`.
  Raw datetime indices change from timezone-naive to UTC-aware, and Unix timestamps from `int64` to `float64` with
  subsecond resolution. Numeric sample indices are scaled by sampling rate. For datetime indices, elapsed time
  requires a valid recording start or first timestamp; without either, the elapsed-time origin is undefined and the
  input is invalid (`ValueError`), while missing time points elsewhere propagate as NaN for those samples only.
  Epoch membership uses exact half-open 30-second intervals
  from recording start; the first epoch could previously be longer (e.g., 32 seconds at 4 Hz).
  Explicitly supplied mixed channel rates are rejected. MNE discards EDF start subseconds and resamples EDF channels
  to a common rate. Timestamp-aligned analyses and epoch aggregations computed with earlier versions may need
  recomputation.
- `biopsykit.signals.ecg`: Too few R-peaks are invalid input. Outlier detectors, `RPeakOutlierDetectionChain`,
  `RPeakOutlierCorrection`, `RPeakOutlierCorrectionHrvLipponen2019`, `HrvExtraction`, and `EcgProcessingPipeline`
  now raise `InsufficientRPeaksError` (`"<Component> requires at least <N> R-peaks, got <M>."`) before computing,
  instead of failing with `IndexError`, `ZeroDivisionError`, or NeuroKit errors. Minimum R-peaks: Berntson,
  physiological, quality, RR-statistics, RR-difference detectors and Lipponen correction 2; correlation detector 4;
  `RPeakOutlierCorrection` 3; `HrvExtraction` 2 (time), 4 (frequency, nonlinear); a chain the maximum of its
  detectors; the pipeline the maximum of its configured steps (4 for the default pipeline). The pipeline checks
  right after R-peak extraction; steps that run later (e.g., correction or HRV after outlier removal) raise the same
  error (`RPeakOutlierCorrection` appends "(after outlier removal)" to the count) if too few peaks remain. No
  partial results are published. Inputs with enough R-peaks are unchanged.
  `RPeakExtractionNeurokit` still returns typed empty results.
- **Breaking** `biopsykit.signals.ecg.EcgProcessor`: Deprecated (the class since 0.13.1, the public
  methods since 0.15.0). Creating an instance and calling its public methods (`ecg_process`, `outlier_corrections`, `outlier_params_default`, `correct_outlier`,
  `correct_rpeaks`, `hrv_process`, `hrv_batch_process`, `ecg_estimate_rsp`, `rsa_process`) now emits a
  `FutureWarning` since 0.15.0 (previously a `DeprecationWarning` on construction only) attributed to the calling code.
  Migration: use `EcgProcessingPipeline`, `RPeakExtractionNeurokit`, the `outlier_correction` algorithms, and
  `HrvExtraction`. No internal code calls `EcgProcessor` anymore.
- **Breaking** `biopsykit.protocols.BaseProtocol.compute_hrv_results`: Computes HRV from the new R-peak schema
  with `RPeakOutlierCorrectionHrvLipponen2019` and `HrvExtraction`, like `EcgProcessingPipeline`. `rpeak_data`
  (`add_hr_data`) must contain the columns `r_peak_sample` (was `R_Peak_Idx`) and `rr_interval_ms` (was
  `RR_Interval`, in seconds); `rpeaks_` of `EcgProcessingPipeline` can be passed as is. The parameter `hrv_params`
  is removed; all parameters after `dict_levels` are keyword-only. New required `sampling_rate_hz` (previously
  hidden default 256 Hz). Replace `hrv_params={"hrv_types": ...}` by `hrv_extraction_algo=HrvExtraction(hrv_types=...)`
  and `hrv_params={"correct_rpeaks": False}` by `hrv_r_peak_correction_algo=None`. The default HRV types change
  from time + nonlinear to time + frequency and the result gains `HRV_MeanHR`. Time-domain columns are unchanged,
  nonlinear columns (their number depends on the recording length) now need `HrvExtraction("all")`, and
  `HRV_MeanHR` plus the frequency-domain columns are added. Without R-peak correction the new and the old computation agree to numerical
  precision for identical R-peaks;
  with correction they differ slightly because of the rounding fix of `RPeakOutlierCorrectionHrvLipponen2019` (see
  Bugfixes).
  Phases (or subphases) with empty R-peaks or missing values give NaN in all columns of the configured HRV types;
  non-empty phases with too few R-peaks raise `InsufficientRPeaksError`; non-positive RR intervals, complex or
  infinite values, and non-increasing samples raise `ValueError`. Splitting into subphases uses the datetime column
  `r_peak_time` (half-open `(start, end]`, see the boundary convention entry above, #131; a last subphase of duration 0 lasts until the last R-peak; a missing time
  makes the neighboring subphases NaN, a missing time of the first R-peak (the origin of the subphase times) makes all
  subphases of that recording NaN; non-increasing times raise `ValueError`).
- **Breaking** `biopsykit.signals.ecg.plotting`: `hrv_plot`, `rr_distribution_plot`, `hrv_poincare_plot`, and
  `hrv_frequency_plot` take R-peaks in the new schema (`r_peak_sample`; `hrv_plot` also `rr_interval_ms`) and the
  required `sampling_rate_hz` (was `sampling_rate`, default 256). `hrv_plot` no longer accepts `ecg_processor`,
  `key`, and `ecg_signal`; it has the new parameter `hrv_r_peak_correction_algo`. Replace
  `hrv_plot(ecg_processor=ep, key=k)` by `hrv_plot(rpeaks, sampling_rate_hz)`. Invalid or missing R-peak values
  raise `ValueError`, too few R-peaks `InsufficientRPeaksError`.
- **Breaking** Heart rate schema: The heart rate column `Heart_Rate` was renamed to `heart_rate_bpm` (beats per
  minute), like in `EcgProcessingPipeline.rpeaks_` and `CFT`. The time-based index (`time`) of heart rate data is
  unchanged. Stored heart rate data keep their values: HR results, `hr_ensemble`, `mean_per_subject` and
  above-baseline results computed from the stored example data are numerically identical to the previous version
  (only the column name changes). Re-processing the raw ECG with `EcgProcessingPipeline` (as the example notebooks
  now do instead of `EcgProcessor`) is not value-preserving: the beat sets differ (e.g., 875 vs. 874 R-peaks for one
  recording) and so do the heart rates (e.g., Baseline mean heart rate +0.37 bpm for Vp01 and +0.89 bpm for Vp02).
  Ambiguous frames containing both `Heart_Rate` and `heart_rate_bpm` are rejected consistently by the validators,
  writers, loaders (within one sheet; separate legacy and migrated sheets of one file still load) and converters.

  | Module | Old | New |
  | --- | --- | --- |
  | `biopsykit.utils.dtypes` | `HeartRateDataFrame` / `HeartRatePhaseDict` / `HeartRateSubjectDataDict` with column `Heart_Rate` | column `heart_rate_bpm` (`HEART_RATE_DATAFRAME_COLUMNS == ["heart_rate_bpm"]`) |
  | `biopsykit.utils.dtypes` | `is_heart_rate_dataframe`, `is_hr_phase_dict`, `is_hr_subject_data_dict` accept `Heart_Rate` | raise `ValidationError` for `Heart_Rate` with a migration message |
  | `biopsykit.io.ecg` | `write_hr_phase_dict`, `write_hr_phase_dict_csv` write `Heart_Rate` | write `heart_rate_bpm` (legacy or ambiguous data is rejected by the format check) |
  | `biopsykit.io.ecg` | loaders read `Heart_Rate` files | `load_hr_phase_dict`, `load_hr_phase_dict_folder`, `load_hr_phase_dict_csv` rename `Heart_Rate` to `heart_rate_bpm` while loading and emit a `FutureWarning` (once per call); the legacy support will be removed in a future version |
  | `biopsykit.protocols.BaseProtocol` | `hr_results` (`compute_hr_results` with `mean_per_subject`) and `hr_above_baseline_results` have the column `Heart_Rate` | column `heart_rate_bpm` (`hr_ensemble` has one column per subject and is unchanged) |
  | `biopsykit.protocols.BaseProtocol.add_hr_data` | accepts `Heart_Rate` data | rejects `Heart_Rate` data (`ValidationError`); convert it with `legacy_convert_hr_data` |
  | `biopsykit.signals.ecg.plotting` | `hr_plot`, `hr_distribution_plot` read the column `Heart_Rate` (`hr_distribution_plot` plotted all columns) | read the column `heart_rate_bpm` (only this column is plotted); `Heart_Rate` or ambiguous data and frames without any value raise `ValueError`. Partially missing values give gaps, nan-aware statistics, and the number of missing values is shown (legend label of `hr_plot`, `n = X of Y` in `hr_distribution_plot`). `hr_plot` no longer reads the column `R_Peak_Outlier`, pass the outlier times via `outlier` |
  | `biopsykit.signals.ecg.plotting.ecg_plot` | `ecg_plot(ecg_processor, key)` or `ecg_plot(ecg_signal=..., heart_rate=..., sampling_rate=256)` with `ECG_Clean`, `ECG_Quality`, `ECG_R_Peaks`, `R_Peak_Outlier` | `ecg_plot(ecg_processed, rpeaks, sampling_rate_hz)` with `ecg_processed_` (columns `ecg`, `ecg_quality`, `r_peak_indicator`, `r_peak_outlier`) and `rpeaks_` (`r_peak_sample`, `heart_rate_bpm`) of `EcgProcessingPipeline`. The ECG panel marks the original detections and outliers (signal-level indicators), the heart rate panel the corrected peaks. Fractional, out-of-bounds, or missing R-peak positions raise `ValueError`. `ecg_processor`, `key`, `ecg_signal`, `heart_rate`, `sampling_rate` raise a `TypeError` with a migration message |
  | `biopsykit.signals.ecg.plotting.individual_beats_plot` | `individual_beats_plot(ecg_signal, rpeaks, sampling_rate=256)` with `ECG_Clean` | `individual_beats_plot(ecg_processed, rpeaks, sampling_rate_hz)` with `ecg_processed_` (column `ecg`) and `rpeaks_` (or the R-peak samples); legacy arguments and columns raise a `TypeError` |
  | `biopsykit.example_data` | `get_hr_subject_data_dict_example`, `get_hr_subject_data_dict_tuple_example`, `get_mist_hr_example` return `Heart_Rate` | return `heart_rate_bpm` (the example files are converted while loading; they are not modified) |

  `ecg_plot` and `individual_beats_plot` raise `ValueError` for missing values in the used columns (`ecg`,
  `ecg_quality`, `r_peak_sample`); they are not dropped silently. `CFT.cft_plot` uses `hr_plot` and therefore shows
  partially missing heart rates as gaps.

  The deprecated `EcgProcessor` keeps its legacy outputs, including the `Heart_Rate` column of failed phases.

  Migration: convert in-memory legacy data with `biopsykit.utils.legacy_helper.legacy_convert_hr_data` (dataframes and
  nested dicts, e.g., `EcgProcessor.heart_rate`), legacy R-peaks with `legacy_convert_rpeak_data` (`R_Peak_Idx` to
  `r_peak_sample`, `RR_Interval` in seconds to `rr_interval_ms` in milliseconds, the time index to the column
  `r_peak_time`, `Heart_Rate` to `heart_rate_bpm`; fractional `R_Peak_Idx` values of imputed peaks are rounded to the
  nearest sample, ties to even; rounding collisions, missing samples and ambiguous legacy/new column pairs raise
  `ValueError`; a missing RR interval stays NaN; other columns are preserved; numeric indices are kept and not
  interpreted as times), and legacy files with `legacy_convert_hr_phase_dict`. Rounding can change uncorrected HRV
  slightly (max. |Δ| 0.0048 ms SDNN, 0.091 ms RMSSD, 0.00015 HF; `HRV_MeanNN` and `HRV_MeanHR` unchanged); with the
  default Lipponen correction the results are identical. Timestamps and imputed peak positions of legacy data can
  disagree by about 2 s. Outputs of the deprecated `EcgProcessor`
  (`ecg_result`, `heart_rate`, `rpeaks`) cannot be passed to `ecg_plot`, `individual_beats_plot`, `Protocol.add_hr_data`
  and `compute_hrv_results` anymore without these conversions (and `ecg_result` has no conversion); use
  `EcgProcessingPipeline` instead.
- `biopsykit.signals.ecg.preprocessing`: `EcgPreprocessingNeurokit.clean` requires a minimum duration and sampling rate
  per method (`neurokit`: 0.5 s and 50 Hz, `biosppy`: 5 s and 100 Hz; #100, #127). Shorter signals raise
  `InsufficientSignalDurationError`, and invalid or too-low sampling rates raise `EcgProcessingError` (both are
  `ValueError`s). Some inputs that NeuroKit could filter before now raise, e.g., `neurokit` at 45 Hz, `biosppy` at
  95 Hz, or `biosppy` with 4.8 s at 100 Hz. All-NaN input of any length gives all-NaN output. Results for inputs that
  meet the minimums are unchanged.
- `biopsykit.saliva`: Sample IDs and sample times are matched by identity (#114).
  - `get_saliva_column_suggestions` matches each run of digits with one `(\d+)` group instead of one `(\d)` group per
    digit (e.g., `^scort(\d+)$` instead of `^scort(\d)$`) and escapes other regex characters (`^cort\.(\d+)$`).
    `extract_saliva_columns` raises a `ValueError` that names the candidate patterns for ambiguous column names, and a
    `ValueError` instead of an `IndexError` if no saliva column is found.
  - `auc` and `slope` match sample times given as pandas `Series` or `DataFrame` by label instead of by position: a
    `Series` indexed by sample label (shared times), a long-format `Series` (or one-column `DataFrame`) with
    participant and `sample` index levels (e.g., from `saliva.utils.sample_times_datetime_to_minute`), or a wide
    `DataFrame` with one row per participant and one column per sample, whose index levels are participant index
    levels of `data`. Every used sample and participant needs an entry (otherwise a `ValueError` names the missing
    labels), duplicate labels raise a `ValueError`, additional labels are ignored, and missing times give NaN. Inputs
    that worked by position before now raise a `ValueError`, e.g., a `Series` without sample labels (default
    `RangeIndex`) or a one-row `DataFrame` with an unnamed index; pass `.to_numpy()` (or a list) to match by position.
  - Lists and arrays stay positional, with columns in *sample order*: by default, string sample labels are sorted
    with numbers compared by value (`S2` before `S10`), categorical labels keep their category order, and other labels
    (e.g., integers) are sorted by value (before: the stored level order); the new `order` parameter sets any other
    order. `slope(sample_idx=...)` refers to this order.
    The order only differs from before for string labels with numbers of different width (e.g., `S1`, ..., `S10`) and
    for unsorted non-string levels; labels such as `0`, ..., `6` or `S0`, ..., `S9` keep their order.
  - With `remove_s0=True`, the time of the removed sample is dropped by label. Data without an `S0`/`0` sample no
    longer drop their first sample time (before, the remaining times were shifted, e.g., `auc_g` 180 instead of 140
    for cortisol `[1, 3, 5]` at `[-10, 0, 30]`).
  - Duplicate samples in `data` raise a `ValueError` that names them, and `slope` unstacks the `sample` index level
    (before: the last index level).
- `biopsykit.signals.ecg`: Missing ECG samples (NaN gaps) stay missing through the whole ECG pipeline instead of being
  filled silently. Results change only for ECG signals with missing values; signals without missing values give
  identical results.
  - `EcgPreprocessingNeurokit.clean` fills gaps only for filtering (forward fill, as NeuroKit did) and sets the
    filtered values at the missing samples back to NaN. All other samples are unchanged.
  - `RPeakExtractionNeurokit.extract` detects R-peaks on a gap-filled copy. NeuroKit itself detects no R-peak after the
    first NaN sample: with the cleaned 60 s of `get_ecg_example()` and NaN from 20.0 to 23.0 s it found 26 instead of
    85 R-peaks, all before the gap. R-peaks in gaps are discarded; `rr_interval_ms` and `heart_rate_bpm` of an R-peak
    whose interval to the next R-peak spans missing samples are NaN, and `ecg_quality` and the interpolated heart rate
    of `ecg_processed_` are NaN at missing samples. A false R-peak can be detected shortly after a gap (as before);
    the outlier detection handles it like any other.
  - `RPeakOutlierCorrection` imputes only outliers; missing `rr_interval_ms` (gaps) stay missing, and the heart rate of
    `ecg_processed_` is NaN at missing ECG samples.
  - `RPeakOutlierCorrectionHrvLipponen2019` corrects the R-peaks before and after each gap as separate segments and
    now also returns the column `rr_interval_ms` (NaN for the last R-peak and for intervals that span a gap). Before,
    a missing `rr_interval_ms` raised a `ValueError`.
  - `HrvExtraction` excludes RR intervals that span gaps (missing `rr_interval_ms`, except for the last R-peak) and,
    via NeuroKit, differences of successive RR intervals across gaps. Frequency-domain features interpolate the RR
    series across gaps. `compute_hrv_results` of `BaseProtocol` gives NaN only for missing `r_peak_sample`, no longer
    for missing `rr_interval_ms`.
  - `RPeakOutlierDetectionCorrelation` no longer fails on ECG data with missing values in a nullable dtype.

  Effect with `EcgProcessingPipeline.get_default_biopsykit_pipeline()` on the first 60 s of `get_ecg_example()` with
  NaN from 20.0 to 23.0 s: before, the gap was bridged by one RR interval of 3289 ms, and `HRV_MeanNN`, `HRV_SDNN`,
  `HRV_RMSSD` were 702.53, 49.45, 38.65 ms; now they are 699.57, 44.09, 35.36 ms (without the gap: 699.89, 42.28,
  33.79 ms). `ecg_clean_` and the heart rate in `ecg_processed_` are NaN for the 768 missing samples.
- `biopsykit.classification.model_selection`: `nested_cv_param_search` (and therefore `SklearnPipelinePermuter`)
  evaluates the outer folds with the scikit-learn scorers on the best estimator (#62). Before, the raw metric function
  was applied to the predicted labels with its default arguments. This changes the `test_<name>` scores of several
  scorers without an error in earlier versions: averaged scores (e.g., `f1_macro` returned the binary `f1` for binary
  targets), probability- or decision-based scores (e.g., `roc_auc` was computed from hard labels), and losses
  (`neg_*` scorers had the wrong sign). Example (`make_classification(150, flip_y=0.3, weights=[0.7],
  random_state=0)`, `LogisticRegression`, `StratifiedKFold(3, shuffle=True, random_state=1)` as outer CV,
  `random_state=1`): `f1_macro` of the first fold changes from 0.539 to 0.688 and `roc_auc` from 0.675 to 0.820;
  `accuracy` and `f1` are unchanged. Recompute affected results.

  The CV splitters are copied and keep their configured `random_state`, unless `random_state` is passed. Before,
  the `random_state` of the passed splitters was overwritten, with `None` if it was not specified, so shuffled splits
  were not reproducible. `scoring` also accepts dictionaries of scorers, callables, and `None` (key `test_score`).
  `refit=False` raises a `ValueError`, because the outer folds are evaluated with the refitted best estimator.
- `biopsykit.protocols.cft.CftFeatureExtraction`: The baseline is computed from the baseline interval of the recording
  (#61). Before, it was computed from the data already cut to the CFT interval, i.e., from exposure beats, so the
  baseline and all features relative to it were wrong for `duration_baseline_sec > 0`. Example: 60 s at 100 bpm
  followed by an exposure at 60 bpm (one beat per second, `duration_baseline_sec=60`) gave a baseline of 60 bpm and
  no CFT onset, now 100 bpm and an onset. Baseline and CFT intervals are half-open `[start, end)` (before, both ends
  were included), latencies and the time zero of the polynomial fit are relative to the configured CFT start instead
  of the first beat in the interval, `cft_start_idx` is the position of the first CFT beat in the recording, and
  `duration_recovery_sec` (before, without effect) extends the interval of the polynomial fit. Results without CFT
  onset keep their onset columns with NaN. Unusable intervals and polynomial fits with fewer than three distinct beat
  times raise a `FeatureComputationError`, invalid parameters a `ValueError`. The features to compute can be selected
  with the new constructor parameter `cft_parameter`.

### New Features

- `biopsykit.saliva`, `biopsykit.protocols`: Sample `order` is supported by all sample-order-dependent
  saliva features, mean/SE and saliva plots, including protocol data registration. `remove_first=True`
  excludes the first sample in that order. `remove_s0` is deprecated and continues to remove only labels 0,
  "0" and "S0" when present.

- `biopsykit.io.psg`: `PSGDataset.from_edf_file`, `load_data_folder`, `load_data`, and `load_data_raw` accept the
  keyword-only parameters `edf_clock_ambiguous` (`"raise"`, `"dst"`, `"standard"`) and `edf_clock_nonexistent`
  (`"raise"`, `"shift_forward"`, `"shift_backward"`) to resolve EDF header clocks that fall into a daylight saving
  transition. The default `"raise"` keeps the previous `ValueError`.
- `biopsykit.utils.exceptions`: New `InsufficientRPeaksError(EcgProcessingError, ValueError)` for R-peak consumers
  that receive too few R-peaks.
- `biopsykit.utils.exceptions`: New `InsufficientSignalDurationError(ValueError)`, a shared error for signals that are
  too short for a processing step (used by ECG and ICG preprocessing, see #100, #138).
- `biopsykit.utils.legacy_helper`: New `legacy_convert_hr_data` (legacy `Heart_Rate`/`ECG_Rate` dataframes and nested
  dicts to `heart_rate_bpm`) and `legacy_convert_rpeak_data` (legacy R-peak dataframes and nested dicts to the
  `RPeakResultDataFrame` format). `legacy_convert_hr_phase_dict` now writes `heart_rate_bpm`.
- `biopsykit.saliva`: `auc` and `slope` accept a keyword-only `order` parameter (similar to seaborn's `order`) that
  defines the order of the saliva samples (#114): a list of sample labels (e.g., `order=["pre", "post", "followup"]`),
  or the name of a column or index level of `data` whose values define the order (e.g., `order="time"`). List or array
  sample times and `slope(sample_idx=...)` follow this order, and sample times must increase in it. Use it for sample
  labels whose sorted order is not the order of collection (e.g., `pre`/`post`/`followup` or pseudonyms). `order`
  must contain every sample label of `data` and give the same order for every participant, otherwise a `ValueError` is
  raised. `order=None` (default) keeps the default sample order.
- `biopsykit.classification`: `SklearnPipelinePermuter.fit` and `fit_and_save_intermediate` accept a DataFrame `X`
  (and a Series or single-column DataFrame `y` with the identical index). The index labels of `X` (must be unique), its
  column names, and the number of samples are stored with the results of each pipeline combination
  (`param_searches`, also in pickles); the values are fitted as NumPy arrays, so results are unchanged.
  `predictions_as_df` and `predict_proba_from_estimator` match the rows of `data` to the fitted samples by these labels
  (any row order, additional samples are ignored, the output follows the row order of `data`) and the columns to the
  fitted features by name. Missing fitted labels, duplicated labels, a different number of index levels, or different
  feature columns raise a `ValueError` (#111).
- `biopsykit.classification`: `predictions_as_df` has a new optional parameter `label_col` (index level or column of
  `data`). If specified, the labels of the matched rows must equal the labels used for fitting, otherwise a
  `ValueError` is raised, as in `predict_proba_from_estimator`. This detects misordered `data` for pipelines fitted
  without sample labels. The default (`None`) skips the check (#111).

### Bugfixes
- `biopsykit.signals.ecg`: The actions of the statistical RR outlier detectors return `self` again, so calls can be
  chained as for all other tpcp algorithms (#57).
- `biopsykit.signals.ecg`: `HrvExtraction` no longer overwrites its parameter `hrv_types`, and `hrv_extraction_algo`
  stays unchanged after `extract` (#58).
- `biopsykit.io.saliva`, `biopsykit.io.biomarker`: The default `regex_str` of `load_saliva_plate` (and
  `biopsykit.example_data.get_saliva_example_plate_format`) is now `r"(Vp\d+) (S\d+)"` instead of `r"(Vp\d+) (S\d)"`,
  and the default of `load_biomarker_results` is `r"(VP\d+)-(T\w+)-(B\w+)"` instead of `r"(VP\d+)-(T\w)-(B\w)"`.
  Before, `"Vp01 S10"` was read as sample `S1`, so with 10 or more samples two samples got the same label (#114).
  Day/sample IDs with one character load as before (the example data and test files give identical DataFrames). The
  documented patterns now use `\d+` (e.g., `r"(Vp\d+) (T\d+) (S\d+)"`). If the extracted IDs of two rows are equal
  (e.g., with a custom single-digit `regex_str` or duplicate rows in the file), the plate loaders now raise a
  `ValueError` that lists the colliding sample identifiers. Before, such duplicates were loaded silently:
  `biopsykit.saliva.mean_se` merged both samples into one group, while `max_increase`, `auc`, and `standard_features`
  failed with a pandas reshape error.
- `biopsykit.saliva`: `standard_features` accepts data columns in `group_cols` for single and multiple
  analytes. With `keep_index=True`, aggregated rows are matched to original participant IDs by grouping keys
  (#136). Removing the first saliva sample retains participants with no remaining samples as NaN.
- `biopsykit.signals.icg`: `IcgPreprocessingBandpass.clean` casts integer input to float64 before filtering to
  prevent overflow in the reflected edge padding of `sosfiltfilt` (Butterworth and elliptic). Integers above
  2**53 in magnitude may lose precision. For example, with `np.arange(200, dtype=np.uint16)` at 100 Hz, the first
  Butterworth output changes from -15928.208 to -0.467 and the first elliptic output from -23508.343 to -2.998.
- `biopsykit.utils.array_handling.accumulate_array`: no longer appends an all-zero window when the input length is a
  multiple of the window size. Before, 10 samples accumulated from 10 Hz to 2 Hz gave 3 values instead of 2. Empty
  input now raises a `ValueError` instead of returning a single 0.

- `biopsykit.utils.data_processing`, `biopsykit.protocols`: Splitting into subphases (`split_dict_into_subphases`,
  `get_subphase_durations`, `BaseProtocol.compute_hr_results`, HR/HRV above baseline, `hr_ensemble_plot` subphase
  markers) is now time-based and shares one implementation with the R-peak splitter. The open-ended last subphase
  (duration 0) used the row count as seconds and dropped trailing samples for data with fewer rows than seconds (e.g.,
  one row per heartbeat); it now ends at the last valid timestamp. Missing times (NaT/NaN) empty the neighboring
  subphases and non-increasing times raise a `ValueError`; missing values (NaN) stay in their subphase (#129).

- `biopsykit.signals.ecg`: `RPeakOutlierCorrectionHrvLipponen2019` (and therefore `EcgProcessingPipeline` with HRV
  correction) rounds the R-peak positions rebuilt from the cumulative `rr_interval_ms` to the nearest sample instead of
  truncating them. Truncation moved peaks by one sample wherever floating-point error left the sum slightly below an
  integer, e.g., perfectly regular rhythms got RR intervals of N-1, N, and N+1 samples and a non-zero RMSSD/SDNN.
  Corrected R-peaks, and HRV parameters computed from them (including frequency-domain measures), change. The
  reconstruction step moves a peak by at most one sample, but NeuroKit's subsequent artifact classification can amplify
  this (e.g., a beat is classified differently and its final position moves by several samples). On the example ECG
  data, about 6-34 % of the corrected peaks of a phase move; the largest observed changes were 0.023 ms for
  `HRV_MeanNN`, 0.132 ms for `HRV_SDNN`, and 0.360 ms for `HRV_RMSSD`. Results saved with earlier versions need
  recomputation for exact agreement. The correction now raises a `ValueError` if reconstructed or corrected R-peak
  positions are not strictly increasing (e.g., two peaks fall on the same sample, or RR intervals are not positive)
  and if the first `r_peak_sample` or any used `rr_interval_ms` is missing or infinite (the unused last interval may be
  missing); previously this gave duplicate peaks or a pandas `IntCastingNaNError`.
  The legacy `EcgProcessor.correct_rpeaks` is unchanged.
- `biopsykit.io`: Folder loaders (`PSGDataset.load_data_folder`, `FibionDataset.from_folder`,
  `load_folder_nilspod`, `load_synced_session_nilspod`, `load_hr_phase_dict_folder`, `load_hr_phase_dict_csv`,
  `load_logs_all_subjects`, `load_log_one_subject`, `load_withings_sleep_analyzer_raw_folder`) and
  `biopsykit.utils.file_handling.get_subject_dirs` now ignore macOS AppleDouble files (names starting with `._`)
  instead of failing or trying to parse them.
- `biopsykit.plotting`: Align line-plot x positions, means, standard errors, and tick labels for explicit category
  orders, preaggregated data, and hue groups with missing categories, including nullable numeric measurements. Preserve
  default string and categorical ordering. Raise a descriptive `ValueError` for missing x or hue values before
  creating a figure, identifying the column and affected row count. Previously, missing numeric x values could cause
  Matplotlib's `'x' and 'y' must have the same size` error, and missing hue values were silently omitted. Missing
  measurement values remain allowed. Raise a descriptive error when no x categories are available. Match explicit
  numeric x and hue orders to the source floating-point precision while preserving labels, and reject distinct requested
  levels that collapse at that precision before creating a figure. Ignore unused categorical hue levels during grouping
  and reject explicit unobserved hue levels and temporal measurement dtypes (including temporal categorical data)
  with descriptive errors. Copy caller-provided statistics configuration before using it in boxplots.
- `biopsykit.classification.model_selection`: `nested_cv_param_search` no longer replaces unrelated `ValueError`s
  raised while fitting a fold with an empty `ValueError`. They propagate with their original type, message and
  traceback (e.g., `EcgProcessingError`), and exceptions without arguments no longer cause an `IndexError`. The two
  translated messages (regression with classification metrics, missing scoring metric) are unchanged.
- `biopsykit.classification`: `nested_cv_param_search` no longer silently drops the confusion matrix of an outer fold
  (#135). Before, every `ValueError` from `confusion_matrix` was caught, so that fold had no `conf_matrix` entry while
  all other per-fold lists had one, and reports could pair a confusion matrix with the wrong fold. Whether a confusion
  matrix is computed is now decided from the estimator type (`sklearn.base.is_regressor`) and the target type (binary
  or multiclass), not from the error message. For classification, `conf_matrix` has one entry per outer fold and
  errors propagate; an estimator that predicts continuous values for a label target raises a `ValueError` that points
  to `RegressorMixin`. For regressors and non-label targets (continuous, multi-output), `conf_matrix` stays an empty
  list as before, and the per-fold "Cannot compute confusion matrix for regression tasks." warning (emitted for
  integer regression targets) is removed. If the param grid swaps the final step so that the best estimators of the
  outer folds are a mix of classifiers and regressors, a `ValueError` is raised instead of returning fewer
  confusion matrices than folds. Classification results are unchanged.
- `biopsykit.signals.ecg.event_extraction`: `RPeakExtractionNeurokit.extract()` returns typed empty R-peak results
  and an ECG with zero peak indicators and missing quality and heart rate for peak detection or quality estimation
  `ValueError` failures, fewer than two input samples, or fewer than four detected peaks under
  `handle_missing_events="warn"`/`"ignore"`. The `"warn"` policy emits a warning;
  `"raise"` raises `EcgProcessingError` with the original cause. Previous results are cleared before each call.
  Downstream components raise `InsufficientRPeaksError` for such empty results.
- `biopsykit.signals.ecg.aggregation`: Heart-rate aggregation and resampling accept a grouping level as a string,
  list, or tuple consistently. Shortest-duration resampling preserves scalar subject IDs. Previously, IDs such as
  "1" and "11" could cause both subjects to be truncated to the duration of "1". Each subject now retains its own
  duration when grouping by subject alone, restoring previously discarded samples for affected inputs.
- `biopsykit.classification.model_selection.SklearnPipelinePermuter`: Evaluate all parameter grids in one inner CV
  search per pipeline combination, so they compete inside the inner CV and one `n_iter` budget applies per
  combination and outer fold (not per grid). Candidates are built in pipeline step and user list order, so the candidate
  order, and with an integer `random_state` the sampled parameters, no longer depend on Python's hash seed. Earlier
  versions depended on it, so seeded results may differ from previous runs. Estimators with their own unseeded
  randomness can still vary. Preserve caller configuration and limit cache cleanup to a temporary directory owned by the search.
- Questionnaire totals and subscale sums now return `NaN` when all contributing items are missing. Genuine zero
  scores and sums for partially answered scales retain their previous behavior.
- `biopsykit.io.fibion`: Fibion CSV loading works without the optional MNE backend. EDF loading imports it on demand
  and names the correct `biopsykit[mne]` extra if it is missing. EDF file and folder paths accept strings as documented.
- Align out-of-fold predictions by stored test positions and probability columns by the fitted model's class labels.
- `biopsykit.classification`: Out-of-fold predictions and probabilities of a pipeline fitted with a DataFrame `X` are
  matched to the rows of `data` by sample label (#111). Before, `predictions_as_df` and `predict_proba_from_estimator`
  matched rows by position only, so `data` in a different row order than during fitting silently gave the predictions
  and probabilities of other samples. CV scores and metrics are unchanged, and for `data` in the fitted row order the
  outputs are identical to before.
- Retain complete terminal variable-length heartbeats ending at the recording length. Q-peak assignment includes
  heartbeat starts and excludes ends; the SciPy Q-peak extractor returns the expected result column and handles
  candidates outside all heartbeats.
- `biopsykit.saliva.standard_features` and `biopsykit.saliva.mean_se`: A list of `saliva_type` values now respects
  `group_cols` (and `keep_index` for `standard_features`) like a single `saliva_type`. Before, the list form ignored them.
- `biopsykit.saliva.standard_features`: With `keep_index=True`, the aggregated rows are now matched to the original index by
  their grouping keys. Before, they were assigned by position, which could swap values between subjects when grouping
  reordered the rows. A non-one-to-one mapping raises `DataFrameTransformationError`.
- `biopsykit.saliva.auc`: A list of `saliva_type` values now forwards `compute_auc_post` to every analyte, so
  `*_auc_i_post` is no longer missing. `compute_auc_post=True` without any sample time >= 0 raises a `ValueError`
  instead of a cryptic `IndexError`. Infinite sample times raise a `ValueError` instead of silently giving infinite
  values. Missing sample times (NaN) give NaN for the affected features; before, a NaN sample was silently dropped
  from the post-stressor window, which gave 0.0 or a wrong `auc_i_post` (e.g. for times `[-10, 0, nan, 20]`). Shared
  sample times with a NaN in the `time` column are now recognized as shared, so `auc_i_post` is no longer silently dropped.
- `biopsykit.saliva.slope`: Infinite sample times raise a `ValueError`. Sample times must be strictly increasing
  among the non-missing times.
- `biopsykit.saliva`: Multi-digit sample IDs and shuffled sample-time labels no longer give wrong results (#114).
  `get_saliva_column_suggestions` returns one pattern for `cortisol1`, ..., `cortisol10` (before: two patterns, so
  `extract_saliva_columns` raised); digits in analyte names (`il6`, `IL-6`, ...) stay literal. `auc` and `slope` match
  pandas sample times by participant and sample label and sort sample labels with numbers compared by value (`S2`
  before `S10`). Before, string labels with numbers of different width were sorted lexicographically, so positional
  times were assigned to the wrong samples and a `time` column raised "must be increasing" (e.g., one subject with
  samples `S1`, ..., `S11`, times 0, 10, ..., 100, and cortisol `(t / 10) ** 2` gave `auc_g` 3530 instead of 3350).
  Per-participant times for a single sample (shape `(n_participants, 1)`) no longer raise. Results on
  `get_saliva_example()` (with and without a `time` column) and `get_saliva_example_plate_format()` are bit-identical.
- Estimate the final RR interval from observed peak spacings, excluding the placeholder zero. Values derived from
  the final beat or interpolated tail may change.
- Static-moment feature extraction clips intervals to its requested time window and returns zero counts and NaN
  statistics for empty inputs or subsets. Orientation means include every sample in each half-open interval.
- `biopsykit.classification.model_selection.SklearnPipelinePermuter`: `parameter_combination_id` now identifies the
  actual hyperparameters of a pipeline (int and float values and distinct closures are different candidates), not the
  row position within each outer fold. Randomized searches that draw different candidates per fold no longer mix
  parameters in `mean_pipeline_score_results()`. All raw draws stay in `pipeline_score_results()`, `.results` and the
  csv export (new column `draw_position`); repeated draws are averaged within each outer fold before the mean/std over
  folds, and the new column `("n_outer_folds", "count")` reports the distinct fold count.
  `best_hyperparameter_pipeline()` only considers candidates with a finite score in every outer fold of their pipeline
  (otherwise `ValueError`) and returns one averaged row per fold. `from_csv` re-identifies legacy exports from `params`
  (parsed without `eval`, with the `param_*` text only as a fallback for unparsable rows, which is rejected if
  different unparsed `params` share the same text) and makes the summaries raise a `ValueError` if the candidates are
  ambiguous (cached results without `draw_position` are rejected the same way). `merge_permuter_instances` keeps all
  raw draws and re-identifies the merged candidates (results of invalid merges lose `draw_position` and are rejected on
  reload; legacy fitted pickles are recomputed from their stored searches). Grid-search results are unchanged; means, ranking and best pipeline of randomized searches may change.
- `biopsykit.utils.array_handling`: `sanitize_input_series` returns the single column of a one-row DataFrame as a Series
  instead of a scalar, and raises a `ValueError` for DataFrames without exactly one column.
- `biopsykit.signals.ecg.preprocessing`, `biopsykit.signals.icg.preprocessing`: `EcgPreprocessingNeurokit.clean` and
  `IcgPreprocessingBandpass.clean` no longer raise an `AttributeError` for one-sample input (for the new ECG and ICG
  minimums, see Breaking changes). Results for sufficiently long signals are unchanged except for the ICG
  filtering changes described above.
- `biopsykit.io.ecg.load_hr_phase_dict_csv` and `biopsykit.utils.data_processing.mean_se_per_phase` no longer trigger
  pandas `FutureWarning`s (`to_datetime(errors="ignore")`, `agg([np.mean, ...])`). Results are unchanged.
- `biopsykit.signals.ecg`, `biopsykit.signals.icg`: Heartbeat IDs are preserved (#59).
  `RPeakOutlierDetectionRRDiffIntervalStatistics` returns the outliers with the index of the R-peaks. Before, the index
  was reset to `0, 1, ...`, so outliers were assigned to the wrong heartbeats for other IDs (e.g., 9 and 10 instead of
  109 and 110 for IDs starting at 100). `BPointExtractionForouzanfar2018` uses the previous row of the heartbeat table
  for the previous C-point instead of the ID minus one, so non-consecutive and non-integer IDs work. Duplicated
  heartbeat IDs (both algorithms) and different IDs in `heartbeats` and `c_points` raise a `ValidationError`.
- `biopsykit.utils.array_handling`, `biopsykit.signals.imu`: `bool_array_to_start_end_array` returns an empty integer
  array of shape `(0, 2)` if no element is true (before, `[[0, 0]]`), and `find_static_moments` returns an empty
  dataframe with integer columns `start` and `end` if there is no static moment (before, a spurious interval
  `[0, -1]`) (#60).

### Changes

- `biopsykit.classification`: `predictions_as_df` and `predict_proba_from_estimator` emit a `UserWarning` for
  pipelines fitted without sample labels (with a NumPy array `X`, also together with a Series `y`, or by an earlier
  version) because the row order of `data` cannot be verified; rows are still matched by position. If such a pipeline
  was fitted by this version, `data` with a different number of rows than fitted raises a `ValueError`.
  `predict_proba_from_estimator` raises a `ValueError` if the labels in `label_col` of `data` differ from the labels
  used for fitting (this also catches misordered rows without stored sample labels) (#111).
- `biopsykit.plotting`: `multi_feature_boxplot` returns a list of axes when creating subplots, including a one-element
  list for a single feature. Previously, a single feature raised an error and multiple features returned a NumPy array.
  This also applies to the `saliva_multi_feature_boxplot` wrappers in `biopsykit.protocols.plotting` and `BaseProtocol`.
  Use `np.asarray(axs)` if NumPy array methods or attributes are needed. Caller-supplied axes are returned by identity.
- `biopsykit.io.psg`: Missing starts permit relative time output. Load MNE only when reading EDF files and accept
  string paths in `from_edf_file`.
- `biopsykit.questionnaires`: Align the documented item ranges of PHQ-9, SCI, and nine other questionnaire scorers
  with their existing input validators. Correct the SSSQ-G description, subscale definitions, and return documentation.
- `biopsykit`: BioPsyKit keeps `requires-python = ">=3.10,<4.0"`. The upgraded stack has been tested on Python 3.10
  (NumPy 2.2) and Python 3.13 (NumPy 2.5); CI runs Python 3.10, 3.11, 3.12, and 3.13.
- `biopsykit`: Upgrade to NumPy 2 and NeuroKit >=0.2.13 with compatible scientific/plotting floors (pandas >=2.2.2,
  Matplotlib >=3.9, SciPy >=1.13, scikit-learn >=1.5).
- `biopsykit.signals.ecg.event_extraction`: With NeuroKit 0.2.13, `QPeakExtractionMartinez2004Neurokit` detects a
  Q-peak for the terminal heartbeat of the reference ECG (sample 9572, previously missing); all other reference points
  are unchanged. Frequency HRV runs without any global NumPy alias.
- `biopsykit`: Raise runtime dependency floors to match current APIs and backend requirements. Declare directly used
  `packaging`, `pytz`, `typing-extensions`, the Jinja2 backend needed for table/LaTeX export, and PyWavelets (imported
  by NeuroKit for ECG delineation).
- `biopsykit`: Remove the unused mandatory `ts2vg` dependency. Users selecting NeuroKit's optional visibility-graph
  detectors must install `ts2vg` separately; the default BioPsyKit pipeline does not use it.
- `biopsykit`: Separate the development dependencies into `dev` (tests, Ruff, Poe), `test`, `docs`, and `notebooks`
  groups; the `docs` and `notebooks` groups are opt-in. Update pytest, coverage, and Poe ranges, and remove unused
  `toml`, `memory_profiler`, `coverage-badge`, `sphinx_issues`, and `ipywidgets` development dependencies. Keep
  numpydoc available for tpcp's pytest plugin. Read the Docs installs the `docs` group from the lock file.
- `biopsykit` (optional `mne` extra): Raise the minimum MNE version to 1.10.0 (`mne>=1.10.0,<2`). Older releases
  do not work with the required NumPy 2 (MNE 1.2.1 calls the removed `np.in1d`), and MNE 1.8 and 1.9 cannot import
  `mne.io` (and thus read EDF files) with SciPy >= 1.17, which removed `scipy.special.sph_harm`.

- `biopsykit.utils.dtypes`: Added `RPeakResultDataFrame` and `is_r_peak_result_dataframe` for the R-peak schema of the
  ECG pipeline algorithms.
- Docs: `ECG_Processing_Example`, `ECG_Analysis_Example`, and `Protocol_Example` use the `EcgProcessingPipeline`,
  `HrvExtraction`, the new R-peak schema, and `heart_rate_bpm` instead of the deprecated `EcgProcessor`. The `README`
  quick example and the `RspProcessor.rsp_compute_rate` docstring no longer use `EcgProcessor`.

### Internal Changes

- CI: Add a `test_minimum_versions` job that runs the test suite on Python 3.10 with all direct dependencies (including
  extras and the `test` group) resolved to their lowest allowed versions (`uv run --isolated --resolution
  lowest-direct`), so too-low lower bounds in `pyproject.toml` are caught. It does not modify `uv.lock`.
- Tests: Rename the nose-style `setup` helper methods of test classes to `_setup`, because pytest 8.0 treats nose-style
  `setup(self)` methods as errors. The tests already call them explicitly.
- `biopsykit.io.psg`: The internal epoch IDs use the nullable `Int64` dtype. Missing time points give `<NA>`
  instead of raising an error. A leading missing time without a recording start is invalid input (`ValueError`).
- CI: Pin uv to 0.14.0 and use current `actions/checkout`, `astral-sh/setup-uv`, and `codecov/codecov-action`
  releases. Run tests on Python 3.10, 3.11, 3.12, and 3.13 (Codecov upload on 3.10 only), install with
  `uv sync --locked`, and cancel superseded runs.
- Release workflow: Build with `uv build` on the Python version from `.python-version`, drop the unneeded dependency
  installation, and link the correct PyPI project.
- `biopsykit`: Run `poe` tasks with the simple executor, so they use the active environment instead of wrapping each
  task in `uv run`, which created a new `.venv` when started from a git worktree.
- Docs: Slim the opt-in `notebooks` dependency group to `ipykernel` and `ipympl` (drop `jupyterlab` and the explicit
  `ipython`). The docs build already executes the example notebooks with the `docs` group, because `docs/conf.py`
  switches `%matplotlib widget` to `inline`.

## Version 0.14.0 - September 30, 2026
### New Features
- `biopsykit.signals.icg.event_extraction`: Added `BPointExtractionAbelStuehler2026`, a machine-learning-based
  B-point extraction algorithm that combines the RR interval and the estimates of all 12 classical B-point
  algorithms using a pretrained Random Forest regressor (Abel et al., 2026, Frontiers in Digital Health).
- `biopsykit.signals.icg.event_extraction`: Added `get_b_point_abelstuehler2026_model` to download (on first use)
  and load the pretrained model. The model is hash-verified, stored in the safe `skops` format, and warns if the
  installed scikit-learn version differs from the one it was trained with.

### Changes
- Support for Python 3.9 was dropped. The minimum required Python version is now 3.10.

### Internal Changes
- Added `skops`, `pooch`, and `packaging` as dependencies.

## Version 0.13.2 - March 31, 2026
### New Features
- `biopsykit.io`: Added a new `fibion` importer with `FibionDataset` support for loading Fibion recordings from EDF,
  CSV, or complete recording folders, including metadata-aware CSV parsing.
- `biopsykit.signals.ecg`: Added new tpcp-based heart-rate processing helpers, including normalization,
  aggregation, and resampling utilities.
- `biopsykit.protocols.cft`: Added `CftFeatureExtraction` to compute Cold Face Test features from heartbeat-level
  ECG-derived heart-rate data.

### Bugfixes
- `biopsykit.io`: Fixed time log import handling.
- `biopsykit.utils.array_handling`: Fixed handling of empty masked slices.
- Improved compatibility with newer `pandas` versions by removing inplace column replacement patterns and updating
  DataFrame indexing code that triggered `FutureWarning`s.
- `biopsykit.io.fibion`: Corrected `FibionDataset` attribute annotations so dataset state is stored as instance data
  rather than class variables.

### Improvements
- `biopsykit.protocols.plotting`: Extended protocol plotting support for the new CFT feature extraction workflow.
- `biopsykit.signals.icg.event_extraction`: Improved parameter documentation across B-point and C-point extraction
  algorithms.

## Version 0.13.1 - June 12, 2025
## Bugfixes
- fix IPython import paths in `biopsykit.stats`

## Version 0.13.0 - April 16, 2025
## Improvements
- `biopsykit.io.biomarker`: Made importing biomarker data from the laboratory ("plate-format") more flexible and 
  error-safe.

## Internal Changes
- Updated code to fix deprecation and future warnings in `pandas` and `numpy`.

## Version 0.12.3 - March 15, 2025
### Internal Changes
- Migrated from `poetry` to `uv` as the main build tool. This change is due to the fact that `uv` is more flexible and 
  allows for more customization. The `pyproject.toml` file was updated accordingly.

## Version 0.12.2 - January 14, 2025
### Bugfix
- small bugfixes in PEP Algorithms and Biopac importer (improved error handling)

## Version 0.12.1 - January 03, 2025
### Bugfix
- Updated `pandas` version constraint from "^1" to "^2" and updated all code and test cases to be compatible with newer 
  `pandas` versions.

## Version 0.12.0 - January 03, 2025
### New Features
- Added new algorithms for pre-ejection period (PEP) computation in `biopsykit.signals`, including
  algorithms for ECG Q-peak extraction (`biopsykit.signals.ecg`) and ICG B-point extraction (`biopsykit.signals.icg`).
  Added further utility functions (e.g., for heartbeat segmentation) and to compute the PEP using a combination 
  of ECG and ICG data (`biopsykit.signals.pep`).

## Version 0.11.0 - January 03, 2025
### Changes
- Made `biopsykit` compatible with matplotlib >= 3.9.


## Version 0.10.2 - March 06, 2024
### Changes
- `BaseProtocol.add_salvia_data` now also accepts absolute saliva sample times as argument 
  by setting `sample_times_absolute=True`.
- `bp.protocols.plotting.saliva_plot`: removed hardcoded number of plotting colors (2) when plotting data with 
  multiple conditions (> 2)

## Version 0.10.1 - Dec 01, 2023
### Bugfixes
- `biopsykit.classification.model_selection.SklearnPipelinePermuter`: fixed bug that lead to the incorrect flattening 
  of numpy arrays not due to a newer numpy version 

## Version 0.10.0 - Nov 28, 2023
### Changes
- `biopsykit.classification.model_selection.SklearnPipelinePermuter`:
  - renamed method `best_pipeline` to `best_hyperparameter_pipeline`. **WARNING: This is a breaking change!**
  - added new method to fit classification pipelines and save intermediate results to disk 
    (`fit_and_save_intermediate`).
  - all arguments passed to `fit` and `fit_and_save_intermediate` (except for `X` and `y`) are from now on keyword-only
    arguments to avoid confusion. **WARNING: This is a breaking change!**
  - `merge_permuter_instances` is now a class method that accepts a list of `SklearnPipelinePermuter` instances or a 
    list of file paths as argument instead of a method that merges one `SklearnPipelinePermuter` instance with the 
    current instance. **WARNING: This is a breaking change!**
  - added new method `update_permuter` to update an `SklearnPipelinePermuter` instance with new model and parameter 
    dictionaries that can then be used to fit new pipeline permutations.
    

## Version 0.9.0 - Apr 25, 2023
### Changes
- removed `biopsykit.carwatch_logs` module for processing CARWatch log data (moved to own [`carwatch`](https://github.com/mad-lab-fau/carwatch) package)
### Bugfixes
- `biopsykit.classification.model_selection.SklearnPipelinePermuter`: some bugfixes and improvements when computing 
  additional classification metrics
- additional bugfixes in other functions
### Misc
- code changes after switching to ruff as new linter

## Version 0.8.1 - Apr 04, 2023
### Added
- `biopsykit.classification.analysis`: Added functions to analyze classification results
- `biopsykit.classification.model_selection.SklearnPipelinePermuter`: Added methods to export classification metrics 
  as latex tables, to merge to different `SklearnPipelinePermuter` instances, and to compute additional classification 
  metrics.
- various new util functions
### Bugfixes and Improvements
- `biopsykit.classification.model_selection.SklearnPipelinePermuter`: fixing random state now works as intended and 
  produces reproducible results for real!
- `biopsykit.stats.StatsPipeline`: Improved behavior
- `biopsykit.plotting`: Improved layout
- minor bugfixes

## Version 0.7.1 - November 30, 2022
### Bugfixes
- `bp.io.biopac`:wrong index name for dataframe export when setting parameter `"index = None"`

## Version 0.7.0 - November 22, 2022
### Added
- `biopsykit.io`: 
  - Added functions to directly load aTimeLogger files (`biopsykit.io.load_atimelogger_file`) and to 
    convert time log files into a dictionary with start/end times (`biopsykit.io.convert_time_log_dict`)
  - Added support for loading data acquired from the [Biopac](https://www.biopac.com/) system (`biopsykit.io.biopac`)
- `biopsykit.plotting`: Added function to conveniently plot feature pairs (`biopsykit.plotting.feature_pairplot`), 
  which is a wrapper function for `seaborn.pairplot`
### Improvements
- Adapted code to don't show pandas future warnings anymore
- `biopsykit.plotting.hr_ensemble_plot`: Added "is_relative" argument to style y-axis accordingly
- `biopsykit.stats.StatsPipeline`: Improved latex export for different effect sizes
- `biopsykit.io.nilspod`: Improved handling of loading NilsPods files
- `biopsykit.utils.data_processing`: Added support for data dicts with tuples instead of strings as keys
### Bugfixes
- some small bugfixes

## Version 0.6.1 - August 19, 2022
### Improvements
- `biopsykit.signals.ecg.EcgProcessor`: improved handling of errors occurring during ECG processing
- `biopsykit.plotting`: Improved boxplot behavior due to the use of the new light palettes of 
  [`fau-colors`](https://github.com/mad-lab-fau/fau_colors). 
  See the [`StatsPipeline & Plotting Example`](https://biopsykit.readthedocs.io/en/latest/examples/_notebooks/StatsPipeline_Plotting_Example.html)
  for further information.
### Bugfixes: 
- `biopsykit.signals.imu.ActivityCounts`: added timezone support ([PR 31](https://github.com/mad-lab-fau/BioPsyKit/pull/31))
- `biopsykit.signals.imu.RestPeriods`: fixed bug in computing resting periods 
  (old implementation could lead to classifying a long period of activity as the main rest period.) 
  ([PR 32](https://github.com/mad-lab-fau/BioPsyKit/pull/32))
- `biopsykit.signals.imu.ActivityCounts`: fixed bug(s) in computing activity counts 
  ([PR 33](https://github.com/mad-lab-fau/BioPsyKit/pull/33))
- `biopsykit.stats.StatsPipeline`: fixed bugs in LaTeX export of result tables

## Version 0.5.1 - May 24, 2022
### New Features
- `biopsykit.classification`: `SklearnPipelinePermuter` now supports regression
### Bugfixes
- further small bugfixes

## Version 0.5.0 - April 21, 2022
### New Features
- `biopsykit.stats`: Added new statistic features:
  - `biopsykit.stats.multicoll`: Functions to handle multicollinearity in data
  - `biopsykit.stats.regression`: Functions for performing more "complex" regression analysis 
    (currently: stepwise backward multiple linear regression)
- `biopsykit.classification`: `SklearnPipelinePermuter` instances can now be saved as pickle files and imported again
- 
### Bugfixes
_ `biopsykit.utils.time`: Renamed `time_to_datetime` to `time_to_timedelta` (wrong function name)

## Version 0.4.2 - March 18, 2022
### Bugfixes
- `biopsykit.stats.StatsPipeline`: Fixed bug of failing to generate significance brackets from within-subjects 
  stats data
- `biopsykit.protocols.plotting.saliva_plot`: Fixed wrong plot styling

### New Features
- `biopsykit.plotting.feature_boxplot`: Added `legend_title` parameter
- `biopsykit.classification.model_selection.nested_cv`: Train and test indices are now saved for each fold of the nested cv
- `biopsykit.classification.model_selection.SklearnPipelinePermuter`:
  - Updated "scoring" and "refit" behavior
  - Added confusion matrix, true labels, predicted labels, train and test indices per fold and flattened


## Version 0.4.1 - January 24, 2022
### Bugfixes
- `biopsykit.signals.imu.static_moment_detection`: Now returning an empty dataframe with correct column names when 
  detecting no static moments
- `biopsykit.classification.model_selection.SkleanPipelinePermuter`: Pipelines are now correctly sorted by their 
  mean test scores
- `biopsykit.protocols.plotting.saliva_plot`: Fixed bug when attempting to plot saliva data without sample times
_ `biopsykit.plotting.feature_boxplots`: Updated plotting color configuration: If an alpha value smaller than 1.0 is 
  passed, the saturation is by default set to 1.0 to still have a nice color shading despite the transparency
- `biopsykit.protocols.TSST`: Changed default TSST test time from 20 to 15 min

## Version 0.4.0 - January 05, 2022
### New Features
- `biopsykit.stats.StatsPipeline`:
  - added new functions `StatsPipeline.results_to_latex_table` and `StatsPipeline.stats_to_latex` 
    to convert statistical analysis results to LaTeX tables and to inline LaTeX code, respectively. 
  - changed argument `stats_type` to `stats_effect_type`.  
    **WARNING: This is a breaking change!** The use of `stats_type` is deprecated and will be removed in `0.5.0`!
- `biopsykit.colors`: Removed `biopsykit.colors` module and replaced it with colors from the new `fau_colors` package.  
  **WARNING: This is a breaking change!**
### Bugfixes
- `biopsykit.signals.imu.static_moment_detection`: end indices of static moments are inclusive instead of exclusive
### Misc
- `biopsykit.utils.array_handling`: if `overlap_percent` > 1 it is converted to a fraction [0.0, 1.0]

## Version 0.3.7 - December 03, 2021
### Misc
- Updated dependencies: now using scikit-learn `>=1.0`

## Version 0.3.6 - December 01, 2021
### New Features
- `biopsykit.io.ecg`: Added functions to write a dictionary of dataframes to a series of csv files (and vice versa).
- `biopsykit.classification.model_selection`: Model selection now also supports to perform randomized-search instead 
  of grid-search for hyperparameter optimization of machine learning pipelines 
### Bugfixes
- `biopsykit.questionnaires.psqi`: Fixed bug in computing Pittsburgh Sleep Quality Index (PSQI)

## Version 0.3.5 – November 05, 2021
### Bugfixes
- further bugfixes (incorrect handling of duplicate index values) for Sleep Analyzer import data using
  `biopsykit.io.sleep_analyzer.load_withings_sleep_analyzer_raw_file()`


## Version 0.3.4 – November 04, 2021
### New Features
- added function `biopsykit.utils.time.extract_time_from_filename()` that can parse time information from a filename
- added function `biopsykit.metadata.gender_counts()`
### Bugfixes
- fixed bug when importing Sleep Analyzer data using
  `biopsykit.io.sleep_analyzer.load_withings_sleep_analyzer_raw_file()`
- `biopsykit.io.load_time_log()`: time log dataframes imported using this function will now have "phase" as column name
### Misc
- updated the minimum version of the `pingouin` dependency to 0.5.0 because it's strongly recommended from the authors 
  of `pingouin` (https://pingouin-stats.org/changelog.html#v0-5-0-october-2021)
- switched from `doit` to `poethepoet` as task runner.

## Version 0.3.2 – October 12, 2021
- final version of BioPsyKit for submission to the [Journal of Open Source Software](https://joss.theoj.org/).
- improved documentation (e.g., included Example Gallery)

## Version 0.3.1 – October 5, 2021
- `biopsykit.utils.file_handling.get_subject_dirs()`: replaced `glob`-style matching of regex strings 
  by `re`-style matching. This allows more flexibility when filtering for directories that match a specific pattern. 
- `biopsykit.questionnaires`:
  - fixed wrong implementation of ASQ (`biopsykit.questionnaires.asq`)
  - added modified version of the ASQ (ASQ_MOD, `biopsykit.questionnaires.asq_mod`) according to (Kramer et al., 2019)
- implemented changes as result of JOSS submission, including:
  - improved handling of example data
  - improved interface for multi-test comparison in `StatsPipeline`
  - improved colormap handling
  - new function to load dataframes in long-format (`biopsykit.io.load_long_format_csv`)

## Version 0.3.0 – September 1, 2021
- initial commit
