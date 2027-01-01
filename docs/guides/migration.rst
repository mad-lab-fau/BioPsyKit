Migration
=========

This page lists the changes of public interfaces that most often require changes to existing code. The
:doc:`Changelog </CHANGELOG>` is the complete list, including changes of numerical results. Read it before comparing
results of different versions.

.. contents::
   :local:
   :depth: 2

From 0.15.0 to the next version (unreleased)
--------------------------------------------

The changes of this section are part of the development version and not of release 0.15.0.

Participant index level
~~~~~~~~~~~~~~~~~~~~~~~

Loaders, example data, and protocol results name the participant level ``participant`` instead of ``subject``. Replace
``level="subject"`` and ``groupby("subject")``. Data that still use ``subject`` are accepted with a
``DeprecationWarning``.

.. code-block:: python

   from biopsykit.example_data import get_saliva_example

   saliva = get_saliva_example()
   assert "participant" in saliva.index.names
   assert "subject" not in saliva.index.names

Subphases and resampled time
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Subphases are half-open ``[start, end)`` and data resampled with ``resample_sec`` start at 0 s instead of 1 s. A
sample exactly on a boundary belongs to the later subphase. CFT intervals are half-open in the same way.

.. code-block:: python

   import pandas as pd

   from biopsykit.utils.data_processing import resample_sec, split_dataframe_into_subphases

   data = pd.DataFrame(
       {"heart_rate_bpm": range(60)}, index=pd.date_range("2024-01-01 12:00", periods=60, freq="1s")
   )
   resampled = resample_sec(data)
   assert resampled.index[0] == 0

   subphases = split_dataframe_into_subphases(resampled, {"first": 30, "second": 30})
   assert subphases["first"].index[-1] == 29
   assert subphases["second"].index[0] == 30

Recordings
~~~~~~~~~~

* ``BiopacDataset``, ``MuseDataset``, ``FibionDataset``, ``PSGDataset``, and ``TFMDataset`` are now called
  ``...Recording``. The old names still work with a ``FutureWarning`` until version 1.0.
* ``start_time_unix``, ``PSGRecording.start_time_datetime``, and ``PSGRecording.sampling_rate`` are deprecated; use
  ``start_time`` and ``sampling_rate_hz``.
* ``TFMRecording.data_as_df`` returns a DataFrame instead of a dictionary. Select ECG and ICG separately with
  ``datastreams=``, because their sampling rates differ.

ICG, PEP, and EEG
~~~~~~~~~~~~~~~~~

* ICG preprocessing and C-point extraction only accept ``icg_der``, see :ref:`icg-columns`.
* ``PepExtraction``, the B-point extractors, and the B-point outlier correctors
  ``OutlierCorrectionLinearInterpolation`` and ``OutlierCorrectionForouzanfar2018`` require the same heartbeat IDs in
  the tables they use (for the correctors, B-points and C-points), e.g., ``q_peaks.loc[heartbeats.index]``.
  ``OutlierCorrectionDummy`` passes the B-points through and ignores the C-points.
* ``EegProcessor.relative_band_energy`` is unchanged. ``EegBandPower`` is a new alternative. For complete recordings
  with default settings, both methods agree within numerical precision. Their timestamp conventions and missing-data
  handling differ:

  * ``EegBandPower`` indexes each result by the center of its Welch window and keeps the input timezone.
    ``relative_band_energy`` spaces its timestamps evenly from the first to the last input timestamp and converts them
    to ``Europe/Berlin``, so they do not mark the windows.
  * ``EegBandPower`` propagates missing data per window: a NaN sample gives NaN band power for the windows that contain
    it, and a ``NaT`` timestamp additionally gives ``NaT`` window coordinates. All other windows are unchanged.
  * ``relative_band_energy`` does not handle missing data per window. For example, a ``NaT`` timestamp at position
    1000 of a recording with 2500 samples at 250 Hz does not mark any of its results as missing. Its behavior with NaN
    samples depends on the input, the sampling rate, and the positions and channels of the NaN values. Check the input
    for missing data before using it.

Excel files and other calls
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Excel writers only write ``.xlsx``; a ``.xls`` path raises ``FileExtensionError``. Both formats can still be read.
* ``sliding_window`` and ``sliding_window_view`` keep the column axis of a two-dimensional input with one column.

From 0.14 to 0.15.0
-------------------

ECG processing
~~~~~~~~~~~~~~

``EcgProcessor`` is deprecated. Use ``EcgProcessingPipeline`` (see :doc:`entry_points`) or the single algorithms.

* The pipeline has the parameter ``outlier_detection_algo`` instead of the list ``outlier_detection_algos``, see
  :doc:`outlier_detection_chain`.
* The final annotated ECG is ``ecg_processed_``; ``ecg_clean_`` only contains the preprocessing output, see
  :doc:`ecg_pipeline_results`.
* The pipeline reads the sampling rate from ``sampling_rate_hz`` (or one of its aliases); conflicting attributes raise
  an ``EcgProcessingError``.

Heart rate and R-peak columns
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``Heart_Rate`` is now ``heart_rate_bpm``. In R-peak tables, ``R_Peak_Idx`` is now ``r_peak_sample`` and
``RR_Interval`` (seconds) is ``rr_interval_ms`` (milliseconds). Convert stored data with the functions of
``biopsykit.utils.legacy_helper``. ``legacy_convert_rpeak_data`` turns a :class:`~pandas.DatetimeIndex` into the column
``r_peak_time`` (and indexes the result by ``heartbeat_id``). Other indices, e.g., numeric times in seconds, are kept
unchanged and give no ``r_peak_time``, because their time origin is unknown.

.. code-block:: python

   import pandas as pd

   from biopsykit.utils.legacy_helper import legacy_convert_hr_data, legacy_convert_rpeak_data

   index = pd.date_range("2024-01-01 12:00", periods=3, freq="800ms", tz="Europe/Berlin", name="time")

   heart_rate = pd.DataFrame({"Heart_Rate": [75.0, 75.0, 75.0]}, index=index)
   assert list(legacy_convert_hr_data(heart_rate).columns) == ["heart_rate_bpm"]

   rpeaks = pd.DataFrame(
       {
           "R_Peak_Quality": [1.0, 1.0, 1.0],
           "R_Peak_Idx": [100, 300, 500],
           "RR_Interval": [0.8, 0.8, 0.8],
           "R_Peak_Outlier": [0, 0, 0],
       },
       index=index,
   )
   converted = legacy_convert_rpeak_data(rpeaks)
   assert converted["rr_interval_ms"].tolist() == [800.0, 800.0, 800.0]
   print(converted)

``compute_hrv_results`` of the protocol classes requires the keyword argument ``sampling_rate_hz`` and, depending on
what it computes, these columns:

* always ``r_peak_sample``,
* additionally ``rr_interval_ms`` for the R-peak correction (enabled by default, disable it with
  ``hrv_r_peak_correction_algo=None``),
* additionally a datetime column ``r_peak_time`` for splitting into subphases.

Sleep endpoints
~~~~~~~~~~~~~~~

Bed intervals and bouts have exclusive ends: add one epoch to a bed end that was the last included timestamp. See
:doc:`sleep_epochs`.

Dependencies
~~~~~~~~~~~~

Python 3.10 or newer, NumPy 2, and NeuroKit2 ``>=0.2.13,<0.3`` are required. ``mne`` is only installed with
``pip install "biopsykit[mne]"``, and ``ts2vg`` (NeuroKit's visibility-graph R-peak detectors) has to be installed
separately.
