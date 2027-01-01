Data formats and units
======================

BioPsyKit exchanges data as :class:`~pandas.DataFrame` objects with fixed column names. The validators and type
aliases are in :doc:`/api/biopsykit.utils` (module ``dtypes``).

.. contents::
   :local:
   :depth: 1

General conventions
-------------------

* Sampling rates are given in Hz. The signal processing algorithms name the argument ``sampling_rate_hz``; older
  functions and classes use ``sampling_rate``.
* Suffixes give the unit: ``_sample`` (samples), ``_ms`` (milliseconds), ``_s`` (seconds), ``_bpm`` (beats per
  minute).
* A ``_sample`` column is either a zero-based position in the signal (``start_sample``, ``r_peak_sample``,
  ``q_peak_sample``, ``c_point_sample``, ``b_point_sample``) or a duration as a number of samples (``pep_sample``,
  ``rr_interval_sample``). ``end_sample`` is an exclusive boundary.
* Heartbeat tables are indexed by ``heartbeat_id``. How tables are matched depends on the function. These match rows
  by the labels, so the row order may differ, but the tables they use need the same IDs:

  * ``PepExtraction``: heartbeats, Q-peaks, and B-points,
  * the B-point extractors: heartbeats and C-points,
  * ``OutlierCorrectionLinearInterpolation`` and ``OutlierCorrectionForouzanfar2018``: B-points and C-points
    (``OutlierCorrectionDummy`` ignores the C-points).

  The ECG ``RPeakOutlierCorrection`` requires outlier masks with the same index in the same order as ``rpeaks``; e.g.,
  a reversed mask raises a ``ValidationError``.
* The index level for participants is called ``participant``.
* Missing values are NaN or ``pd.NA``. How a function handles them is described in its documentation.

Signals
-------

* ECG: column ``ecg``.
* Impedance cardiogram: column ``icg`` (raw impedance) or ``icg_der`` (derivative), see :ref:`icg-columns`.
* Acceleration: columns ``acc_x``, ``acc_y``, ``acc_z``; gyroscope: ``gyr_x``, ``gyr_y``, ``gyr_z``.
* EEG: one column per channel. ``EegBandPower`` needs a :class:`~pandas.DatetimeIndex`.

.. _icg-columns:

Raw ICG and ICG derivative
~~~~~~~~~~~~~~~~~~~~~~~~~~~

``IcgPreprocessingBandpass`` and ``CPointExtractionScipyFindPeaks`` take the derivative ``icg_der``, usually -dZ/dt
in Ohm/s, so that the C-point is a positive maximum. The raw impedance ``icg`` raises a ``ValidationError``; it is not
differentiated implicitly. Units and sign cannot be checked from the data.

.. code-block:: python

   import numpy as np
   import pandas as pd

   from biopsykit.signals.icg.preprocessing import IcgPreprocessingBandpass
   from biopsykit.utils.exceptions import ValidationError

   sampling_rate_hz = 500
   time = np.arange(5 * sampling_rate_hz) / sampling_rate_hz
   impedance = pd.DataFrame({"icg": 25 - 0.1 * np.sin(2 * np.pi * 1.2 * time)})

   try:
       IcgPreprocessingBandpass().clean(icg=impedance, sampling_rate_hz=sampling_rate_hz)
   except ValidationError as error:
       print(error)

   derivative = pd.DataFrame({"icg_der": -np.gradient(impedance["icg"], 1 / sampling_rate_hz)})
   cleaned = IcgPreprocessingBandpass().clean(icg=derivative, sampling_rate_hz=sampling_rate_hz)
   print(cleaned.icg_clean_.head())

Heartbeats, R-peaks, and events
-------------------------------

* Segmented heartbeats (``heartbeat_list_``): ``start_sample`` (inclusive), ``end_sample`` (exclusive, may equal
  ``len(signal)``), ``r_peak_sample`` (and optional columns such as ``start_time`` and ``rr_interval_sample``). A
  heartbeat is ``signal.iloc[start_sample:end_sample]``.
* R-peaks (``rpeaks_`` of the ECG pipeline): ``r_peak_time``, ``r_peak_sample``, ``rr_interval_ms``,
  ``heart_rate_bpm``, ``r_peak_quality``, ``r_peak_outlier``.
* Processed ECG (``ecg_processed_``): ``ecg``, ``r_peak_indicator``, ``ecg_quality``, ``r_peak_outlier``,
  ``heart_rate_bpm``.
* Fiducial points (``points_``): ``q_peak_sample``, ``c_point_sample``, or ``b_point_sample``, and ``nan_reason``.
* PEP (``pep_results_``): among others ``pep_sample`` (B-point minus Q-peak, in samples) and ``pep_ms``.
* Heart rate data for protocols: column ``heart_rate_bpm``.

.. code-block:: python

   from biopsykit.example_data import get_ecg_example
   from biopsykit.signals.ecg.event_extraction import RPeakExtractionNeurokit
   from biopsykit.utils.dtypes import is_ecg_processed_dataframe, is_r_peak_result_dataframe

   ecg, sampling_rate_hz = get_ecg_example()
   extraction = RPeakExtractionNeurokit().extract(ecg=ecg, sampling_rate_hz=sampling_rate_hz)

   is_ecg_processed_dataframe(extraction.ecg_processed_)
   is_r_peak_result_dataframe(extraction.points_)
   print(extraction.points_.head())

Recordings
----------

The classes that hold one recording of a device derive from ``BaseRecording`` (:doc:`/api/biopsykit.io`). They provide
``start_time``, ``timezone``, ``sampling_rates_hz``, ``sampling_rate_hz`` (``None`` for mixed rates), and
``data_as_df(index=..., datastreams=...)``. ``index`` selects sample numbers (``None``), elapsed seconds (``"time"``),
Unix seconds (``"utc"``), or timestamps (``"utc_datetime"``, ``"local_datetime"``). Nothing is resampled; datastreams
with different sampling rates have to be exported separately.

.. code-block:: python

   import pandas as pd

   from biopsykit.io import BaseRecording

   recording = BaseRecording(
       {"ecg": pd.DataFrame({"ecg": [0.1, 0.2, 0.3, 0.4]}), "icg": pd.DataFrame({"icg": [25.0, 25.1]})},
       {"ecg": 4, "icg": 2},
       start_time=pd.Timestamp("2024-01-01 12:00"),
       tz="Europe/Berlin",
   )
   print(recording.sampling_rates_hz, recording.sampling_rate_hz)
   print(recording.data_as_df(index="local_datetime", datastreams="ecg"))

Sleep
-----

Sleep/wake predictions have the column ``sleep_wake`` (1 = sleep, 0 = wake), one row per epoch, and the epoch length in
seconds in ``attrs["epoch_length_s"]``. Sleep endpoints are in minutes, see :doc:`sleep_epochs`.
