Entry points
============

.. contents::
   :local:
   :depth: 1

ECG: R-peaks and heart rate variability
---------------------------------------

:doc:`EcgProcessingPipeline </api/biopsykit.signals.ecg>` runs preprocessing, R-peak detection, outlier detection and
correction, and HRV extraction for one recording. It accepts any object with the attributes ``ecg`` and
``sampling_rate_hz``, e.g., a ``tpcp.Dataset`` with one datapoint.

.. code-block:: python

   from types import SimpleNamespace

   from biopsykit.example_data import get_ecg_example
   from biopsykit.signals.ecg import EcgProcessingPipeline

   ecg, sampling_rate_hz = get_ecg_example()

   pipeline = EcgProcessingPipeline.get_default_biopsykit_pipeline()
   pipeline.run(SimpleNamespace(ecg=ecg, sampling_rate_hz=sampling_rate_hz))

   print(pipeline.rpeaks_.head())
   print(pipeline.hrv_extracted_)

The single steps are available as algorithms of their own in :doc:`/api/biopsykit.signals.ecg`. See
:doc:`ecg_pipeline_results` for all results of the pipeline and :doc:`outlier_detection_chain` to configure the
outlier detection.

ICG: pre-ejection period
------------------------

The pre-ejection period combines ECG and ICG: segment heartbeats from the ECG, extract Q-peaks from the ECG and
C- and B-points from the ICG derivative, and compute the PEP from them (:doc:`/api/biopsykit.signals.icg`,
:doc:`/api/biopsykit.signals.pep`). All tables are matched by their ``heartbeat_id`` index. The ICG of the following
example is synthetic (one wave 120 ms after each R-peak); it shows the data flow, not physiological values.

.. code-block:: python

   import numpy as np
   import pandas as pd

   from biopsykit.example_data import get_ecg_example
   from biopsykit.signals.ecg.event_extraction import QPeakExtractionVanLien2013
   from biopsykit.signals.ecg.segmentation import HeartbeatSegmentationNeurokit
   from biopsykit.signals.icg.event_extraction import (
       BPointExtractionDrost2022,
       CPointExtractionScipyFindPeaks,
   )
   from biopsykit.signals.pep import PepExtraction

   ecg, sampling_rate_hz = get_ecg_example()
   ecg = ecg.iloc[: int(30 * sampling_rate_hz)]

   heartbeats = HeartbeatSegmentationNeurokit().extract(ecg=ecg, sampling_rate_hz=sampling_rate_hz).heartbeat_list_

   samples = np.arange(len(ecg))
   icg_values = sum(
       3 * np.exp(-0.5 * ((samples - r_peak - 0.12 * sampling_rate_hz) / (0.03 * sampling_rate_hz)) ** 2)
       for r_peak in heartbeats["r_peak_sample"]
   )
   icg = pd.DataFrame({"icg_der": icg_values}, index=ecg.index)

   q_peaks = QPeakExtractionVanLien2013().extract(
       ecg=ecg, heartbeats=heartbeats, sampling_rate_hz=sampling_rate_hz
   )
   c_points = CPointExtractionScipyFindPeaks().extract(
       icg=icg, heartbeats=heartbeats, sampling_rate_hz=sampling_rate_hz
   )
   b_points = BPointExtractionDrost2022().extract(
       icg=icg, heartbeats=heartbeats, c_points=c_points.points_, sampling_rate_hz=sampling_rate_hz
   )
   pep = PepExtraction().extract(
       heartbeats=heartbeats,
       q_peak_samples=q_peaks.points_,
       b_point_samples=b_points.points_,
       sampling_rate_hz=sampling_rate_hz,
   )
   print(pep.pep_results_[["q_peak_sample", "b_point_sample", "pep_ms", "nan_reason"]].head())

Measured impedance has to be differentiated first, see :ref:`icg-columns`.

EEG: band power
---------------

``EegBandPower`` (:doc:`/api/biopsykit.signals.eeg`) computes band power in Welch windows. It needs the optional
``mne`` dependency (``pip install "biopsykit[mne]"``); without it, ``extract`` raises an ``ImportError``.

.. code-block:: python

   import numpy as np
   import pandas as pd

   from biopsykit.signals.eeg import EegBandPower

   sampling_rate_hz = 250
   time = np.arange(10 * sampling_rate_hz) / sampling_rate_hz
   index = pd.date_range("2024-01-01 12:00", periods=len(time), freq="4ms", tz="Europe/Berlin")
   eeg = pd.DataFrame({"ch0": np.sin(2 * np.pi * 10 * time)}, index=index)

   band_power = EegBandPower().extract(eeg, sampling_rate_hz=sampling_rate_hz)
   print(band_power.band_power_.head())  # relative band power, dominated by alpha
   print(band_power.windows_.head())  # start, center, and end of each window

Sleep from wrist acceleration or activity counts
------------------------------------------------

:doc:`predict_pipeline_acceleration </api/biopsykit.sleep.sleep_processing_pipeline>` takes raw acceleration (in
m/s² by default) and returns wear periods, rest periods, sleep/wake predictions, and sleep endpoints.
``predict_pipeline_actigraph`` starts from activity counts. See :doc:`sleep_epochs` for the definition of the
endpoints.

.. code-block:: python

   from biopsykit.example_data import get_sleep_imu_example
   from biopsykit.sleep.sleep_processing_pipeline import predict_pipeline_acceleration

   imu_data, sampling_rate_hz = get_sleep_imu_example()
   results = predict_pipeline_acceleration(imu_data, sampling_rate_hz)

   print(results["sleep_endpoints"])

Salivary biomarkers and questionnaires
--------------------------------------

The functions of :doc:`/api/biopsykit.saliva` and :doc:`/api/biopsykit.questionnaires` take dataframes and return
features or scores per participant.

.. code-block:: python

   from biopsykit.example_data import get_questionnaire_example, get_saliva_example
   from biopsykit.questionnaires import pss
   from biopsykit.saliva import auc, max_increase

   saliva = get_saliva_example(sample_times=[-20, 0, 10, 20, 30, 40, 50])
   print(max_increase(saliva).head())
   print(auc(saliva, remove_first=True).head())

   questionnaires = get_questionnaire_example()
   print(pss(questionnaires.filter(like="PSS")).head())

Further modules
---------------

* :doc:`/api/biopsykit.io`: load sensor recordings (NilsPod, Biopac, Fibion, Muse, PSG, TFM), saliva, questionnaire,
  and log files.
* :doc:`/api/biopsykit.signals.rsp` and :doc:`/api/biopsykit.signals.imu`: respiration and motion signals.
* :doc:`/api/biopsykit.protocols`: analysis of study protocols (TSST, MIST, CAR, CFT).
* :doc:`/api/biopsykit.stats`, :doc:`/api/biopsykit.plotting`, and :doc:`/api/biopsykit.classification`: statistics,
  plots, and machine learning pipelines.
