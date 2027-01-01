Explicit R-peak outlier detector chains
=======================================

``EcgProcessingPipeline`` has a singular ``outlier_detection_algo`` parameter.
Pass one ``BaseRPeakOutlierDetection`` instance directly, or combine several
detectors explicitly with ``RPeakOutlierDetectionChain``. Normal constructors
are used throughout; there is no conversion factory or implicit list wrapping.

.. code-block:: python

   from types import SimpleNamespace

   from biopsykit.example_data import get_ecg_example
   from biopsykit.signals.ecg import EcgProcessingPipeline
   from biopsykit.signals.ecg.event_extraction import RPeakExtractionNeurokit
   from biopsykit.signals.ecg.outlier_correction import (
       RPeakOutlierCorrection,
       RPeakOutlierDetectionChain,
       RPeakOutlierDetectionPhysiological,
       RPeakOutlierDetectionQuality,
   )
   from biopsykit.signals.ecg.preprocessing import EcgPreprocessingNeurokit

   ecg, sampling_rate_hz = get_ecg_example()
   datapoint = SimpleNamespace(ecg=ecg, sampling_rate_hz=sampling_rate_hz)

   # A single detector:
   pipeline = EcgProcessingPipeline(
       preprocessing_algo=EcgPreprocessingNeurokit(method="neurokit"),
       r_peak_algo=RPeakExtractionNeurokit(),
       outlier_detection_algo=RPeakOutlierDetectionPhysiological(),
       outlier_correction_algo=RPeakOutlierCorrection(),
   )
   pipeline.set_params(outlier_detection_algo__hr_thresholds=(40, 180))
   pipeline.run(datapoint)
   print(pipeline.outlier_mask_["is_outlier"].sum())

   # Several detectors in an explicit chain:
   chain = RPeakOutlierDetectionChain(
       detectors=[
           ("physiological", RPeakOutlierDetectionPhysiological()),
           ("quality", RPeakOutlierDetectionQuality()),
       ],
   )
   pipeline.set_params(outlier_detection_algo=chain)
   pipeline.set_params(outlier_detection_algo__detectors__physiological__hr_thresholds=(40, 180))
   pipeline.run(datapoint)
   print(pipeline.outlier_detection_algo_.outlier_masks_.sum())

Configuration
-------------

The chain declares ``_composite_params = ('detectors',)``. Names are explicit,
unique, nonempty strings without ``__`` and remain stable when steps are
reordered. Its sequence and child objects are stored unchanged in the
constructor, preserving native tpcp cloning and parameter handling.

As in the example above, parameters of a single detector are addressed as
``outlier_detection_algo__<parameter>`` and those of a detector inside a chain
as ``outlier_detection_algo__detectors__<name>__<parameter>``. Named children
can also be replaced through ``set_params``. Chains can contain other chains,
and their parameters remain recursively accessible. Use these parameter paths
in tpcp parameter searches.

Execution and outputs
---------------------

Detectors execute in list order, each on a separate copy of the original ECG
and R-peaks. Their boolean masks are combined with logical OR. No beats are
removed or corrected between detectors; correction runs once after detection.
This retains the previous multi-detector computation.

Each detector must return a dataframe with one boolean ``is_outlier`` column
without missing values, preserving input beat IDs and row order. Invalid masks
raise an error rather than silently align to another set of beats.

The chain exposes:

* ``points_``: combined ``is_outlier`` mask with the original index;
* ``outlier_masks_``: one boolean column per child name, in execution order;
* ``detectors_``: executed named clones with their individual results.

Configured child objects remain unexecuted. The pipeline exposes its executed
leaf detector or chain as ``outlier_detection_algo_`` and the combined mask as
``outlier_mask_``. ``None`` or an empty chain flags no outliers while retaining
the normal correction stage.

Like every detector, the chain returns itself from ``detect_outlier`` and sets
``points_`` to the mask. The required number of R-peaks is the maximum of its
detectors. An empty R-peak table therefore gives an empty boolean mask only for
a chain that allows zero R-peaks, such as an empty chain. The built-in
detectors need at least two R-peaks (four for the correlation detector) and
raise ``InsufficientRPeaksError``, also inside a chain; this applies, e.g., to
``RPeakOutlierDetectionPhysiological``.

Migration
---------

Replace the former pipeline parameter ``outlier_detection_algos=[...]`` with
``outlier_detection_algo=RPeakOutlierDetectionChain(detectors=[...])`` and give
every child an explicit name. A one-item list can instead become a single
detector instance. Passing a bare list directly is unsupported.

The default BioPsyKit pipeline uses the same six detectors in the same order,
named ``berntson``, ``physiological``, ``correlation``, ``quality``,
``rr_statistics``, and ``rr_diff_statistics``.
