.. _user-guide:

User Guide
==========

This guide describes the public entry points of **BioPsyKit**, the data they expect and return, and how to move
existing code to the current interfaces. It complements the :doc:`Example Gallery </examples/index>` (notebooks with
complete analyses) and the :doc:`Module Reference </api/modules>` (all parameters of all functions and classes).

Every Python code block of the guide runs on its own in a fresh interpreter. It uses synthetic data or the example
data of :mod:`biopsykit.example_data`, which is read from the repository in a source checkout and downloaded once
otherwise.

Where to start
--------------

* Look for the function or class for your data: :doc:`entry_points`.
* Check column names, index, and units: :doc:`data_formats`.
* Update code written for an older version: :doc:`migration`.

.. toctree::
   :maxdepth: 2
   :caption: Basics

   entry_points
   data_formats
   migration

.. toctree::
   :maxdepth: 2
   :caption: Topics

   ecg_pipeline_results
   outlier_detection_chain
   sleep_epochs

Algorithm classes
-----------------

The signal processing algorithms are `tpcp <https://tpcp.readthedocs.io>`_ algorithms, for example those for ECG,
ICG, PEP, and EEG band power:

* The constructor only takes the configuration. ``get_params``, ``set_params``, and ``clone`` read, change, and copy
  it; parameters of nested algorithms are addressed with ``__``.
* The action method (``clean``, ``extract``, ``detect_outlier``, ``correct_outlier``, ``run``) takes the data and
  returns the instance itself.
* Results are attributes with a trailing underscore. Running the action again replaces them; the configuration stays
  unchanged.

.. code-block:: python

   import numpy as np
   import pandas as pd

   from biopsykit.signals.icg.preprocessing import IcgPreprocessingBandpass

   time = np.arange(1000) / 250
   icg = pd.DataFrame({"icg_der": np.sin(2 * np.pi * 5 * time)})

   algorithm = IcgPreprocessingBandpass(method="butterworth")
   other = algorithm.clone().set_params(method="elliptic")

   result = algorithm.clean(icg=icg, sampling_rate_hz=250)
   assert result is algorithm
   assert algorithm.get_params() == {"method": "butterworth"}
   print(algorithm.icg_clean_.head())
