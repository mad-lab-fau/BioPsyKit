"""Module implementing a base class to represent psychological protocols."""

import json
from collections.abc import Iterable, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import pandas as pd
from tqdm.auto import tqdm

import biopsykit.protocols.plotting as plot
from biopsykit.io import write_pandas_dict_excel
from biopsykit.protocols._utils import _check_sample_times_match, _get_sample_times, _split_rpeak_dict_into_subphases
from biopsykit.saliva.utils import _prepare_sample_order
from biopsykit.signals.ecg._hrv import compute_hrv_from_rpeaks, resolve_hrv_algos
from biopsykit.signals.ecg._rpeak_validation import _validate_sampling_rate_hz
from biopsykit.signals.ecg.hrv_extraction import HrvExtraction
from biopsykit.signals.ecg.outlier_correction import RPeakOutlierCorrectionHrvLipponen2019
from biopsykit.utils._datatype_validation_helper import _assert_file_extension, _assert_is_dtype
from biopsykit.utils._participant_level import DEFAULT_PARTICIPANT_LEVEL, _get_participant_level
from biopsykit.utils._types_internal import T, path_t
from biopsykit.utils.data_processing import (
    add_subject_conditions,
    cut_phases_to_shortest,
    mean_per_subject_dict,
    mean_se_per_phase,
    merge_study_data_dict,
    normalize_to_phase,
    rearrange_subject_data_dict,
    resample_dict_sec,
    select_dict_phases,
    split_dict_into_subphases,
    split_subject_conditions,
)
from biopsykit.utils.dtypes import (
    HeartRateSubjectDataDict,
    SalivaFeatureDataFrame,
    SalivaRawDataFrame,
    SubjectConditionDataFrame,
    SubjectConditionDict,
    SubjectDataDict,
    is_hr_subject_data_dict,
    is_saliva_mean_se_dataframe,
    is_saliva_raw_dataframe,
    is_subject_data_dict,
)
from biopsykit.utils.exceptions import ValidationError


class BaseProtocol:  # pylint:disable=too-many-public-methods
    """Base class representing a psychological protocol and data collected within a study."""

    def __init__(
        self,
        name: str,
        structure: dict[str, Any] | None = None,
        test_times: Sequence[int] | None = None,
        participant_level: str | None = None,
        **kwargs,
    ):
        """Class representing a base class for psychological protocols and data collected within a study.

        The general structure of the protocol can be specified by passing a ``structure`` dict to the constructor of
        ``BaseProtocol``.

        Up to three nested structure levels are supported:

        * 1st level: ``study part``: Different parts of the study, such as: "Preface", "Test",
          and "Questionnaires"
        * 2nd level: ``phase``: Different phases of the psychological protocol that belong to the same *study
          part*, such as: "Preparation", "Stress", "Recovery"
        * 3rd level: ``subphase``: Different subphases that belong to the same *phase*, such as:
          "Baseline", "Arithmetic Task", "Feedback"

        .. note::
            Duration of phases and/or subphases are expected in **seconds**.


        Parameters
        ----------
        name : str
            name of protocol
        structure : dict, optional
            nested dictionary specifying the structure of the protocol.
            Up to three nested structure levels are supported:

            * 1st level: ``study_part``: Different parts of the study, such as: "Preface", "Test",
              and "Questionnaires"
            * 2nd level: ``phase``: Different phases of the psychological protocol that belong to the same *study
              part*, such as: "Preparation", "Stress", "Recovery"
            * 3rd level: ``subphase``: Different subphases that belong to the same *phase*, such as:
              "Baseline", "Arithmetic Task", "Feedback"

            If a study part has no division into finer phases (or a phase has no division into finer subphases) the
            dictionary value can be set to ``None``. If the whole study has no division into different parts, the
            ``structure`` dict can be set to ``None``. Default: ``None``
        test_times : list, optional
            start and end time of psychological test (in minutes) or ``None`` if the protocol has no particular test.
            ``test_times`` is then internally set to [0, 0]. Default: ``None``
        participant_level : str, optional
            name of the index level with participant IDs in the added data and in the computed results or
            ``None`` to use the default name ``participant`` (the former default name ``subject`` is still recognized in
            the added data, but deprecated). Default: ``None``
        **kwargs
            additional parameters to be passed to ``BaseProtocol``, such as:

            * ``saliva_plot_params``: dictionary with parameters to style
              :meth:`~biopsykit.protocols.BaseProtocol.saliva_plot`
            * ``hr_mean_plot_params``: dictionary with parameters to style
              :meth:`~biopsykit.protocols.BaseProtocol.hr_mean_plot`
            * ``hr_ensemble_plot_params``: dictionary with parameters to style
              :meth:`~biopsykit.protocols.BaseProtocol.hr_ensemble_plot`


        Examples
        --------
        >>> from biopsykit.protocols import BaseProtocol
        >>> # Example 1: study with three parts, no finer division into phases
        >>> structure = {
        >>>     "Preface": None,
        >>>     "Test": None,
        >>>     "Questionnaires": None
        >>> }
        >>> BaseProtocol(name="Base", structure=structure)
        >>> # Example 2: study with three parts, all parts have different phases with specific durations
        >>> structure = {
        >>>     "Preface": {"Questionnaires": 240, "Baseline": 60},
        >>>     "Test": {"Preparation": 120, "Test": 240, "Recovery": 120},
        >>>     "Recovery": {"Part1": 240, "Part2": 240}
        >>> }
        >>> BaseProtocol(name="Base", structure=structure)
        >>> # Example 3: only certain study parts have different phases (example: TSST)
        >>> structure = {
        >>>     "Before": None,
        >>>     "TSST": {"Preparation": 300, "Talk": 300, "Math": 300},
        >>>     "After": None
        >>> }
        >>> BaseProtocol(name="Base", structure=structure)
        >>> # Example 4: study with phases and subphases, only certain study parts have different phases (example: MIST)
        >>> structure = {
        >>>     "Before": None,
        >>>     "MIST": {
        >>>         "MIST1": {"BL": 60, "AT": 240, "FB": 120},
        >>>         "MIST2": {"BL": 60, "AT": 240, "FB": 120},
        >>>         "MIST3": {"BL": 60, "AT": 240, "FB": 120}
        >>>     },
        >>>     "After": None
        >>> }
        >>> BaseProtocol(name="Base", structure=structure)

        """
        self.name: str = name
        """Study or protocol name"""

        self.structure: dict[str, Any] = structure
        """Structure of protocol, i.e., whether protocol is divided into different parts, phases, or subphases.

        If protocol is not divided into different parts ``protocol_structure`` is set to ``None``.
        """

        self.participant_level: str | None = participant_level
        """Name of the index level with participant IDs or ``None`` to use the default name ``participant``."""

        self.saliva_types: Sequence[str] = []
        """List of saliva data types present in the study."""

        if test_times is None:
            test_times = [0, 0]
        self.test_times: Sequence[int] = test_times
        """Start and end time of psychological test (in minutes).

        If no psychological test was performed in the protocol ``test_times`` is set to [0, 0].
        """

        self._saliva_sample_order = {}
        self.sample_times: dict[str, Sequence[int]] = {}
        """Dictionary with sample times of saliva samples (in minutes).

        Sample times are either provided explicitly using the ``sample_times`` parameter in
        :meth:`~biopsykit.protocols.BaseProtocol.add_saliva_data` or by extracting it from the saliva data
        (if a ``time`` column is present).
        """

        self.saliva_data: dict[str, SalivaRawDataFrame] = {}
        """Dictionary with saliva data collected during the study.

        Data in :obj:`~biopsykit.utils.dtypes.SalivaRawDataFrame` format can be added using
        :meth:`~biopsykit.protocols.BaseProtocol.add_saliva_data`.
        """

        self.hr_data: dict[str, HeartRateSubjectDataDict] = {}
        """Dictionary with heart rate data collected during the study.
        If the study consists of multiple study parts each part has its own ``HeartRateSubjectDataDict``.
        If the study has no individual study parts (only different phases), the name of the one and only study part
        defaults to ``Study`` (to ensure consistent dictionary structure).

        Data in :obj:`~biopsykit.utils.dtypes.HeartRateSubjectDataDict` format can be added using
        :meth:`~biopsykit.protocols.BaseProtocol.add_hr_data`.
        """

        self.rpeak_data: dict[str, SubjectDataDict] = {}
        """Dictionary with R peak data collected during the study.
        If the study consists of multiple study parts each part has its own ``SubjectDataDict``.
        If the study has no individual study parts (only different phases), the name of the one and only study part
        defaults to ``Study`` (to ensure consistent dictionary structure).

        Data in :obj:`~biopsykit.utils.dtypes.SubjectDataDict` format can be added using
        :meth:`~biopsykit.protocols.BaseProtocol.add_hr_data`.
        """

        self.hr_results: dict[str, pd.DataFrame] = {}
        """Dictionary with heart rate results.

        Dict keys are the identifiers that are specified when computing results from ``hr_data`` using
        :meth:`~biopsykit.protocols.BaseProtocol.compute_hr_results`.
        """

        self.hr_above_baseline_results: dict[str, pd.DataFrame] = {}
        """Dictionary with heart rate above baseline results.

        Dict keys are the identifiers that are specified when computing results from ``hr_data`` using
        :meth:`~biopsykit.protocols.BaseProtocol.compute_hr_above_baseline`.
        """

        self.hrv_results: dict[str, pd.DataFrame] = {}
        """Dictionary with heart rate variability ensemble.

        Dict keys are the identifiers that are specified when computing ensemble from ``rpeak_data`` using
        :meth:`~biopsykit.protocols.BaseProtocol.compute_hrv_results`.
        """

        self.hrv_above_baseline_results: dict[str, pd.DataFrame] = {}
        """Dictionary with heart rate variability above baseline results.

        Dict keys are the identifiers that are specified when computing results from ``rpeak_data`` using
        :meth:`~biopsykit.protocols.BaseProtocol.compute_hrv_above_baseline`.
        """

        self.hr_ensemble: dict[str, dict[str, pd.DataFrame]] = {}
        """Dictionary with merged heart rate data for heart rate ensemble plot.


        Dict keys are the identifiers that are specified when computing ensemble HR data from ``hr_data`` using
        :meth:`~biopsykit.protocols.BaseProtocol.compute_hr_ensemble`.

        See Also
        --------
        :meth:`~biopsykit.protocols.BaseProtocol.hr_ensemble_plot`
            heart rate ensemble plot
        """

        self.saliva_plot_params: dict[str, Any] = kwargs.get("saliva_plot_params", {})
        """Plot parameters for customizing the general `saliva plot` for a specific psychological protocol.

        See Also
        --------
        :meth:`~biopsykit.protocols.BaseProtocol.saliva_plot`
            saliva plot
        """

        self.hr_mean_plot_params: dict[str, Any] = kwargs.get("hr_mean_plot_params", {})
        """Plot parameters for customizing the general `HR mean plot` for a specific psychological protocol.

        See Also
        --------
        :meth:`~biopsykit.protocols.BaseProtocol.hr_mean_plot`
            HR mean plot
        """

        self.hr_ensemble_plot_params: dict[str, Any] = kwargs.get("hr_ensemble_plot_params", {})
        """Plot parameters for customizing the general `HR ensemble plot` for a specific psychological protocol.

        See Also
        --------
        :meth:`~biopsykit.protocols.BaseProtocol.hr_ensemble_plot`
            HR ensemble plot
        """

    def __repr__(self) -> str:
        """Return string representation of Protocol instance.

        Returns
        -------
        str
            string representation of Protocol instance

        """
        return self.__str__()

    def __str__(self) -> str:
        """Return string representation of Protocol instance.

        Returns
        -------
        str
            string representation of Protocol instance

        """
        if len(self.saliva_data) > 0:
            return f"""{self.name}
            Saliva Type(s): {self.saliva_types}
            Saliva Sample Times: {self.sample_times}
            Structure: {self.structure}
            """
        return f"""{self.name}
        Structure: {self.structure}"""

    def to_file(self, file_path: path_t):
        """Serialize ``Protocol`` object and export as file.

        This function converts the basic information of this object (``name``, ``structure``, ``test_times``)
        to a JSON object and saves the serialized object to a JSON file.

        Parameters
        ----------
        file_path : :class:`~pathlib.Path` or str
            file path to export

        """
        # ensure pathlib
        file_path = Path(file_path)
        _assert_file_extension(file_path, ".json")

        to_export = ["name", "structure", "test_times"]
        json_dict = {key: self.__dict__[key] for key in to_export}
        with file_path.open(mode="w+", encoding="utf-8") as fp:
            json.dump(json_dict, fp)

    @classmethod
    def from_file(cls: type[T], file_path: path_t) -> T:
        """Load serialized ``Protocol`` object from file.

        Parameters
        ----------
        file_path : :class:`~pathlib.Path` or str
            file path to export

        Returns
        -------
        instance of :class:`~biopsykit.protocols.BaseProtocol`
            ``Protocol`` instance

        """
        file_path = Path(file_path)
        _assert_file_extension(file_path, ".json")

        with file_path.open(encoding="utf-8") as fp:
            json_dict = json.load(fp)
            return cls(**json_dict)

    def add_saliva_data(
        self,
        saliva_data: SalivaRawDataFrame | dict[str, SalivaRawDataFrame],
        saliva_type: str | Sequence[str] | None = None,
        sample_times: Sequence[int] | dict[str, Sequence[int]] | None = None,
        test_times: Sequence[int] | None = None,
        sample_times_absolute: bool | None = False,
        *,
        order: str | Sequence | None = None,
    ):
        """Add saliva data collected during psychological protocol to ``Protocol`` instance.

        Parameters
        ----------
        saliva_data : :obj:`~biopsykit.utils.dtypes.SalivaRawDataFrame` or dict
            saliva data (or dict of such) to be added to this protocol.
        saliva_type : str or list of str, optional
            saliva type (or list of such) of saliva data. Not needed if ``saliva_data`` is a dictionary, then the
            saliva types are inferred from the dictionary keys.
        sample_times : list of int or dict, optional
            list of sample times in minutes. Sample times are either expected to be provided *relative* to the
            psychological test in the protocol (if present) or as *absolute* sample times. If passed as relative sample
            times (``sample_times_absolute'' is ``False``), a sample collected **directly before** the test should,
            per convention, be denoted as :math:`t = -1` while a sample collected **directly after** the test was
            collected at time point :math`t = 0`.
        test_times : list of int, optional
            list with start and end time of psychological test in minutes. Per convention, the start of the test
            should be at time point :math:`t = 0`. ``test_times`` is also used to compute the **absolute** sample times
        sample_times_absolute : bool, optional
            ``True`` if sample times are provided as absolute time points or ``False`` if sample times
            are provided as relative time points to the psychological test. Default: ``False``

        order : str or list-like, optional
            Sample order as in :func:`~biopsykit.saliva.auc`.

        """
        saliva_data = deepcopy(saliva_data)
        if isinstance(saliva_data, dict):
            saliva_type = list(saliva_data.keys())
        if isinstance(saliva_type, str):
            saliva_type = [saliva_type]

        if test_times is not None:
            self.test_times = test_times

        if saliva_data is not None:
            if not isinstance(sample_times, dict):
                sample_times = dict.fromkeys(saliva_type, sample_times)
            if not isinstance(saliva_data, dict):
                saliva_data = dict.fromkeys(saliva_type, saliva_data)
            orders = {}
            for key, raw_frame in saliva_data.items():
                frame, labels = _prepare_sample_order(raw_frame, order)
                saliva_data[key] = frame
                orders[key] = list(labels)
                if sample_times[key] is None:
                    sample_times[key] = plot._saliva_times_from_data(frame, labels)
            self.sample_times.update(
                _get_sample_times(saliva_data, sample_times, self.test_times, sample_times_absolute)
            )
            self.saliva_data.update(self._add_saliva_data(saliva_data, saliva_type, self.sample_times))
            self._saliva_sample_order = getattr(self, "_saliva_sample_order", {}) | orders
            self.saliva_types = list(self.saliva_data.keys())

    def _add_saliva_data(
        self,
        data: SalivaRawDataFrame | dict[str, SalivaRawDataFrame],
        saliva_type: str | Sequence[str],
        sample_times: Sequence[int] | dict[str, Sequence[int]],
    ) -> SalivaRawDataFrame | dict[str, SalivaRawDataFrame]:
        saliva_data = {}
        if isinstance(data, dict):
            for key, value in data.items():
                saliva_data[key] = self._add_saliva_data(value, key, sample_times[key])
            return saliva_data
        participant_level = _get_participant_level(data, self.participant_level)
        is_raw = is_saliva_raw_dataframe(data, saliva_type, raise_exception=False, participant_level=participant_level)
        is_mse = is_saliva_mean_se_dataframe(data, raise_exception=False)
        if not any([is_mse, is_raw]):
            try:
                is_saliva_raw_dataframe(data, saliva_type, participant_level=participant_level)
                is_saliva_mean_se_dataframe(data)
            except ValidationError as e:
                raise ValidationError(
                    "'data' is expected to be either a SalivaRawDataFrame or a SalivaMeanSeDataFrame! "
                    f"The validation raised the following error:\n\n{e!s}"
                ) from e
        _check_sample_times_match(data, sample_times)
        return data

    def add_hr_data(
        self,
        hr_data: HeartRateSubjectDataDict,
        rpeak_data: SubjectDataDict | None = None,
        study_part: str | None = None,
    ):
        """Add time-series heart rate data collected during psychological protocol to ``Protocol`` instance.

        Parameters
        ----------
        hr_data : :obj:`~biopsykit.utils.dtypes.HeartRateSubjectDataDict`
            dictionary with heart rate data of all subjects collected during the protocol.
        rpeak_data : :obj:`~biopsykit.utils.dtypes.SubjectDataDict`, optional
            dictionary with rpeak data of all subjects collected during the protocol. Needed if heart rate
            variability should be computed. Each dataframe must be a
            :obj:`~biopsykit.utils.dtypes.RPeakResultDataFrame` (e.g., ``rpeaks_`` of
            :class:`~biopsykit.signals.ecg.EcgProcessingPipeline` or ``points_`` of
            :class:`~biopsykit.signals.ecg.event_extraction.RPeakExtractionNeurokit`), i.e., with the columns
            ``r_peak_sample`` and ``rr_interval_ms``. The legacy columns ``R_Peak_Idx`` and ``RR_Interval`` are
            not supported anymore.
        study_part : str, optional
            string indicating to which study part data belongs to or ``None`` if data has no individual study parts.
            Default: ``None``

        """
        is_hr_subject_data_dict(hr_data)
        if study_part is None:
            study_part = "Study"
        self.hr_data[study_part] = deepcopy(hr_data)
        if rpeak_data is not None:
            rpeak_data = deepcopy(rpeak_data)
            is_subject_data_dict(rpeak_data)
            self.rpeak_data[study_part] = rpeak_data

    def compute_hr_results(  # pylint:disable=too-many-branches # noqa: C901
        self,
        result_id: str,
        study_part: str | None = None,
        resample_sec: bool | None = True,
        normalize_to: bool | None = False,
        select_phases: bool | None = False,
        split_into_subphases: bool | None = False,
        mean_per_subject: bool | None = True,
        add_conditions: bool | None = False,
        reindex: bool | None = False,
        params: dict[str, Any] | None = None,
    ):
        """Compute heart rate data results from one study part.

        The different processing steps can be enabled or disabled by setting the function parameters to
        ``True`` or ``False``, respectively. Parameters that are required for a specific processing step can be
        provided in the ``params`` dict. The dict key must match the name of the processing step.

        Parameters
        ----------
        result_id : str
            Result ID, a descriptive name of the results that were computed.
            This ID will also be used as key to store the computed results in the ``hr_results`` dictionary.
        study_part : str, optional
            study part the data which should be processed belongs to or ``None`` if data has no
            individual study parts.
            Default: ``None``
        resample_sec : bool, optional
            ``True`` to apply resampling. Instantaneous heart rate data will then be resampled to 1 Hz.
            Default: ``True``
        normalize_to : bool, optional
            ``True`` to normalize heart rate data per subject. Data will then be the heart rate increase relative to
            the average heart rate in the phase. The name of the phase (or a dataframe containing heart rate
            data to normalize to) is specified in the ``params`` dictionary (key: ``normalize_to``).
            Default: ``False``
        select_phases : bool, optional
            ``True`` to only select specific phases for further processing, ``False`` to use all data from
            ``study_part``. The phases to be selected are specified in the ``params`` dictionary
            (key: ``select_phases``).
            Default: ``False``
        split_into_subphases : bool, optional
            ``True`` to further split phases into subphases, ``False`` otherwise. The subphases are provided as
            dictionary (keys: subphase names, values: subphase durations in seconds) in the ``params`` dictionary
            (key: ``split_into_subphases``).
            Default: ``False``
        mean_per_subject : bool, optional
            ``True`` to compute the mean heart rate per phase (and subphase, if present) for each subject and
            combine results into one dataframe. The resulting index level names of the dataframe can be provided as list
            in the ``params`` dictionary (key: ``mean_per_subject``). By default, the index level names are
            ["participant", "phase"] (see ``participant_level`` of the protocol).
            Default: ``True``
        add_conditions : bool, optional
            ``True`` to add subject conditions to dataframe data. Information on which subject belongs to which
            condition can be provided as :obj:`~biopsykit.utils.dtypes.SubjectConditionDataFrame` or
            :obj:`~biopsykit.utils.dtypes.SubjectConditionDict` in the ``params`` dictionary
            (key: ``add_conditions``).
            Default: ``False``
        reindex : bool, optional
            ``True`` to reindex index levels of the resulting dataframe. Reindex index levels can be provided
            in the ``params`` dictionary as a dictionary with index levels as keys and index orders as values
            (key: ``reindex``).
            Default: ``False``
        params : dict, optional
            dictionary with parameters provided to the different processing steps

        """
        if study_part is None:
            study_part = "Study"
        data_dict = self.hr_data[study_part].copy()

        if params is None:
            params = {}

        if resample_sec:
            data_dict = resample_dict_sec(data_dict)

        if normalize_to:
            param = params.get("normalize_to")
            data_dict = normalize_to_phase(data_dict, param)

        if select_phases:
            param = params.get("select_phases")
            data_dict = select_dict_phases(data_dict, param)

        if split_into_subphases:
            param = params.get("split_into_subphases")
            data_dict = split_dict_into_subphases(data_dict, param)

        if mean_per_subject:
            dict_levels = [self._result_participant_level, "phase"]
            if split_into_subphases:
                dict_levels.append("subphase")
            param = params.get("mean_per_subject", dict_levels)
            data_dict = mean_per_subject_dict(data_dict, param, "heart_rate_bpm")

        if add_conditions:
            param = params.get("add_conditions")
            data_dict = add_subject_conditions(data_dict, param, self._condition_list_level(param))

        if reindex:
            param = params.get("reindex")
            data_dict = BaseProtocol._reindex_df(data_dict, param)

        self.hr_results[result_id] = data_dict

    @property
    def _result_participant_level(self) -> str:
        """Name of the participant level in computed results."""
        return self.participant_level or DEFAULT_PARTICIPANT_LEVEL

    def _available_participant_level(self, data: pd.DataFrame) -> str | None:
        """Return the configured participant level if ``data`` has it, otherwise ``None`` (default names)."""
        return self.participant_level if self.participant_level in data.index.names else None

    def _condition_list_level(self, condition_list: SubjectConditionDataFrame | SubjectConditionDict) -> str | None:
        """Return the participant level of a condition list (``None`` for the default names)."""
        if isinstance(condition_list, pd.DataFrame):
            return self._available_participant_level(condition_list)
        return None

    @staticmethod
    def _reindex_df(data: pd.DataFrame, param: dict[str, Any]) -> pd.DataFrame:
        if not isinstance(param, dict):
            raise TypeError(
                "If 'reindex' is 'True', a dictionary with dataframe levels as keys "
                "and new index orders as values is expected!"
            )
        for level, index_values in param.items():
            data = data.reindex(index_values, level=level)
        return data

    def compute_hrv_results(  # pylint:disable=too-many-branches
        self,
        result_id: str,
        study_part: str | None = None,
        select_phases: bool | None = False,
        split_into_subphases: bool | None = False,
        dict_levels: Sequence[str] | None = None,
        *,
        sampling_rate_hz: float,
        hrv_r_peak_correction_algo: RPeakOutlierCorrectionHrvLipponen2019 | Literal["default"] | None = "default",
        hrv_extraction_algo: HrvExtraction | None = None,
        add_conditions: bool | None = False,
        params: dict[str, Any] | None = None,
    ):
        """Compute heart rate variability ensemble from one study part.

        HRV is computed from the R-peaks in ``rpeak_data`` (see
        :meth:`~biopsykit.protocols.BaseProtocol.add_hr_data`) in the same way as
        :class:`~biopsykit.signals.ecg.EcgProcessingPipeline` does: the R-peaks are first corrected with
        ``hrv_r_peak_correction_algo`` (optional) and HRV parameters are then extracted with ``hrv_extraction_algo``.
        Neither algorithm instance passed to this function is modified.

        Phases with missing values, without R-peaks, or with too few R-peaks for the correction or the configured HRV
        types (see :class:`~biopsykit.utils.exceptions.InsufficientRPeaksError`) result in NaN for this phase. For no
        or too few R-peaks a warning names the subject and phase (the other subjects and phases are computed as
        usual); missing values give NaN without a warning. The NaN
        row has the columns of the configured HRV types, derived from a synthetic reference recording of about 8
        minutes (some nonlinear columns depend on the recording length; columns are aligned across phases and NaN where
        a phase does not provide them). Invalid R-peak data (wrong columns, infinite values, non-increasing samples)
        and an invalid ``sampling_rate_hz`` raise an error that is a :class:`ValueError`.

        The different processing steps can be enabled or disabled by setting the function parameters to
        ``True`` or ``False``, respectively. Parameters that are required for a specific processing step can be
        provided in the ``params`` dict. The dict key must match the name of the processing step.

        Parameters
        ----------
        result_id : str
            Result ID, a descriptive name of the ensemble that were computed.
            This ID will also be used as key to store the computed ensemble in the ``hrv_results`` dictionary.
        study_part : str, optional
            study part the data which should be processed belongs to or ``None`` if data has no
            individual study parts.
            Default: ``None``
        select_phases : bool, optional
            ``True`` to only select specific phases for further processing, ``False`` to use all data from
            ``study_part``. The phases to be selected are specified in the ``params`` dictionary
            (key: ``select_phases``).
            Default: ``False``
        split_into_subphases : bool, optional
            ``True`` to further split phases into subphases, ``False`` otherwise. The subphases are provided as
            dictionary (keys: subphase names, values: subphase durations in seconds) in the ``params`` dictionary
            (key: ``split_into_subphases``).
            Default: ``False``
        dict_levels : list, optional
            list with names of dictionary levels which will also be the index level names of the resulting dataframe
            or ``None`` to use default level names: ["participant", "phase"] (if ``split_into_subphases`` is ``False``)
            or ["participant", "phase", "subphase"] (if ``split_into_subphases`` is ``True``).
        sampling_rate_hz : float
            sampling rate of the ECG signal the R-peaks were extracted from in Hz (keyword-only, required).
        hrv_r_peak_correction_algo : RPeakOutlierCorrectionHrvLipponen2019 or None or "default", optional
            algorithm to correct R-peaks before extracting HRV parameters. ``"default"`` uses
            ``RPeakOutlierCorrectionHrvLipponen2019()``, ``None`` disables the correction.
            Default: ``"default"``
        hrv_extraction_algo : :class:`~biopsykit.signals.ecg.hrv_extraction.HrvExtraction`, optional
            algorithm to extract HRV parameters, e.g., ``HrvExtraction(hrv_types="all")``. ``None`` uses
            ``HrvExtraction()`` (time- and frequency-domain parameters, including ``HRV_MeanHR``).
            Default: ``None``
        add_conditions : bool, optional
            ``True`` to add subject conditions to dataframe data. Information on which subject belongs to which
            condition can be provided as :obj:`~biopsykit.utils.dtypes.SubjectConditionDataFrame` or
            :obj:`~biopsykit.utils.dtypes.SubjectConditionDict` in the ``params`` dictionary
            (key: ``add_conditions``).
            Default: ``False``
        params : dict, optional
            dictionary with parameters provided to the different processing steps.

        Raises
        ------
        EcgProcessingError
            If ``sampling_rate_hz`` is not a finite positive number.
        ValueError
            If ``hrv_extraction_algo`` has an invalid ``hrv_types`` value, or ``hrv_r_peak_correction_algo`` is an
            invalid string.
        ValidationError
            If the R-peaks of a phase are not a valid R-peak result dataframe (columns ``r_peak_sample`` and, with
            correction, ``rr_interval_ms``).

        """
        if study_part is None:
            study_part = "Study"
        if dict_levels is None:
            dict_levels = [self._result_participant_level, "phase"]
            if split_into_subphases:
                dict_levels.append("subphase")

        data_dict = self.rpeak_data[study_part].copy()

        if params is None:
            params = {}
        sampling_rate_hz = _validate_sampling_rate_hz(sampling_rate_hz, "sampling_rate_hz")
        correction, extraction = resolve_hrv_algos(hrv_r_peak_correction_algo, hrv_extraction_algo)

        if select_phases:
            param = params.get("select_phases")
            data_dict = select_dict_phases(data_dict, param)

        if split_into_subphases:
            param = params.get("split_into_subphases")
            data_dict = _split_rpeak_dict_into_subphases(data_dict, param)

        hrv_result = self._compute_hrv_dict(data_dict, sampling_rate_hz, correction, extraction, dict_levels)
        # drop most inner level (comes from neurokit's hrv function and is not needed)
        hrv_result = hrv_result.droplevel(level=-1)

        if add_conditions:
            param = params.get("add_conditions")
            hrv_result = add_subject_conditions(hrv_result, param, self._condition_list_level(param))
        self.hrv_results[result_id] = hrv_result

    def _compute_hrv_dict(
        self,
        rpeak_dict: dict[str, Any],
        sampling_rate_hz: float,
        correction: RPeakOutlierCorrectionHrvLipponen2019 | None,
        extraction: HrvExtraction,
        dict_levels: Sequence[str],
        labels: Sequence[str] = (),
    ) -> pd.DataFrame:
        result_dict = {}
        for key, value in tqdm(list(rpeak_dict.items()), desc=dict_levels[0]):
            _assert_is_dtype(value, (dict, pd.DataFrame))
            # names the subject, phase, ... in warnings, e.g., "participant 'Vp01', phase 'Baseline'"
            key_labels = [*labels, f"{dict_levels[0]} '{key}'"]
            if isinstance(value, dict):
                # nested dictionary
                result_dict[key] = self._compute_hrv_dict(
                    value, sampling_rate_hz, correction, extraction, dict_levels[1:], key_labels
                )
            else:
                result_dict[key] = compute_hrv_from_rpeaks(
                    value, sampling_rate_hz, correction, extraction, label=", ".join(key_labels)
                )

        return pd.concat(result_dict, names=[dict_levels[0]])

    def compute_hr_ensemble(  # pylint:disable=too-many-branches
        self,
        ensemble_id: str,
        study_part: str | None = None,
        resample_sec: bool | None = True,
        normalize_to: bool | None = True,
        select_phases: bool | None = False,
        cut_phases: bool | None = True,
        merge_dict: bool | None = True,
        add_conditions: bool | None = False,
        params: dict[str, Any] | None = None,
    ):
        """Compute heart rate ensemble data from one study part.

        Heart rate ensemble data are time-series data where data from all subjects within one phase
        have the same length and can thus be overlaid as mean ± standard error in a plot.

        The different processing steps can be enabled or disabled by setting the function parameters to
        ``True`` or ``False``, respectively. Parameters that are required for a specific processing step can be
        provided in the ``params`` dict. The dict key must match the name of the processing step.


        Parameters
        ----------
        ensemble_id : str
            ensemble identifier, a descriptive name of the ensemble data that were computed.
            This ID will also be used as key to store the computed ensemble data in the ``hr_ensemble`` dictionary.
        study_part : str, optional
            study part the data which should be processed belongs to or ``None`` if data has no
            individual study parts.
            Default: ``None``
        resample_sec : bool, optional
            ``True`` to apply resampling. Instantaneous heart rate data will then be resampled to 1 Hz.
            Default: ``True``
        normalize_to : bool, optional
            ``True`` to normalize heart rate data per subject. Data will then be the heart rate increase relative to
            the average heart rate in the phase. The name of the phase (or a dataframe containing heart rate
            data to normalize to) is specified in the ``params`` dictionary (key: ``normalize_to``).
            Default: ``False``
        select_phases : bool, optional
            ``True`` to only select specific phases for further processing, ``False`` to use all data from
            ``study_part``. The phases to be selected are specified in the ``params`` dictionary
            (key: ``select_phases``).
            Default: ``False``
        cut_phases : bool, optional
            ``True`` to cut time-series data to shortest duration of a subject in each phase, ``False`` otherwise.
            Default: ``True``
        merge_dict : bool, optional
            ``True`` to convert :obj:`~biopsykit.utils.dtypes.StudyDataDict` into
            :obj:`~biopsykit.utils.dtypes.MergedStudyDataDict`, i.e., merge dictionary data from
            individual subjects into one dataframe for each phase.
            Default: ``True``
        add_conditions : bool, optional
            ``True`` to add subject conditions to dataframe data. Information on which subject belongs to which
            condition can be provided as :obj:`~biopsykit.utils.dtypes.SubjectConditionDataFrame` or
            :obj:`~biopsykit.utils.dtypes.SubjectConditionDict` in the ``params`` dictionary
            (key: ``add_conditions``).
            Default: ``False``
        params : dict, optional
            dictionary with parameters provided to the different processing steps

        See Also
        --------
        :func:`~biopsykit.protocols.plotting.hr_ensemble_plot`
            Heart rate ensemble plot

        """
        if study_part is None:
            study_part = "Study"
        data_dict = self.hr_data[study_part].copy()

        if params is None:
            params = {}

        if resample_sec:
            data_dict = resample_dict_sec(data_dict)

        if normalize_to:
            param = params.get("normalize_to")
            if param is None:
                raise ValueError("When 'normalize_to' is 'True' a phase name must be specified!")
            data_dict = normalize_to_phase(data_dict, param)

        data_dict = rearrange_subject_data_dict(data_dict)

        if select_phases:
            param = params.get("select_phases", data_dict.keys())
            data_dict = {phase: data_dict[phase] for phase in param}

        if cut_phases:
            data_dict = cut_phases_to_shortest(data_dict)

        if merge_dict:
            param = params.get("merge_dict")
            param = param or ["phase", self._result_participant_level]
            data_dict = merge_study_data_dict(data_dict, param)

        if add_conditions:
            param = params.get("add_conditions")
            data_dict = split_subject_conditions(data_dict, param, self._condition_list_level(param))

        self.hr_ensemble[ensemble_id] = data_dict

    def compute_hr_above_baseline(  # pylint:disable=too-many-branches
        self,
        result_id: str,
        baseline_phase: str,
        study_part: str | None = None,
        select_phases: bool | None = False,
        split_into_subphases: bool | None = False,
        add_conditions: bool | None = False,
        params: dict[str, Any] | None = None,
    ):
        """Compute the relative amount of heart rate above a specified baseline.

        The different processing steps can be enabled or disabled by setting the function parameters to
        ``True`` or ``False``, respectively. Parameters that are required for a specific processing step can be
        provided in the ``params`` dict. The dict key must match the name of the processing step.

        Parameters
        ----------
        result_id : str
            Result ID, a descriptive name of the results that were computed.
            This ID will also be used as key to store the computed results in the ``hr_above_baseline_results``
            dictionary.
        baseline_phase : str
            string indicating the name of the phase that should be used as baseline for computing the relative amount
            above the baseline.
        study_part : str, optional
            study part the data which should be processed belongs to or ``None`` if data has no
            individual study parts.
            Default: ``None``
        select_phases : bool, optional
            ``True`` to only select specific phases for further processing, ``False`` to use all data from
            ``study_part``. The phases to be selected are specified in the ``params`` dictionary
            (key: ``select_phases``).
            Default: ``False``
        split_into_subphases : bool, optional
            ``True`` to further split phases into subphases, ``False`` otherwise. The subphases are provided as
            dictionary (keys: subphase names, values: subphase durations in seconds) in the ``params`` dictionary
            (key: ``split_into_subphases``).
            Default: ``False``
        add_conditions : bool, optional
            ``True`` to add subject conditions to dataframe data. Information on which subject belongs to which
            condition can be provided as :obj:`~biopsykit.utils.dtypes.SubjectConditionDataFrame` or
            :obj:`~biopsykit.utils.dtypes.SubjectConditionDict` in the ``params`` dictionary
            (key: ``add_conditions``).
            Default: ``False``
        params : dict, optional
            dictionary with parameters provided to the different processing steps

        """
        if study_part is None:
            study_part = "Study"
        data_dict = self.hr_data[study_part].copy()

        if params is None:
            params = {}

        data_dict = normalize_to_phase(data_dict, baseline_phase)

        if select_phases:
            param = params.get("select_phases")
            data_dict = select_dict_phases(data_dict, param)

        if split_into_subphases:
            param = params.get("split_into_subphases")
            data_dict = split_dict_into_subphases(data_dict, param)

        data_dict = BaseProtocol._compute_hr_above_baseline(data_dict)

        result_data = pd.concat(data_dict, names=[self._result_participant_level]).unstack()

        if add_conditions:
            param = params.get("add_conditions")
            param = param.rename_axis(index=self._result_participant_level)
            result_data = result_data.join(param.set_index("condition", append=True))
            index_levels = result_data.index.names
            result_data = result_data.reorder_levels([index_levels[-1], *index_levels[:-1]])

        self.hr_above_baseline_results[result_id] = result_data

    def compute_hrv_above_baseline(  # pylint:disable=too-many-branches
        self,
        result_id: str,
        baseline_phase: str,
        continuous_hrv_data: SubjectDataDict,
        select_phases: bool | None = False,
        split_into_subphases: bool | None = False,
        add_conditions: bool | None = False,
        hrv_columns: Sequence[str] | None = None,
        params: dict[str, Any] | None = None,
    ):
        """Compute the relative amount of heart rate variability above a specified baseline.

        The different processing steps can be enabled or disabled by setting the function parameters to
        ``True`` or ``False``, respectively. Parameters that are required for a specific processing step can be
        provided in the ``params`` dict. The dict key must match the name of the processing step.

        Parameters
        ----------
        result_id : str
            Result ID, a descriptive name of the results that were computed.
            This ID will also be used as key to store the computed results in the ``hrv_above_baseline_results``
            dictionary.
        baseline_phase : str
            string indicating the name of the phase that should be used as baseline for computing the relative amount
            above the baseline.
        continuous_hrv_data : :obj:`~biopsykit.utils.dtypes.SubjectDataDict`
            dictionary with continuous HRV of all subjects collected during the protocol.
        select_phases : bool, optional
            ``True`` to only select specific phases for further processing, ``False`` to use all data from
            ``study_part``. The phases to be selected are specified in the ``params`` dictionary
            (key: ``select_phases``).
            Default: ``False``
        split_into_subphases : bool, optional
            ``True`` to further split phases into subphases, ``False`` otherwise. The subphases are provided as
            dictionary (keys: subphase names, values: subphase durations in seconds) in the ``params`` dictionary
            (key: ``split_into_subphases``).
            Default: ``False``
        add_conditions : bool, optional
            ``True`` to add subject conditions to dataframe data. Information on which subject belongs to which
            condition can be provided as :obj:`~biopsykit.utils.dtypes.SubjectConditionDataFrame` or
            :obj:`~biopsykit.utils.dtypes.SubjectConditionDict` in the ``params`` dictionary
            (key: ``add_conditions``).
            Default: ``False``
        hrv_columns: list of str
            selected column names for computing or ``None`` to compute relative amount above baseline for all columns.
            Default: ``None``
        params : dict, optional
            dictionary with parameters provided to the different processing steps

        """
        data_dict = deepcopy(continuous_hrv_data)

        if params is None:
            params = {}

        data_dict_baseline = select_dict_phases(data_dict, baseline_phase)

        if select_phases:
            param = params.get("select_phases")
            data_dict = select_dict_phases(data_dict, param)

        if split_into_subphases:
            param = params.get("split_into_subphases")
            data_dict = split_dict_into_subphases(data_dict, param)

        data_dict = BaseProtocol._compute_hrv_above_baseline(data_dict, data_dict_baseline, hrv_columns)

        result_data = pd.concat(data_dict, names=[self._result_participant_level]).unstack()

        if add_conditions:
            param = params.get("add_conditions")
            param = param.rename_axis(index=self._result_participant_level)
            result_data = result_data.join(param.set_index("condition", append=True))
            index_levels = result_data.index.names
            result_data = result_data.reorder_levels([index_levels[-1], *index_levels[:-1]])

        self.hrv_above_baseline_results[result_id] = result_data

    @staticmethod
    def _compute_hr_above_baseline(data_dict: dict[str, dict[str, pd.DataFrame] | pd.DataFrame]):
        result_dict = {}
        for subject_id, hr_data_dict in data_dict.items():
            dict_hr = {}
            for phase, dict_hr_phase in hr_data_dict.items():
                if isinstance(dict_hr_phase, dict):
                    dict_hr_subphase = {}
                    for subphase, df_hr in dict_hr_phase.items():
                        hr_above_bl = (df_hr > 0).sum() / len(df_hr) * 100
                        dict_hr_subphase[subphase] = hr_above_bl
                    dict_hr[phase] = pd.concat(dict_hr_subphase, names=["subphase"])
                else:
                    hr_above_bl = (dict_hr_phase > 0).sum() / len(dict_hr_phase) * 100
                    dict_hr[phase] = hr_above_bl

            result_dict[subject_id] = pd.concat(dict_hr, names=["phase"])
        return result_dict

    @staticmethod
    def _compute_hrv_above_baseline(
        data_dict: dict[str, dict[str, pd.DataFrame] | pd.DataFrame],
        data_dict_baseline: dict[str, dict[str, pd.DataFrame] | pd.DataFrame],
        hrv_columns: Sequence[str] | None = None,
    ):
        result_dict = {}
        for subject_id, hrv_data_dict in data_dict.items():
            dict_hrv = {}
            hrv_baseline = data_dict_baseline[subject_id]
            hrv_baseline = next(iter(hrv_baseline.values()))
            if hrv_columns is None:
                hrv_columns = hrv_baseline.columns
            hrv_baseline = hrv_baseline[hrv_columns]

            for phase, dict_hrv_phase in hrv_data_dict.items():
                if isinstance(dict_hrv_phase, dict):
                    dict_hrv_subphases = {}
                    for subphase, df_hrv in dict_hrv_phase.items():
                        df_hrv_slice = df_hrv[hrv_columns]
                        hrv_above_bl = (df_hrv_slice > hrv_baseline.mean()).sum() / len(df_hrv_slice) * 100
                        dict_hrv_subphases[subphase] = hrv_above_bl
                    dict_hrv[phase] = pd.concat(dict_hrv_subphases, names=["subphase"])
                else:
                    hrv_above_bl = (dict_hrv_phase > hrv_baseline.mean()).sum() / len(dict_hrv_phase) * 100
                    dict_hrv[phase] = hrv_above_bl

            result_dict[subject_id] = pd.concat(dict_hrv, names=["phase"])
        return result_dict

    def add_hr_results(self, result_id: str, results: pd.DataFrame):
        """Add existing heart rate processing ensemble.

        Parameters
        ----------
        result_id : str
            identifier of result parameters used to store dataframe in ``hr_results`` dictionary.
        results : :class:`~pandas.DataFrame`
            dataframe with computed heart rate processing ensemble

        """
        _assert_is_dtype(results, pd.DataFrame)
        results = deepcopy(results)
        self.hr_results[result_id] = results

    def get_hr_results(self, result_id: str) -> pd.DataFrame:
        """Return heart rate processing results.

        Heart rate results can be computed by calling :meth:`~biopsykit.protocols.BaseProtocol.compute_hr_results`.

        Parameters
        ----------
        result_id : str
            identifier of result parameters specified when computing results via
            :meth:`~biopsykit.protocols.BaseProtocol.compute_hr_results`

        Returns
        -------
        :class:`~pandas.DataFrame`
            heart rate processing results

        """
        return self.hr_results.get(result_id, None)

    def add_hrv_results(self, result_id: str, results: pd.DataFrame):
        """Add existing heart rate variability processing ensemble.

        Parameters
        ----------
        result_id : str
            identifier of result parameters used to store dataframe in ``hrv_results`` dictionary
        results : :class:`~pandas.DataFrame`
            dataframe with computed heart rate variability processing ensemble

        """
        results = deepcopy(results)
        self.hrv_results[result_id] = results

    def export_hr_results(self, base_path: path_t, prefix: str | None = None):
        """Export all heart rate results to csv files.

        Parameters
        ----------
        base_path : :class:`~pathlib.Path` or str
            folder path to export all heart rate result files to
        prefix : str, optional
            prefix to add to file name or ``None`` to use ``name`` attribute (in lowercase) as prefix

        """
        self._export_results(base_path, prefix, self.hr_results)

    def export_hr_above_baseline_results(self, base_path: path_t, prefix: str | None = None):
        """Export all heart rate above baseline results to csv files.

        Parameters
        ----------
        base_path : :class:`~pathlib.Path` or str
            folder path to export all heart rate above baseline result files to
        prefix : str, optional
            prefix to add to file name or ``None`` to use ``name`` attribute (in lowercase) as prefix

        """
        self._export_results(base_path, prefix, self.hr_above_baseline_results)

    def export_hr_ensemble(self, base_path: path_t, prefix: str | None = None):
        """Export all heart rate ensemble data to Excel files.

        Parameters
        ----------
        base_path : :class:`~pathlib.Path` or str
            folder path to export all heart rate ensemble files to
        prefix : str, optional
            prefix to add to file name or ``None`` to use ``name`` attribute (in lowercase) as prefix

        """
        self._export_ensemble(base_path, prefix, self.hr_ensemble)

    def export_hrv_results(self, base_path: path_t, prefix: str | None = None):
        """Export all heart rate variability results to csv files.

        Parameters
        ----------
        base_path : :class:`~pathlib.Path` or str
            folder path to export all heart rate variability result files to
        prefix : str, optional
            prefix to add to file name or ``None`` to use ``name`` attribute (in lowercase) as prefix

        """
        self._export_results(base_path, prefix, self.hrv_results)

    def export_hrv_above_baseline_results(self, base_path: path_t, prefix: str | None = None):
        """Export all heart rate variability above baseline results to csv files.

        Parameters
        ----------
        base_path : :class:`~pathlib.Path` or str
            folder path to export all heart rate variability above baseline result files to
        prefix : str, optional
            prefix to add to file name or ``None`` to use ``name`` attribute (in lowercase) as prefix

        """
        self._export_results(base_path, prefix, self.hrv_above_baseline_results)

    def _export_results(self, base_path: path_t, prefix: str, result_dict: dict[str, pd.DataFrame]):
        # ensure pathlib
        base_path = Path(base_path)
        if not base_path.is_dir():
            raise ValueError("'base_path' must be a directory!")
        if prefix is None:
            prefix = self.name.lower().replace(" ", "_")
        for key, data in result_dict.items():
            file_name = f"{prefix}_{key}.csv"
            data.to_csv(base_path.joinpath(file_name))

    def _export_ensemble(self, base_path: path_t, prefix: str, result_dict: dict[str, dict[str, pd.DataFrame]]):
        # ensure pathlib
        base_path = Path(base_path)
        if not base_path.is_dir():
            raise ValueError("'base_path' must be a directory!")
        if prefix is None:
            prefix = self.name.lower().replace(" ", "_")
        for key, data in result_dict.items():
            file_name = f"{prefix}_{key}.xlsx"
            write_pandas_dict_excel(data, base_path.joinpath(file_name))

    def get_hrv_results(self, result_id: str) -> pd.DataFrame:
        """Return heart rate variability processing ensemble.

        Heart rate variability ensemble can be computed by calling
        :meth:`~biopsykit.protocols.BaseProtocol.compute_hrv_results`.

        Parameters
        ----------
        result_id : str
            identifier of result parameters specified when computing ensemble via
            :meth:`~biopsykit.protocols.BaseProtocol.compute_hrv_results`

        Returns
        -------
        :class:`~pandas.DataFrame`
            heart rate variability processing ensemble

        """
        return self.hrv_results.get(result_id, None)

    def add_hr_ensemble(self, ensemble_id: str, ensemble: dict[str, pd.DataFrame]):
        """Add existing heart rate ensemble data.

        Parameters
        ----------
        ensemble_id : str
            identifier of ensemble parameters used to store dictionary in ``hr_ensemble`` dictionary
        ensemble : :class:`~biopsykit.utils.dtypes.MergedStudyDataDict`
            ensemble data as ``MergedStudyDataDict``

        """
        _assert_is_dtype(ensemble, dict)
        ensemble = deepcopy(ensemble)
        self.hr_ensemble[ensemble_id] = ensemble

    def get_hr_ensemble(self, ensemble_id: str):
        """Return heart rate ensemble data.

        Parameters
        ----------
        ensemble_id : str
            identifier of ensemble parameters specified when computing ensemble parameters via
            :meth:`~biopsykit.protocols.BaseProtocol.compute_hr_ensemble`

        Returns
        -------
        :class:`~pandas.DataFrame`
            heart rate ensemble ensemble

        """
        return self.hr_ensemble.get(ensemble_id, None)

    def saliva_plot(
        self,
        saliva_type: str | Sequence[str] | None = "cortisol",
        **kwargs,
    ) -> tuple[plt.Figure, plt.Axes] | None:
        """Plot saliva data during psychological protocol as mean ± standard error.

        Parameters
        ----------
        saliva_type : {"cortisol", "amylase", "il6", "crp", "progesterone", "estradiol"}, optional
            saliva type to be plotted. If a dict is passed and ``saliva_type`` is ``None``
            the saliva types are inferred from dict keys. Default: ``cortisol``
        **kwargs
            additional parameters to be passed to :func:`~biopsykit.protocols.plotting.saliva_plot`.


        Returns
        -------
        fig : :class:`matplotlib.figure.Figure`
            figure object
        ax : :class:`matplotlib.axes.Axes`
            axes object

        See Also
        --------
        :func:`~biopsykit.protocols.plotting.saliva_plot`
            Plot saliva data during a psychological protocol

        """
        if len(self.saliva_types) == 0:
            raise ValueError("No saliva data to plot!")

        for key, val in self.saliva_plot_params.items():
            kwargs.setdefault(key, val)

        if isinstance(saliva_type, str):
            saliva_type = [saliva_type]

        data = {key: self.saliva_data[key] for key in saliva_type}
        sample_times = {key: self.sample_times[key] for key in saliva_type}

        stored_order = getattr(self, "_saliva_sample_order", {})
        requested_order = kwargs.get("order")
        if requested_order is not None:
            for key, frame in data.items():
                if key in stored_order:
                    _, labels = _prepare_sample_order(frame, requested_order)
                    times_by_label = dict(zip(stored_order[key], sample_times[key], strict=True))
                    sample_times[key] = [times_by_label[label] for label in labels]
        else:
            kwargs["order"] = stored_order or None
        return plot.saliva_plot(
            data=data,
            saliva_type=None,
            sample_times=sample_times,
            test_times=self.test_times,
            sample_times_absolute=True,
            participant_level=self.participant_level,
            **kwargs,
        )

    @staticmethod
    def saliva_plot_combine_legend(fig: plt.Figure, ax: plt.Axes, saliva_types: Sequence[str], **kwargs):
        """Combine multiple legends of :func:`~biopsykit.protocols.plotting.saliva_plot` into one legend outside plot.

        If data from multiple saliva types are combined into one plot (e.g., by calling
        :func:`~biopsykit.protocols.plotting.saliva_plot` on the same plot twice) then two separate legend are created.
        This function can be used to combine the two legends into one.


        Parameters
        ----------
        fig : :class:`~matplotlib.figure.Figure`
            figure object
        ax : :class:`~matplotlib.axes.Axes`
            axes object
        saliva_types : list
            list of saliva types in plot
        **kwargs
            additional arguments to customize plot that are passed to
            :func:`~biopsykit.protocols.plotting.saliva_plot_combine_legend`

        """
        return plot.saliva_plot_combine_legend(fig=fig, ax=ax, saliva_types=saliva_types, **kwargs)

    def saliva_feature_boxplot(
        self,
        x: str,
        saliva_type: str,
        feature: str | None = None,
        stats_kwargs: dict | None = None,
        **kwargs,
    ) -> tuple[plt.Figure, plt.Axes]:
        """Draw a boxplot with significance brackets, specifically designed for saliva features.

        This is a wrapper of :func:`~biopsykit.protocols.plotting.saliva_feature_boxplot` that directly uses the
        saliva data added to this ``Protocol`` instance.

        Parameters
        ----------
        x : str
            column of x axis in ``data``
        saliva_type : str
            type of saliva data to plot
        feature : str, optional
            name of feature to plot or ``None``
        stats_kwargs : dict, optional
            dictionary with arguments for significance brackets
        **kwargs
            additional arguments that are passed to :func:`~biopsykit.protocols.plotting.saliva_feature_boxplot`


        Returns
        -------
        fig : :class:`matplotlib.figure.Figure`
            figure object
        ax : :class:`matplotlib.axes.Axes`
            axes object


        See Also
        --------
        :func:`~biopsykit.protocols.plotting.saliva_feature_boxplot`
            plot saliva features as boxplot without ``Protocol`` instance
        :func:`~biopsykit.plotting.feature_boxplot`
            plot features as boxplot

        """
        # TODO: add support for computing saliva features
        return plot.saliva_feature_boxplot(
            self.saliva_data[saliva_type],
            x,
            saliva_type,
            feature,
            stats_kwargs,
            participant_level=self.participant_level,
            **kwargs,
        )

    @staticmethod
    def saliva_multi_feature_boxplot(
        data: SalivaFeatureDataFrame,
        saliva_type: str,
        features: Sequence[str] | dict[str, str | Sequence[str]],
        hue: str | None = None,
        stats_kwargs: dict | None = None,
        **kwargs,
    ) -> tuple[plt.Figure, Iterable[plt.Axes]]:
        """Draw multiple features as boxplots with significance brackets, specifically designed for saliva features.

        This is a wrapper of :func:`~biopsykit.protocols.plotting.saliva_multi_feature_boxplot`.

        Parameters
        ----------
        data : :class:`~biopsykit.utils.dtypes.SalivaFeatureDataFrame`
            saliva feature dataframe
        saliva_type : str
            type of saliva data to plot
        hue : str, optional
            column name of grouping variable. Default: ``None``
        features : list of str or dict of str
            features to plot. If ``features`` is a list, each entry must correspond to one feature category in the
            index level specified by ``group``. A separate subplot will be created for each feature.
            If similar features (i.e., different `slope` or `AUC` parameters) should be combined into one subplot,
            ``features`` can be provided as dictionary.
            Then, the dict keys specify the feature category (a separate subplot will be created for each category)
            and the dict values specify the feature (or list of features) that are combined into the subplots.
        stats_kwargs : dict, optional
            nested dictionary with arguments for significance brackets.
            See :func:`~biopsykit.plotting.feature_boxplot` for further information


        Returns
        -------
        fig : :class:`matplotlib.figure.Figure`
            figure object
        axs : list of :class:`matplotlib.axes.Axes`
            list of subplot axes objects


        See Also
        --------
        :func:`~biopsykit.protocols.plotting.saliva_multi_feature_boxplot`
            plot multiple saliva features as boxplots without instantiating a ``Protocol`` instance
        :func:`~biopsykit.stats.StatsPipeline`
            class to create statistical analysis pipelines and get parameter for plotting significance brackets

        """
        return plot.saliva_multi_feature_boxplot(data, saliva_type, features, hue, stats_kwargs, **kwargs)

    def hr_ensemble_plot(
        self, ensemble_id: str, subphases: dict[str, dict[str, int]] | None = None, **kwargs
    ) -> tuple[plt.Figure, plt.Axes]:
        r"""Draw heart rate ensemble plot.

        Parameters
        ----------
        ensemble_id : str
            identifier of the ensemble data to be plotted.
            Ensemble data needs to be computed using :meth:`~biopsykit.protocols.BaseProtocol.compute_hr_ensemble`
            first
        subphases : dict, optional
            dictionary with phases (keys) and subphases (values - dict with subphase names and subphase durations) or
            ``None`` if no subphases are present. Default: ``None``
        **kwargs : dict, optional
            additional parameters to be passed to :func:`~biopsykit.protocols.plotting.hr_ensemble_plot` for
            plot configuration, such as:

            * ``ax``: pre-existing axes for the plot. Otherwise, a new figure and axes object is created and returned.
            * ``palette``: color palette to plot data from different phases. If ``palette`` is a str then it is
              assumed to be the name of a ``fau_colors`` palette (``fau_colors.cmaps._fields``).
            * ``figsize``: tuple specifying figure dimensions
            * ``ensemble_alpha``: transparency value for ensemble plot errorband (around mean). Default: 0.3
            * ``background_alpha``: transparency value for background spans (if subphases are present). Default: 0.2
            * ``linestyle``: list of line styles for ensemble plots. Must match the number of phases to plot
            * ``phase_text``: string pattern to customize phase name shown in legend with placeholder for subphase name.
              Default: "{}"

            To style axes:

            * ``is_relative``: boolean indicating whether heart rate data is relative (in % relative to baseline)
              or absolute (in bpm). Default: ``True``
            * ``xlabel``: label of x axis. Default: ":math:`Time [s]`"
            * ``xaxis_minor_tick_locator``: locator object to style x axis minor ticks. Default: 60 sec
            * ``ylabel``: label of y axis. Default: ":math:`\Delta HR [\%]`"
            * ``ylims``: y axis limits. Default: ``None`` to automatically infer limits

            To style the annotations at the end of each phase:

            * ``end_phase_text``: string pattern to customize text at the end of phase with placeholder for phase name.
              Default: "{}"
            * ``end_phase_line_color``: line color of vertical lines used to indicate end of phase. Default: "#e0e0e0"
            * ``end_phase_line_width``: line width of vertical lines used  to indicate end of phase. Default: 2.0

            To style legend:

            * ``legend_loc``: location of legend. Default: "lower right"
            * ``legend_bbox_to_anchor``: box that is used to position the legend in conjunction with ``legend_loc``


        Returns
        -------
        fig : :class:`matplotlib.figure.Figure`
            figure object
        ax : :class:`matplotlib.axes.Axes`
            axes object


        See Also
        --------
        :meth:`~biopsykit.protocols.BaseProtocol.compute_hr_ensemble`
            compute heart rate ensemble data
        :func:`~biopsykit.protocols.plotting.hr_ensemble_plot`
            Heart rate ensemble plot

        """
        data = self.hr_ensemble[ensemble_id]
        kwargs.update(self.hr_ensemble_plot_params)
        return plot.hr_ensemble_plot(data=data, subphases=subphases, **kwargs)

    def hr_mean_plot(
        self,
        result_id: str,
        **kwargs,
    ) -> tuple[plt.Figure, plt.Axes]:
        r"""Plot course of heart rate as mean ± standard error over phases (and subphases) of a psychological protocol.

        The correct plot is automatically inferred from the provided data:

        * only ``phase`` index level: plot phases over x axis
        * ``phase`` and ``subphase`` index levels: plot subphases over x axis, highlight phases as vertical spans
        * additionally: ``condition`` level: plot data of different conditions individually
          (corresponds to ``hue`` parameter in :func:`biopsykit.plotting.lineplot`)


        Parameters
        ----------
        result_id : str
            identifier of the heart rate result data to be plotted
        **kwargs
            additional parameters to be passed to :func:`~biopsykit.protocols.plotting.hr_mean_plot` for
            plot configuration, such as:

            * ``ax``: pre-existing axes for the plot. Otherwise, a new figure and axes object is created
              and returned.
            * ``figsize``: tuple specifying figure dimensions
            * ``palette``: color palette to plot data from different conditions. If ``palette`` is a str then it is
              assumed to be the name of a ``fau_colors`` palette (``fau_colors.cmaps._fields``).
            * ``is_relative``: boolean indicating whether heart rate data is relative (in % relative to baseline)
              or absolute (in bpm). Default: ``False``
            * ``order``: list specifying the order of categorical values (i.e., conditions) along the x axis.
            * ``x_offset``: offset value to move different groups along the x axis for better visualization.
              Default: 0.05
            * ``xlabel``: label of x axis. Default: "Subphases" (if subphases are present)
              or "Phases" (if only phases are present)
            * ``ylabel``: label of y axis. Default: ":math:`\Delta HR [%]`"
            * ``ylims``: list to manually specify y axis limits, float to specify y axis margin
              (see :meth:`~matplotlib.Axes.margin()` for further information), or ``None`` to automatically infer
              y axis limits
            * ``marker``: string or list of strings to specify marker style.
              If ``marker`` is a string, then marker of each line will have the same style.
              If ``marker`` is a list, then marker of each line will have a different style.
            * ``linestyle``: string or list of strings to specify line style.
              If ``linestyle`` is a string, then each line will have the same style.
              If ``linestyle`` is a list, then each line will have a different style.


        Returns
        -------
        fig : :class:`matplotlib.figure.Figure`
            figure object
        ax : :class:`matplotlib.axes.Axes`
            axes object


        See Also
        --------
        :func:`~biopsykit.protocols.plotting.hr_mean_plot`
            Plot heart rate data as lineplot with mean and standard error
        :func:`~biopsykit.plotting.lineplot`
            Plot generic data as lineplot with mean and standard error

        """
        data = self.hr_results[result_id]
        data = mean_se_per_phase(data, self._available_participant_level(data))
        kwargs.update(self.hr_mean_plot_params)
        return plot.hr_mean_plot(data=data, **kwargs)
