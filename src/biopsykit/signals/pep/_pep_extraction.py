import warnings
from typing import Literal

import numpy as np
import pandas as pd
from typing_extensions import Self

__all__ = ["PepExtraction"]

from biopsykit.signals._base_extraction import HANDLE_MISSING_EVENTS, BaseExtraction, CanHandleMissingEventsMixin
from biopsykit.signals._heartbeat_alignment import _align_to_heartbeat_ids
from biopsykit.utils.dtypes import (
    BPointDataFrame,
    HeartbeatSegmentationDataFrame,
    QPeakDataFrame,
    is_b_point_dataframe,
    is_heartbeat_segmentation_dataframe,
    is_pep_result_dataframe,
    is_q_peak_dataframe,
)
from biopsykit.utils.exceptions import EventExtractionError

NEGATIVE_PEP_HANDLING = Literal["nan", "zero", "keep"]


class PepExtraction(BaseExtraction, CanHandleMissingEventsMixin):
    _action_methods = "extract"

    handle_negative_pep: NEGATIVE_PEP_HANDLING
    pep_results_: pd.DataFrame

    def __init__(
        self,
        handle_negative_pep: NEGATIVE_PEP_HANDLING = "nan",
        handle_missing_events: HANDLE_MISSING_EVENTS = "warn",
    ) -> None:
        self.handle_negative_pep = handle_negative_pep
        super().__init__(handle_missing_events=handle_missing_events)

    def extract(
        self,
        *,
        heartbeats: HeartbeatSegmentationDataFrame,
        q_peak_samples: QPeakDataFrame,
        b_point_samples: BPointDataFrame,
        sampling_rate_hz: float,
    ) -> Self:
        """Compute PEP from Q-peak samples and B-point locations.

        The three tables are matched by their ``heartbeat_id`` index labels, not by their row order. The result
        follows the row order of ``heartbeats``.

        Only the minimal columns of the three dataframe formats are required. The following optional columns are
        used if present:

        * ``heartbeats["rr_interval_sample"]`` (RR interval to the next heartbeat in samples): if absent, the columns
          ``rr_interval_sample``, ``rr_interval_ms`` and ``heart_rate_bpm`` of the result are missing values. They
          are not reconstructed because they cannot be derived reliably from a subset of heartbeats.
        * ``heartbeats["start_time"]``: if present, it is passed through to the column ``heartbeat_start_time`` of
          the result (unit and dtype as in ``heartbeats``); otherwise the result has no such column.
        * ``q_peak_samples["nan_reason"]`` and ``b_point_samples["nan_reason"]``: if absent, the corresponding events
          have no reason. The reason of the B-point takes precedence over the reason of the Q-peak, and
          ``"negative_pep"`` overrides both if negative PEPs are set to NaN or zero.

        Parameters
        ----------
        heartbeats : :class:`~pandas.DataFrame`
            Heartbeat segmentation (``HeartbeatSegmentationDataFrame``)
        q_peak_samples : :class:`~pandas.DataFrame`
            Q-peak samples (``QPeakDataFrame``). Must contain exactly the unique heartbeat IDs of ``heartbeats``.
        b_point_samples : :class:`~pandas.DataFrame`
            B-point samples (``BPointDataFrame``). Must contain exactly the unique heartbeat IDs of ``heartbeats``.
        sampling_rate_hz : float
            Sampling rate of the signals in Hz

        Returns
        -------
        self
            The PEP results are stored in ``pep_results_`` (PEP in samples and in milliseconds)

        Raises
        ------
        :exc:`~biopsykit.utils.exceptions.ValidationError`
            If one of the inputs has an invalid format, if heartbeat IDs are duplicated in one of the tables, or if the
            tables do not contain the same heartbeat IDs (missing or additional IDs)

        """
        is_heartbeat_segmentation_dataframe(heartbeats)
        is_b_point_dataframe(b_point_samples)
        is_q_peak_dataframe(q_peak_samples)
        self._check_valid_missing_handling()
        self._check_valid_handle_pep()
        q_peak_samples = _align_to_heartbeat_ids(
            heartbeats, q_peak_samples, reference_name="heartbeats", other_name="q_peak_samples"
        )
        b_point_samples = _align_to_heartbeat_ids(
            heartbeats, b_point_samples, reference_name="heartbeats", other_name="b_point_samples"
        )

        pep_results = pd.DataFrame(
            index=heartbeats.index,
            columns=[
                "heartbeat_start_sample",
                "heartbeat_end_sample",
                "r_peak_sample",
                "rr_interval_sample",
                "rr_interval_ms",
                "heart_rate_bpm",
                "q_peak_sample",
                "b_point_sample",
                "pep_sample",
                "pep_ms",
                "nan_reason",
            ],
        )

        if heartbeats.empty:
            missing_str = "No heartbeats found, no PEP can be extracted!"
            self.pep_results_ = pep_results
            if self.handle_missing_events == "warn":
                warnings.warn(missing_str)
            elif self.handle_missing_events == "raise":
                raise EventExtractionError(missing_str)
            return self

        if "rr_interval_sample" in heartbeats.columns:
            rr_interval_sample = pd.to_numeric(heartbeats["rr_interval_sample"])
        else:
            rr_interval_sample = pd.Series(np.nan, index=heartbeats.index)
        pep_results = pep_results.assign(
            heartbeat_start_sample=pd.to_numeric(heartbeats["start_sample"]),
            heartbeat_end_sample=pd.to_numeric(heartbeats["end_sample"]),
            r_peak_sample=pd.to_numeric(heartbeats["r_peak_sample"]),
            rr_interval_sample=rr_interval_sample,
            rr_interval_ms=pd.to_numeric(rr_interval_sample / sampling_rate_hz * 1000),
            heart_rate_bpm=pd.to_numeric(60 / (rr_interval_sample / sampling_rate_hz)),
            q_peak_sample=pd.to_numeric(q_peak_samples["q_peak_sample"]),
            b_point_sample=pd.to_numeric(b_point_samples["b_point_sample"]),
            pep_sample=pd.to_numeric(b_point_samples["b_point_sample"] - q_peak_samples["q_peak_sample"]),
        )
        if "start_time" in heartbeats.columns:
            pep_results = pep_results.assign(heartbeat_start_time=heartbeats["start_time"])

        pep_results = pep_results.assign(
            pep_ms=pep_results["pep_sample"] / sampling_rate_hz * 1000,
        )
        pep_results = self._add_invalid_pep_reason(pep_results, q_peak_samples, b_point_samples)
        pep_results = pep_results.astype(
            {
                "heartbeat_start_sample": "Int64",
                "heartbeat_end_sample": "Int64",
                "r_peak_sample": "Int64",
                "rr_interval_sample": "Int64",
                "rr_interval_ms": "Float64",
                "heart_rate_bpm": "Float64",
                "q_peak_sample": "Int64",
                "b_point_sample": "Int64",
                "pep_sample": "Int64",
                "pep_ms": "Float64",
                "nan_reason": "object",
            }
        )

        is_pep_result_dataframe(pep_results)

        self.pep_results_ = pep_results

        return self

    def _add_invalid_pep_reason(
        self,
        pep_results: pd.DataFrame,
        q_peaks: QPeakDataFrame,
        b_points: BPointDataFrame,
    ) -> pd.DataFrame:
        # extract nan_reason from q_peak_samples and add to pep_results
        # (nan_reason is an optional column of the event tables, missing reasons stay missing)
        nan_reason_q_peak = (
            q_peaks["nan_reason"] if "nan_reason" in q_peaks.columns else pd.Series(pd.NA, index=q_peaks.index)
        )
        pep_results = pep_results.assign(nan_reason=nan_reason_q_peak.astype("object"))
        # TODO add option to store multiple nan_reasons in one column?
        # extract nan_reason from b_point_samples
        if "nan_reason" in b_points.columns:
            nan_reason_b_point = b_points["nan_reason"].loc[~b_points["nan_reason"].isna()]
        else:
            nan_reason_b_point = pd.Series(dtype="object")
        # add nan_reason to pep_results
        if not nan_reason_b_point.empty:
            pep_results.loc[nan_reason_b_point.index, "nan_reason"] = nan_reason_b_point

        neg_pep_idx = pep_results["pep_ms"] < 0
        if self.handle_negative_pep == "zero":
            pep_results.loc[neg_pep_idx, ["pep_sample", "pep_ms"]] = 0
            pep_results.loc[neg_pep_idx, "nan_reason"] = "negative_pep"
        elif self.handle_negative_pep == "nan":
            pep_results.loc[neg_pep_idx, ["pep_sample", "pep_ms"]] = pd.NA
            pep_results.loc[neg_pep_idx, "nan_reason"] = "negative_pep"

        return pep_results

    def _check_valid_handle_pep(self):
        if self.handle_negative_pep not in ["nan", "zero", "keep"]:
            raise ValueError(f"Invalid value for 'handle_negative_pep': {self.handle_negative_pep}")
