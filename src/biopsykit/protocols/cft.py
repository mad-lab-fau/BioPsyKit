"""Module representing the Cold Face Test (CFT) protocol."""

import datetime
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import matplotlib.patches as mpatch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from fau_colors import colors_all
from tpcp import Algorithm, Parameter
from typing_extensions import Self

from biopsykit.protocols import BaseProtocol
from biopsykit.signals.ecg.plotting import hr_plot
from biopsykit.utils._types_internal import str_t
from biopsykit.utils.exceptions import FeatureComputationError

__all__ = ["CFT", "CftFeatureExtraction", "heart_rate_to_heartbeats"]


@dataclass(frozen=True)
class _Interval:
    """Beats of an interval: certain members and beats with a missing time that may belong to it."""

    members: pd.DataFrame
    unknown: np.ndarray
    leading_unknown: bool
    trailing_unknown: bool
    start_idx: int | None


@dataclass(frozen=True)
class _CftRecording:
    baseline_hr: float
    cft_start_idx: float
    exposure: _Interval | None
    poly: _Interval | None


def _membership(times: pd.Series, start: pd.Timestamp | pd.Timedelta, end: pd.Timestamp | pd.Timedelta | None):
    """Classify heartbeats for the half-open interval ``[start, end)`` (``end=None``: open end).

    Returns ``1`` (member), ``0`` (not a member) and ``-1`` (unknown) per heartbeat. Heartbeats with an observed time
    are classified by their time. A heartbeat with a missing time lies strictly between the nearest observed times
    before and after it (chronological order): it is a member if both neighbours bound it inside the interval, not a
    member if the neighbours bound it outside, and unknown otherwise. No time is invented for it.
    """
    code = ((times >= start) & ((times < end) if end is not None else True)).to_numpy().astype(int)
    missing = times.isna().to_numpy()
    if not missing.any():
        return code
    before, after = times.ffill(), times.bfill()  # observed neighbours, NaT if there is none
    inside = (before >= start).to_numpy()
    outside = (after <= start).to_numpy()
    if end is not None:
        inside &= (after <= end).to_numpy()
        outside |= (before >= end).to_numpy()
    code[missing] = np.where(inside, 1, np.where(outside, 0, -1))[missing]
    return code


class CftFeatureExtraction(Algorithm):
    """Extract Cold Face Test features from heartbeat-level heart-rate data.

    Input is heartbeat-level data of one or more recordings with the columns ``r_peak_time`` (datetimes or
    timedeltas) and ``heart_rate_bpm``. Use :func:`~biopsykit.protocols.cft.heart_rate_to_heartbeats` to convert a
    time-indexed heart rate series. The :class:`~biopsykit.protocols.CFT` protocol methods compute the same features
    for one recording with the same input format and interval convention.

    **Missing data.** Heartbeats are never dropped silently and no time is invented. A heartbeat with a missing
    ``r_peak_time`` lies between the nearest observed times before and after it (rows are chronological), which bounds
    the intervals it can belong to:

    * Baseline membership unknown: ``baseline_hr`` and all features that use it (onset, ``peak_brady_bpm``,
      ``peak_brady_percent``, ``peak_brady_slope``, mean bradycardia values relative to baseline) are NaN; features
      that do not use it (e.g., ``mean_hr_bpm``, peak time and latency, polynomial fit) are computed.
    * Exposure membership unknown before the first certain exposure beat: all exposure features and ``cft_start_idx``
      are NaN. Unknown beats after the last certain exposure beat: mean, peak, and polynomial fit are NaN, the onset
      is computed from the certain beats (NaN if there is none).
    * A beat without time inside the exposure counts with its heart rate. Its own time features (onset time and
      latency, peak time and latency, slopes) are NaN and so is the polynomial fit.
    * A missing time of the first heartbeat (the time origin) makes all relative bounds unknown: every feature of
      that group is NaN, other groups are unaffected.

    Missing *heart rates* are not handled specially (pre-existing behavior): the baseline and exposure means ignore
    NaN values (a baseline of ``[100, NaN]`` is 100), the minimum ignores them, and the polynomial fit uses only the
    finite values. Infinite or non-increasing observed times are not validated by this algorithm.

    All phase offsets are relative to the first ``r_peak_time`` in each group. The baseline is
    ``[start_baseline_sec, start_baseline_sec + duration_baseline_sec)``. Exposure starts immediately after
    baseline and lasts ``duration_cft_sec``. Both intervals include their start and exclude their end, so an
    exposure beat never contributes to baseline. Baseline is the arithmetic mean of the baseline beats.

    Bradycardia features use exposure beats only. The polynomial fit additionally uses the following
    ``duration_recovery_sec`` seconds of recovery, with time zero at the configured exposure start. Onset and
    peak latencies are in seconds from that same start, including when it falls between heartbeats.

    Parameters
    ----------
    start_baseline_sec : int, optional
        Offset of baseline from the first heartbeat in each group. Default: 0.
    duration_baseline_sec : int, optional
        Baseline duration. If zero, use the first exposure beat as baseline, subject to ``error_handling``.
        Default: 0.
    duration_cft_sec : int, optional
        Positive exposure duration. Default: 120.
    duration_recovery_sec : int, optional
        Recovery duration to include in the polynomial fit only. Default: 0.
    group_level : str or sequence of str
        Index levels defining independently processed recordings. Heartbeat rows must be in chronological order.
    error_handling : {"warn", "raise", "ignore"}, optional
        Handling of a zero-length baseline. Unusable baseline/exposure data always raise
        :class:`~biopsykit.utils.exceptions.FeatureComputationError`. Default: "warn".
    cft_parameter : sequence of str, optional
        Features to compute: ``"cft_onset"``, ``"peak_bradycardia"``, ``"mean_bradycardia"``, and ``"poly_fit"``.
        All are selected by default. Polynomial fitting requires at least three distinct valid beat times.

    Attributes
    ----------
    output_ : pandas.DataFrame
        One row per group. ``cft_start_idx`` is the positional index of the first exposure beat within that group.
        Missing onsets retain their result columns with NaN values.
    """

    _action_methods = ("extract",)

    start_baseline_sec: Parameter[int]
    duration_baseline_sec: Parameter[int]
    duration_cft_sec: Parameter[int]
    duration_recovery_sec: Parameter[int]

    group_level: Parameter[str_t]

    error_handling: Parameter[str]

    CFT_PARAMETERS: ClassVar[tuple[str, ...]] = ("cft_onset", "peak_bradycardia", "mean_bradycardia", "poly_fit")
    FEATURE_COLUMNS: ClassVar[dict[str, tuple[str, ...]]] = {
        "cft_onset": (
            "onset_time",
            "onset_latency",
            "onset_idx",
            "onset_hr",
            "onset_hr_percent",
            "onset_slope",
        ),
        "peak_bradycardia": (
            "peak_brady_time",
            "peak_brady_latency",
            "peak_brady_idx",
            "peak_brady_bpm",
            "peak_brady_percent",
            "peak_brady_slope",
        ),
        "mean_bradycardia": ("mean_hr_bpm", "mean_brady_bpm", "mean_brady_percent"),
        "poly_fit": ("poly_fit_a0", "poly_fit_a1", "poly_fit_a2"),
    }

    cft_parameter: Parameter[Sequence[str]]

    output_: pd.DataFrame

    def __init__(
        self,
        *,
        start_baseline_sec: int = 0,
        duration_baseline_sec: int = 0,
        duration_cft_sec: int = 120,
        duration_recovery_sec: int = 0,
        group_level: str_t,
        error_handling: str = "warn",
        cft_parameter: Sequence[str] = CFT_PARAMETERS,
    ):
        self.start_baseline_sec = start_baseline_sec
        self.duration_baseline_sec = duration_baseline_sec
        self.duration_cft_sec = duration_cft_sec
        self.duration_recovery_sec = duration_recovery_sec
        self.group_level = group_level
        self.error_handling = error_handling
        self.cft_parameter = cft_parameter

    def extract(self, data: pd.DataFrame) -> Self:
        """Compute CFT features for each group in the input dataframe."""
        self._validate_parameters()
        if data.empty:
            raise FeatureComputationError("No heartbeat data were provided.")
        group_level = [self.group_level] if isinstance(self.group_level, str) else list(self.group_level)
        out_dict = {}
        for key, df in data.groupby(group_level):
            out_dict[key] = self._compute_cft_parameter(df)

        with warnings.catch_warnings():
            # groups whose features are all NaN (unknown time origin) must not change the dtypes of the other groups
            warnings.filterwarnings("ignore", message="The behavior of DataFrame concatenation", category=FutureWarning)
            out = pd.concat(out_dict, names=group_level)
        out = out.droplevel(-1)

        self.output_ = out
        return self

    def _validate_parameters(self) -> None:
        for name in ("start_baseline_sec", "duration_baseline_sec", "duration_cft_sec", "duration_recovery_sec"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0 or (name == "duration_cft_sec" and value == 0):
                raise ValueError(
                    f"Invalid {name}: {value}. Durations/offsets must be nonnegative and CFT duration positive."
                )
        if self.error_handling not in ("warn", "raise", "ignore"):
            raise ValueError("error_handling must be 'warn', 'raise', or 'ignore'.")
        if isinstance(self.cft_parameter, str) or any(name not in self.CFT_PARAMETERS for name in self.cft_parameter):
            raise ValueError(f"cft_parameter must be a sequence of feature names from {self.CFT_PARAMETERS}.")

    def _compute_cft_parameter(self, data: pd.DataFrame) -> pd.DataFrame:
        recording = self._prepare_recording(data)
        out_dict = {"baseline_hr": recording.baseline_hr, "cft_start_idx": recording.cft_start_idx}
        for parameter in self.cft_parameter:
            out_dict.update(self._parameter_features(parameter, recording))
        return pd.DataFrame([out_dict])

    def _prepare_recording(self, data: pd.DataFrame, hr_baseline: float | None = None) -> "_CftRecording":
        """Select baseline and exposure of one recording, taking heartbeats with a missing time into account."""
        if pd.isna(data["r_peak_time"].iloc[0]):
            # The time origin is unknown, so all relative interval bounds are unknown.
            return _CftRecording(
                baseline_hr=np.nan if hr_baseline is None else hr_baseline,
                cft_start_idx=np.nan,
                exposure=None,
                poly=None,
            )
        if hr_baseline is None:
            hr_baseline = self._baseline_hr(data)
        exposure = self._select_interval(data)
        if exposure.members.empty and not exposure.unknown.size:
            raise FeatureComputationError("No heartbeats found in the configured CFT interval.")
        poly = self._select_interval(data, include_recovery=True) if self.duration_recovery_sec > 0 else exposure
        cft_start_idx = np.nan if exposure.leading_unknown or exposure.members.empty else exposure.start_idx
        return _CftRecording(baseline_hr=hr_baseline, cft_start_idx=cft_start_idx, exposure=exposure, poly=poly)

    def _parameter_features(self, parameter: str, recording: "_CftRecording") -> dict[str, Any]:
        """Compute one feature group; features that depend on an unknown heartbeat time are NaN."""
        selection = recording.poly if parameter == "poly_fit" else recording.exposure
        if selection is None or selection.members.empty or selection.leading_unknown:
            return dict.fromkeys(self.FEATURE_COLUMNS[parameter], np.nan)
        if selection.trailing_unknown and parameter != "cft_onset":
            # an exposure beat with unknown time may follow: mean, extremum, and fit could change
            return dict.fromkeys(self.FEATURE_COLUMNS[parameter], np.nan)
        if parameter == "poly_fit" and selection.members["time_relative"].isna().any():
            return dict.fromkeys(self.FEATURE_COLUMNS[parameter], np.nan)
        return getattr(self, f"_{parameter}")(data=selection.members, hr_baseline=recording.baseline_hr)

    def _select_interval(self, data: pd.DataFrame, *, include_recovery: bool = False) -> "_Interval":
        times = data["r_peak_time"]
        cft_start = times.iloc[0] + pd.Timedelta(seconds=self.start_baseline_sec + self.duration_baseline_sec)
        duration = self.duration_cft_sec + (self.duration_recovery_sec if include_recovery else 0)
        code = _membership(times, cft_start, cft_start + pd.Timedelta(seconds=duration))
        members = data.loc[code == 1]
        members = members.assign(time_relative=members["r_peak_time"] - cft_start)
        unknown = np.flatnonzero(code == -1)
        members_pos = np.flatnonzero(code == 1)
        first = members_pos[0] if members_pos.size else None
        last = members_pos[-1] if members_pos.size else None
        # Without a certain member, every unknown beat counts as leading. Unknown beats between certain members
        # cannot occur for chronological data but are treated like leading ones.
        leading = bool(unknown.size) and (first is None or unknown[0] < last)
        trailing = bool(unknown.size) and first is not None and unknown[-1] > last and not leading
        return _Interval(
            members=members,
            unknown=unknown,
            leading_unknown=leading,
            trailing_unknown=trailing,
            start_idx=first,
        )

    def _extract_cft_interval(self, data: pd.DataFrame, *, include_recovery: bool = False) -> pd.DataFrame:
        return self._select_interval(data, include_recovery=include_recovery).members

    def _baseline_hr(self, data: pd.DataFrame) -> float:
        times = data["r_peak_time"]
        if pd.isna(times.iloc[0]):
            return np.nan
        bl_start = times.iloc[0] + pd.Timedelta(seconds=self.start_baseline_sec)
        bl_end = bl_start + pd.Timedelta(seconds=self.duration_baseline_sec)
        if self.duration_baseline_sec == 0:
            warning_msg = (
                "Baseline is 0, no baseline can be extracted! Using the first exposure heart rate value as baseline."
            )
            if self.error_handling == "warn":
                warnings.warn(warning_msg)
            elif self.error_handling == "raise":
                raise FeatureComputationError(warning_msg)
            code = _membership(times, bl_start, None)
            first = np.flatnonzero(code != 0)[:1]
            if first.size and code[first[0]] == -1:
                return np.nan
            baseline = data["heart_rate_bpm"].iloc[first]
        elif pd.notna(times.iloc[-1]) and bl_end > times.iloc[-1]:
            raise FeatureComputationError(
                "Error computing Baseline heart rate! The provided data is shorter than the expected Baseline interval."
            )
        else:
            code = _membership(times, bl_start, bl_end)
            if (code == -1).any():
                # a heartbeat with unknown time may or may not belong to the baseline
                return np.nan
            baseline = data.loc[code == 1, "heart_rate_bpm"]

        if baseline.empty:
            raise FeatureComputationError("No heartbeats found in the configured Baseline interval.")
        hr_baseline = float(baseline.mean())
        if not np.isfinite(hr_baseline) or hr_baseline <= 0:
            raise FeatureComputationError("Baseline heart rate must be finite and positive.")
        return hr_baseline

    def _cft_onset(self, data: pd.DataFrame, hr_baseline: float) -> dict[str, Any]:
        # bradycardia mask (True where heart rate is below baseline, False otherwise)
        df_hr = data["heart_rate_bpm"]
        hr_brady = df_hr < hr_baseline

        # bradycardia borders (1 where we have a change between lower and higher heart rate)
        brady_border = np.abs(np.ediff1d(hr_brady.astype(int), to_begin=0))
        # filter out the phases where we have at least 3 heart rate values lower than baseline
        brady_phases = hr_brady.groupby([np.cumsum(brady_border)]).filter(lambda df: df.sum() >= 3)

        if brady_phases.empty:
            return {
                "onset_time": np.nan,
                "onset_latency": np.nan,
                "onset_idx": np.nan,
                "onset_hr": np.nan,
                "onset_hr_percent": np.nan,
                "onset_slope": np.nan,
            }
        # CFT onset is the third beat
        onset = brady_phases.index[2]

        onset_time = data["r_peak_time"].loc[onset]
        onset_latency = data["time_relative"].loc[onset].total_seconds()
        onset_idx = data.index.get_loc(onset)

        # heart rate at onset point
        hr_onset = np.squeeze(df_hr.loc[onset])
        return {
            "onset_time": onset_time,
            "onset_latency": onset_latency,
            "onset_idx": onset_idx,
            "onset_hr": hr_onset,
            "onset_hr_percent": (1 - hr_onset / hr_baseline) * 100,
            "onset_slope": (hr_onset - hr_baseline) / onset_latency,
        }

    def _peak_bradycardia(self, data: pd.DataFrame, hr_baseline: float) -> dict[str, Any]:
        """Compute **CFT peak bradycardia**.

        The CFT peak bradycardia is defined as the maximum bradycardia (i.e., the minimum heart rate)
        during the CFT Interval.

        This function computes the following CFT peak bradycardia parameter:

        * ``peak_brady``: location of CFT peak bradycardia. This value is the same datatype as the index of ``data``
          (i.e., either a absolute datetime timestamp or a relative timestamp in time since recording).
        * ``peak_brady_latency``: CFT peak bradycardia latency, i.e., the duration between beginning of the
          CFT Interval and CFT peak bradycardia in seconds.
        * ``peak_brady_idx``: location of CFT peak bradycardia as array index
        * ``peak_brady_bpm``: CFT peak bradycardia in bpm
        * ``peak_brady_percent``: Relative change of CFT peak bradycardia heart rate compared to Baseline
          heart rate in percent.
        * ``peak_brady_slope``: Slope between Baseline heart rate and CFT peak bradycardia heart rate, computed as:
          ``peak_brady_slope = (peak_brady_bpm - baseline_hr) / peak_brady_latency``


        Parameters
        ----------
        data : :class:`~pandas.DataFrame`
            input data
        hr_baseline : float, optional
            mean heart rate during Baseline Interval.


        Returns
        -------
        dict
            dictionary with CFT peak bradycardia parameter

        """
        df_hr = data["heart_rate_bpm"]
        peak_brady = df_hr.idxmin()
        peak_brady_time = data["r_peak_time"].loc[peak_brady]

        peak_brady_latency = data["time_relative"].loc[peak_brady].total_seconds()
        peak_brady_idx = df_hr.index.get_loc(peak_brady)
        hr_brady = np.squeeze(df_hr.loc[peak_brady])

        return {
            "peak_brady_time": peak_brady_time,
            "peak_brady_latency": peak_brady_latency,
            "peak_brady_idx": peak_brady_idx,
            "peak_brady_bpm": hr_brady - hr_baseline,
            "peak_brady_percent": (hr_brady / hr_baseline - 1) * 100,
            "peak_brady_slope": (hr_brady - hr_baseline) / peak_brady_latency if peak_brady_latency != 0 else np.nan,
        }

    def _mean_bradycardia(self, data: pd.DataFrame, hr_baseline: float) -> dict[str, Any]:
        """Compute **CFT mean bradycardia**.

        The CFT mean bradycardia is defined as the mean bradycardia (i.e., the mean decrease of heart rate)
        during the CFT Interval.

        This function computes the following CFT mean bradycardia parameter:

        * ``mean_hr_bpm``: average heart rate during CFT Interval in bpm
        * ``mean_brady_bpm``: average bradycardia during CFT Interval, computed as:
          ``mean_brady_bpm = mean_hr_bpm - hr_baseline``
        * ``mean_brady_percent``: relative change of CFT mean bradycardia heart rate compared to Baseline
          heart rate in percent


        Parameters
        ----------
        data : :class:`~pandas.DataFrame`
            input data
        hr_baseline : float, optional
            mean heart rate during Baseline Interval. Default: ``None``


        Returns
        -------
        dict
            dictionary with CFT mean bradycardia parameter

        """
        df_hr = data["heart_rate_bpm"]
        hr_mean = np.squeeze(df_hr.mean())

        return {
            "mean_hr_bpm": hr_mean,
            "mean_brady_bpm": hr_mean - hr_baseline,
            "mean_brady_percent": (hr_mean / hr_baseline - 1) * 100,
        }

    def _poly_fit(self, data: pd.DataFrame, hr_baseline: float) -> dict[str, Any]:  # noqa: ARG002
        """Compute **CFT polynomial fit**.

        The CFT polynomial fit is computed by applying a 2nd order least-squares polynomial fit to the heart rate
        during exposure and the configured recovery interval. Time zero is the configured exposure start.

        This function computes the following CFT polynomial fit parameter:

        * ``poly_fit_a{0-2}``: constants of the polynomial ``p(x) = p[2] * x**deg + p[1]* x + p[0]``


        Parameters
        ----------
        data : :class:`~pandas.DataFrame`
            input data
        hr_baseline : float, optional
            mean heart rate during Baseline Interval. Default: ``None``


        Returns
        -------
        dict
            dictionary with CFT polynomial fit parameter

        """
        data = data.loc[np.isfinite(data["heart_rate_bpm"]) & data["time_relative"].notna()]
        idx_s = data["time_relative"].dt.total_seconds()
        if idx_s.nunique() < 3:
            raise FeatureComputationError("Polynomial fitting requires at least three distinct valid heartbeat times.")
        # apply a 2nd degree polynomial fit
        poly = np.polyfit(idx_s, np.squeeze(data["heart_rate_bpm"]), deg=2)
        return {f"poly_fit_a{i}": p for i, p in enumerate(reversed(poly))}


def heart_rate_to_heartbeats(data: pd.DataFrame) -> pd.DataFrame:
    """Convert a time-indexed heart rate series to heartbeat-level data.

    :class:`~biopsykit.protocols.CftFeatureExtraction` and the :class:`~biopsykit.protocols.CFT` protocol methods use
    heartbeat-level data with the columns ``r_peak_time`` and ``heart_rate_bpm`` (one row per heartbeat in
    chronological order). Heart rate series with the heart rate in ``heart_rate_bpm`` and the time of each heartbeat in
    the index (e.g., the heart rate dataframes of :class:`~biopsykit.signals.ecg.EcgProcessingPipeline`) are converted
    by moving the index to the column ``r_peak_time``:

    * a :class:`~pandas.DatetimeIndex` is used unchanged (time zones are kept),
    * a :class:`~pandas.TimedeltaIndex` is used unchanged,
    * a numeric index is interpreted as *seconds* and converted to :class:`~pandas.Timedelta` (``0`` s is
      ``Timedelta(0)``, the numeric origin is the first heartbeat, like for datetimes).

    Data that already contain the column ``r_peak_time`` are validated and returned (with other columns unchanged).

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        either heartbeat-level data with the columns ``r_peak_time`` and ``heart_rate_bpm``, or a heart rate series
        with a datetime, timedelta, or numeric (seconds) index and the column ``heart_rate_bpm``. A dataframe with a
        single column and another column name is accepted as heart rate series.

    Returns
    -------
    :class:`~pandas.DataFrame`
        heartbeat-level data of one recording with the columns ``r_peak_time`` and ``heart_rate_bpm`` and the
        index ``heartbeat_id`` (``0, 1, 2, ...``). Use :func:`pandas.concat` with ``keys`` to combine recordings
        and pass the key level as ``group_level`` to :class:`~biopsykit.protocols.CftFeatureExtraction`.

    Raises
    ------
    ValueError
        if the input has no usable heart rate or time information, if times are infinite, or if the observed times
        are not strictly increasing. Missing times (``NaT``, ``NaN``) are kept: the CFT features that depend on them are
        ``NaN``, see :class:`~biopsykit.protocols.CftFeatureExtraction`.

    Examples
    --------
    >>> hr = pd.DataFrame(
    ...     {"heart_rate_bpm": [60.0, 62.0]}, index=pd.to_datetime(["2026-01-01 12:00:00", "2026-01-01 12:00:01"])
    ... )
    >>> heart_rate_to_heartbeats(hr)  # doctest: +SKIP
                  r_peak_time  heart_rate_bpm
    heartbeat_id
    0     2026-01-01 12:00:00            60.0
    1     2026-01-01 12:00:01            62.0

    """
    return _prepare_heartbeats(data)[0]


def _prepare_heartbeats(data: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Validate input and return heartbeat-level data (positional ``RangeIndex``) and the kind of its times."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("CFT data must be a dataframe with heartbeat-level data or a time-indexed heart rate series.")
    if data.empty:
        raise FeatureComputationError("No heartbeat data were provided.")

    if "r_peak_time" in data.columns:
        if "heart_rate_bpm" not in data.columns:
            raise ValueError("Heartbeat-level data need the columns 'r_peak_time' and 'heart_rate_bpm'.")
        heartbeats = data.reset_index(drop=True)
        times = heartbeats["r_peak_time"]
        if not (pd.api.types.is_datetime64_any_dtype(times) or pd.api.types.is_timedelta64_dtype(times)):
            raise ValueError(
                "'r_peak_time' must contain datetimes or timedeltas. Convert numeric seconds with "
                "`heart_rate_to_heartbeats` (index in seconds) or `pandas.to_timedelta`."
            )
        time_kind = "datetime" if pd.api.types.is_datetime64_any_dtype(times) else "timedelta"
    else:
        heartbeats, time_kind = _time_indexed_to_heartbeats(data)

    # Missing times are kept: affected features are NaN (see `CftFeatureExtraction`). The observed times must increase.
    observed = heartbeats["r_peak_time"].dropna()
    if not observed.is_monotonic_increasing or observed.duplicated().any():
        raise ValueError("Heartbeat times must be strictly increasing (chronological, without duplicates).")
    heartbeats.index.name = "heartbeat_id"
    return heartbeats, time_kind


def _positions(mask: pd.Series, limit: int = 5) -> list[int]:
    positions = np.flatnonzero(mask.to_numpy())
    return positions[:limit].tolist()


def _time_indexed_to_heartbeats(data: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    index = data.index
    if isinstance(index, pd.MultiIndex):
        raise ValueError(  # noqa: TRY004
            "A heart rate series for the CFT must have a single time index (one recording)."
        )
    if "heart_rate_bpm" in data.columns:
        hr = data["heart_rate_bpm"]
    elif data.shape[1] == 1:
        hr = data.iloc[:, 0]
    else:
        raise ValueError("Heart rate data need the column 'heart_rate_bpm' (or 'r_peak_time' and 'heart_rate_bpm').")

    if isinstance(index, pd.DatetimeIndex):
        times, time_kind = pd.Series(index), "datetime"
    elif isinstance(index, pd.TimedeltaIndex):
        times, time_kind = pd.Series(index), "timedelta"
    elif pd.api.types.is_numeric_dtype(index) and not pd.api.types.is_bool_dtype(index):
        seconds = np.asarray(index, dtype=float)
        if np.isinf(seconds).any():
            invalid = _positions(pd.Series(np.isinf(seconds)))
            raise ValueError(f"Heartbeat times must not be infinite (infinite at positions {invalid}).")
        times, time_kind = pd.Series(pd.to_timedelta(seconds, unit="s")), "seconds"
    else:
        raise ValueError(
            "The index of a heart rate series must be a DatetimeIndex, TimedeltaIndex, or numeric (seconds), "
            f"not {index.dtype}."
        )
    heartbeats = pd.DataFrame({"r_peak_time": times, "heart_rate_bpm": hr.to_numpy()})
    return heartbeats, time_kind


def _time_to_input_domain(value: Any, time_kind: str) -> Any:
    """Express a heartbeat time in the time domain of the input (seconds are returned as float)."""
    if time_kind == "seconds" and not pd.isna(value):
        return value.total_seconds()
    return value


class CFT(BaseProtocol):
    """Class representing the Cold Face Test (CFT) and data collected while conducting the CFT.

    The CFT methods compute the same features as :class:`~biopsykit.protocols.CftFeatureExtraction` (they use the same
    code) and use the same input format and interval convention:

    * **Input**: *one* recording as heartbeat-level data (columns ``r_peak_time`` and ``heart_rate_bpm``, one row per
      heartbeat, chronological order) or as a time-indexed heart rate series (column ``heart_rate_bpm`` and a
      :class:`~pandas.DatetimeIndex`, :class:`~pandas.TimedeltaIndex`, or a numeric index in seconds). A heart rate
      series is converted by :func:`~biopsykit.protocols.cft.heart_rate_to_heartbeats`. The observed times must be
      strictly increasing and finite, otherwise a ``ValueError`` is raised. Missing times are allowed, see below.
    * **Time origin**: the first heartbeat. The Baseline is ``[0, cft_start)`` and the CFT Interval is
      ``[cft_start, cft_start + cft_duration)`` in seconds from the origin. Both include their start and exclude their
      end (half-open ``[start, end)``), so a heartbeat exactly at ``cft_start`` belongs to the CFT Interval and a
      heartbeat exactly at the end of the CFT Interval is excluded. Note that this is the convention of
      :class:`~biopsykit.protocols.CftFeatureExtraction`, which differs from the ``(start, end]`` subphases of
      :mod:`biopsykit.utils.data_processing`.
    * **Selection**: by absolute time, i.e., recordings crossing midnight or spanning several days select
      the correct heartbeats.
    * **Missing times** (``NaT``/``NaN``) are never replaced by an invented time and never dropped. A heartbeat
      without time lies between its observed neighbours (chronological order), which bounds the intervals it can
      belong to. Features that depend on a heartbeat whose membership is therefore unknown are ``NaN``, all others
      are unchanged; see :class:`~biopsykit.protocols.CftFeatureExtraction`. ``extract_cft_interval`` and
      ``cft_plot`` cannot return or draw such heartbeats and raise a ``ValueError`` that names their positions.
    * **Time features** (latencies and the time zero of the polynomial) are relative to ``cft_start``, not to the first
      heartbeat of the CFT Interval.

    Use :class:`~biopsykit.protocols.CftFeatureExtraction` to process many recordings at once (grouped by
    ``group_level``).
    """

    def __init__(
        self,
        name: str | None = None,
        structure: dict[str, int] | None = None,
        **kwargs,
    ):
        """Class representing the Cold Face Test (CFT) and data collected while conducting the CFT.

        The typical structure of the CFT consists of three phases:

          * "Baseline": Time at rest before applying cold face stimulus
          * "CFT": Application of cold face stimulus
          * "Recovery": Time at rest after applying cold face stimulus


        Parameters
        ----------
        name : str
            name of protocol or ``None`` to use "CFT" as default name. Default: ``None``
        structure : dict, optional
            nested dictionary specifying the structure of the CFT.

            The typical structure of the CFT consists of three phases:

            * "Baseline": Time at rest before applying cold face stimulus
            * "CFT": Application of cold face stimulus
            * "Recovery": Time at rest after applying cold face stimulus

            The duration of each phase is specified in seconds.
            Typical durations are: 60s for *Baseline*, 120s for *CFT*, 60s for *Recovery*

            The start and duration of the CFT Exposure (``cft_start`` and ``cft_duration``) will be automatically
            extracted from the structure dictionary.
        **kwargs :
            additional parameters to be passed to ``CFT`` and its superclass, ``BaseProcessor``, such as:

            * ``cft_plot_params``: dictionary with parameters to style
              :meth:`~biopsykit.protocols.CFT.cft_plot`


        Examples
        --------
        >>> from biopsykit.protocols import CFT
        >>> # Example: CFT procedure consisting of three parts.
        >>>
        >>> structure = {
        >>>     "Baseline": 60,
        >>>     "CFT": 120,
        >>>     "Recovery": 60
        >>> }
        >>> CFT(name="CFT", structure=structure)

        """
        if name is None:
            name = "CFT"

        if structure is None:
            structure = {"Baseline": 60, "CFT": 120, "Recovery": 60}

        cft_start = structure.setdefault("Baseline", 0)
        if cft_start < 0:
            raise ValueError("'Baseline' duration must be non-negative!")

        cft_duration = structure.setdefault("CFT", 120)
        if cft_duration <= 0:
            raise ValueError("'CFT' duration must be positive!")

        self.cft_start: int = cft_start
        """Start of Cold Face Exposure in seconds. It is assumed that the time between the *beginning* of the
        recording and the *start* of the Cold Face Exposure is the Baseline. Default: 60 seconds"""

        self.cft_duration: int = cft_duration
        """Duration of the Cold Face Exposure in seconds. Default: 120 seconds"""

        cft_plot_params = {
            "background_color": None,
            "background_base_color": "#e0e0e0",
            "background_alpha": 0.2,
            "phase_names": list(structure.keys()),
        }
        cft_plot_params.update(kwargs.get("cft_plot_params", {}))
        self.cft_plot_params: dict[str, Any] = cft_plot_params

        super().__init__(name, structure, **kwargs)

    def compute_cft_parameter(
        self,
        data: pd.DataFrame,
        index: str | None = None,
        return_dict: bool | None = False,
    ) -> dict | pd.DataFrame:
        """Compute CFT parameter.

        This function computes the following CFT parameter and returns the result in a dataframe
        (or, optionally, as dictionary):

        * Baseline Heart Rate (see :meth:`~biopsykit.protocols.CFT.baseline_hr` for further information)
        * CFT Onset (see :meth:`~biopsykit.protocols.CFT.onset` for further information)
        * Peak Bradycardia (see :meth:`~biopsykit.protocols.CFT.peak_bradycardia` for further information)
        * Mean Bradycardia (see :meth:`~biopsykit.protocols.CFT.mean_bradycardia` for further information)
        * Polynomial Fit on CFT Reaction (see :meth:`~biopsykit.protocols.CFT.poly_fit` for further information)

        The features are computed by the same code as :class:`~biopsykit.protocols.CftFeatureExtraction` and are
        identical to its output for the same recording and phase durations (``onset`` and ``peak_brady`` are named
        ``onset_time`` and ``peak_brady_time`` there).

        Parameters
        ----------
        data : :class:`~pandas.DataFrame`
            input data of *one* recording, either as heartbeat-level data or as a time-indexed heart rate series.
            See :class:`~biopsykit.protocols.CFT` for the input format and the interval convention.
        index : str, optional
            index value of resulting dataframe. Not needed if dictionary should be returned.
        return_dict : bool, optional
            ``True`` to return a dictionary with CFT parameters, ``False`` to return a dataframe. Default: ``False``


        Returns
        -------
        :class:`~pandas.DataFrame` or dict
            dataframe or dictionary with CFT parameter

        """
        if isinstance(index, str):
            index = [index]

        heartbeats, time_kind = _prepare_heartbeats(data)
        features = self._extractor()._compute_cft_parameter(heartbeats).iloc[0].to_dict()
        dict_cft = self._to_protocol_keys(features, time_kind)

        if return_dict:
            return dict_cft
        return pd.DataFrame([dict_cft], index=index)

    def baseline_hr(self, data: pd.DataFrame) -> float:
        """Compute mean heart rate during Baseline Interval.

        The Baseline Interval is the half-open interval ``[0, cft_start)`` in seconds from the first heartbeat of
        ``data``: a heartbeat exactly at ``cft_start`` belongs to the CFT Interval and not to the Baseline.
        The Baseline heart rate is the arithmetic mean of the ``heart_rate_bpm`` values of the Baseline heartbeats.

        .. warning::
            If ``cft_start`` is 0, it is assumed that no Baseline is present and the first heart rate value
            in the dataframe is used as CFT Baseline.


        Parameters
        ----------
        data : :class:`~pandas.DataFrame`
            input data of *one* recording, either as heartbeat-level data or as a time-indexed heart rate series.
            See :class:`~biopsykit.protocols.CFT` for the input format and the interval convention.


        Returns
        -------
        float
            mean heart rate during Baseline Interval


        Raises
        ------
        :ex:`~biopsykit.utils.exceptions.FeatureComputationError`
            if data is shorter than the expected duration of the Baseline interval

        """
        heartbeats, _ = _prepare_heartbeats(data)
        return self._extractor()._baseline_hr(heartbeats)

    def extract_cft_interval(self, data: pd.DataFrame) -> pd.DataFrame:
        """Extract interval during which CFT was applied.

        This function extracts only the part of the data during the "actual" Cold Face Test, i.e.,
        the time during which the cold face stimulus was applied. The CFT Interval is the half-open interval
        ``[cft_start, cft_start + cft_duration)`` in seconds from the first heartbeat of ``data``. It is selected by
        absolute time, so recordings that cross midnight or span several days select exactly this interval.


        Parameters
        ----------
        data : :class:`~pandas.DataFrame`
            input data of *one* recording, either as heartbeat-level data or as a time-indexed heart rate series.
            See :class:`~biopsykit.protocols.CFT` for the input format and the interval convention.


        Returns
        -------
        :class:`~pandas.DataFrame`
            rows of ``data`` (same format and index as the input) during application of cold face stimulus

        """
        heartbeats, _ = _prepare_heartbeats(data)
        times = heartbeats["r_peak_time"]
        if pd.isna(times.iloc[0]):
            raise ValueError(
                "The CFT Interval is unknown because the time of the first heartbeat (position 0) is missing."
            )
        interval = self._extractor()._select_interval(heartbeats)
        if interval.unknown.size:
            raise ValueError(
                "Cannot determine whether the heartbeats at positions "
                f"{interval.unknown.tolist()} (missing time) belong to the CFT Interval."
            )
        return data.iloc[interval.members.index.to_numpy()]

    def onset(
        self,
        data: pd.DataFrame,
        is_cft_interval: bool | None = False,
        compute_baseline: bool | None = True,
        hr_baseline: float | None = None,
    ) -> dict[str, Any]:
        """Compute **CFT onset**.

        The CFT onset is defined as the time point after beginning of the CFT Interval where three consecutive
        heart beats are lower than the Baseline heart rate (typically the Interval directly before the CFT).

        This function computes the following CFT onset parameter:

        * ``onset``: time of CFT onset (``onset_time`` in :class:`~biopsykit.protocols.CftFeatureExtraction`).
          This value is in the time domain of ``data``: a timestamp for datetime data, a
          :class:`~pandas.Timedelta` for ``r_peak_time`` timedeltas, and seconds for a numeric index.
        * ``onset_latency``: CFT onset latency, i.e., the duration between beginning of the CFT Interval and
          CFT onset in seconds.
        * ``onset_idx``: location of CFT onset as array index within the CFT Interval
        * ``onset_hr``: heart rate at CFT onset in bpm
        * ``onset_hr_percent``: bradycardia at CFT onset, i.e., relative change of CFT onset heart rate compared
          to Baseline heart rate in percent.
        * ``onset_slope``: Slope between Baseline heart rate and CFT onset heart rate, computed as:
          `onset_slope = (onset_hr - baseline_hr) / onset_latency`

        If there are no three consecutive heartbeats below the Baseline, all onset parameter are NaN.


        Parameters
        ----------
        data : :class:`~pandas.DataFrame`
            input data of *one* recording, either as heartbeat-level data or as a time-indexed heart rate series.
            See :class:`~biopsykit.protocols.CFT` for the input format and the interval convention.
        is_cft_interval : bool, optional
            ``True`` if the heart rate data passed via ``data`` contains only the CFT Interval,
            ``False`` if it contains the data during the whole CFT procedure. For data that contains only the CFT
            Interval, latencies are relative to its first heartbeat. Default: ``False``
        compute_baseline : bool, optional
            ``True`` if Baseline Interval is included in data passed via ``data`` and Baseline heart rate
            should be computed or ``False`` if Baseline heart rate is passed separately via ``hr_baseline``.
            Default: ``True``
        hr_baseline : float, optional
            mean heart rate during Baseline Interval or ``None`` if Baseline interval is present in ``data`` and
            Baseline heart rate is computed from there. Default: ``None``


        Returns
        -------
        dict
            dictionary with CFT onset parameter

        """
        recording, time_kind = self._sanitize_cft_input(data, is_cft_interval, compute_baseline, hr_baseline)
        features = self._extractor()._parameter_features("cft_onset", recording)
        return self._to_protocol_keys(features, time_kind)

    def peak_bradycardia(
        self,
        data: pd.DataFrame,
        is_cft_interval: bool | None = False,
        compute_baseline: bool | None = True,
        hr_baseline: float | None = None,
    ) -> dict[str, Any]:
        """Compute **CFT peak bradycardia**.

        The CFT peak bradycardia is defined as the maximum bradycardia (i.e., the minimum heart rate)
        during the CFT Interval.

        This function computes the following CFT peak bradycardia parameter:

        * ``peak_brady``: time of CFT peak bradycardia (``peak_brady_time`` in
          :class:`~biopsykit.protocols.CftFeatureExtraction`). This value is in the time domain of ``data``
          (see :meth:`~biopsykit.protocols.CFT.onset`).
        * ``peak_brady_latency``: CFT peak bradycardia latency, i.e., the duration between beginning of the
          CFT Interval and CFT peak bradycardia in seconds.
        * ``peak_brady_idx``: location of CFT peak bradycardia as array index within the CFT Interval
        * ``peak_brady_bpm``: CFT peak bradycardia in bpm
        * ``peak_brady_percent``: Relative change of CFT peak bradycardia heart rate compared to Baseline
          heart rate in percent.
        * ``peak_brady_slope``: Slope between Baseline heart rate and CFT peak bradycardia heart rate, computed as:
          ``peak_brady_slope = (peak_brady_bpm - baseline_hr) / peak_brady_latency``. It is NaN if the latency is 0.


        Parameters
        ----------
        data : :class:`~pandas.DataFrame`
            input data of *one* recording, either as heartbeat-level data or as a time-indexed heart rate series.
            See :class:`~biopsykit.protocols.CFT` for the input format and the interval convention.
        is_cft_interval : bool, optional
            ``True`` if the heart rate data passed via ``data`` contains only the CFT Interval,
            ``False`` if it contains the data during the whole CFT procedure. For data that contains only the CFT
            Interval, latencies are relative to its first heartbeat. Default: ``False``
        compute_baseline : bool, optional
            ``True`` if Baseline Interval is included in data passed via ``data`` and Baseline heart rate
            should be computed or ``False`` if Baseline heart rate is passed separately via ``hr_baseline``.
            Default: ``True``
        hr_baseline : float, optional
            mean heart rate during Baseline Interval or ``None`` if Baseline interval is present in ``data`` and
            Baseline heart rate is computed from there. Default: ``None``


        Returns
        -------
        dict
            dictionary with CFT peak bradycardia parameter

        """
        recording, time_kind = self._sanitize_cft_input(data, is_cft_interval, compute_baseline, hr_baseline)
        features = self._extractor()._parameter_features("peak_bradycardia", recording)
        return self._to_protocol_keys(features, time_kind)

    def mean_bradycardia(
        self,
        data: pd.DataFrame,
        is_cft_interval: bool | None = False,
        compute_baseline: bool | None = True,
        hr_baseline: float | None = None,
    ) -> dict[str, Any]:
        """Compute **CFT mean bradycardia**.

        The CFT mean bradycardia is defined as the mean bradycardia (i.e., the mean decrease of heart rate)
        during the CFT Interval.

        This function computes the following CFT mean bradycardia parameter:

        * ``mean_hr_bpm``: average heart rate during CFT Interval in bpm
        * ``mean_brady_bpm``: average bradycardia during CFT Interval, computed as:
          ``mean_brady_bpm = mean_hr_bpm - hr_baseline``
        * ``mean_brady_percent``: relative change of CFT mean bradycardia heart rate compared to Baseline
          heart rate in percent


        Parameters
        ----------
        data : :class:`~pandas.DataFrame`
            input data of *one* recording, either as heartbeat-level data or as a time-indexed heart rate series.
            See :class:`~biopsykit.protocols.CFT` for the input format and the interval convention.
        is_cft_interval : bool, optional
            ``True`` if the heart rate data passed via ``data`` contains only the CFT Interval,
            ``False`` if it contains the data during the whole CFT procedure. Default: ``False``
        compute_baseline : bool, optional
            ``True`` if Baseline Interval is included in data passed via ``data`` and Baseline heart rate
            should be computed or ``False`` if Baseline heart rate is passed separately via ``hr_baseline``.
            Default: ``True``
        hr_baseline : float, optional
            mean heart rate during Baseline Interval or ``None`` if Baseline interval is present in ``data`` and
            Baseline heart rate is computed from there. Default: ``None``


        Returns
        -------
        dict
            dictionary with CFT mean bradycardia parameter

        """
        recording, _ = self._sanitize_cft_input(data, is_cft_interval, compute_baseline, hr_baseline)
        return self._extractor()._parameter_features("mean_bradycardia", recording)

    def poly_fit(
        self,
        data: pd.DataFrame,
        is_cft_interval: bool | None = False,
        compute_baseline: bool | None = True,
        hr_baseline: float | None = None,
    ) -> dict[str, Any]:
        """Compute **CFT polynomial fit**.

        The CFT polynomial fit is computed by applying a 2nd order least-squares polynomial fit to the heart rate
        during the CFT Interval because the CFT-induced bradycardia and the following recovery is assumed to follow
        a polynomial function. Time zero is the start of the CFT Interval (``cft_start``).

        This function computes the following CFT polynomial fit parameter:

        * ``poly_fit_a{0-2}``: constants of the polynomial ``p(x) = p[2] * x**deg + p[1]* x + p[0]``


        Parameters
        ----------
        data : :class:`~pandas.DataFrame`
            input data of *one* recording, either as heartbeat-level data or as a time-indexed heart rate series.
            See :class:`~biopsykit.protocols.CFT` for the input format and the interval convention.
        is_cft_interval : bool, optional
            ``True`` if the heart rate data passed via ``data`` contains only the CFT Interval,
            ``False`` if it contains the data during the whole CFT procedure. For data that contains only the CFT
            Interval, time zero is its first heartbeat. Default: ``False``
        compute_baseline : bool, optional
            ``True`` if Baseline Interval is included in data passed via ``data`` and Baseline heart rate
            should be computed or ``False`` if Baseline heart rate is passed separately via ``hr_baseline``.
            Default: ``True``
        hr_baseline : float, optional
            mean heart rate during Baseline Interval or ``None`` if Baseline interval is present in ``data`` and
            Baseline heart rate is computed from there. Default: ``None``


        Returns
        -------
        dict
            dictionary with CFT polynomial fit parameter

        Raises
        ------
        :ex:`~biopsykit.utils.exceptions.FeatureComputationError`
            if the CFT Interval has fewer than three distinct valid heartbeat times

        """
        recording, _ = self._sanitize_cft_input(data, is_cft_interval, compute_baseline, hr_baseline)
        return self._extractor()._parameter_features("poly_fit", recording)

    def _extractor(self) -> CftFeatureExtraction:
        """Create the algorithm with the phase durations of this protocol (used for its per-recording helpers)."""
        return CftFeatureExtraction(
            start_baseline_sec=0,
            duration_baseline_sec=self.cft_start,
            duration_cft_sec=self.cft_duration,
            duration_recovery_sec=0,
            group_level="recording",
            error_handling="warn",
        )

    @staticmethod
    def _to_protocol_keys(features: dict[str, Any], time_kind: str) -> dict[str, Any]:
        """Rename the time features of the algorithm and express them in the time domain of the input data."""
        out = {}
        for key, value in features.items():
            if key in ("onset_time", "peak_brady_time"):
                key = key.removesuffix("_time")  # noqa: PLW2901
                value = _time_to_input_domain(value, time_kind)  # noqa: PLW2901
            out[key] = value
        return out

    def _sanitize_cft_input(
        self,
        data: pd.DataFrame,
        is_cft_interval: bool | None = False,
        compute_baseline: bool | None = True,
        hr_baseline: float | None = None,
    ) -> tuple["_CftRecording", str]:
        """Sanitize CFT input.

        Most functions for computing CFT parameter expect multiple possible combinations of input parameter:

        * Either data over the whole duration of the CFT procedure (Baseline, CFT, Recovery):
          Then, the CFT Interval will be extracted and Baseline heart rate will be computed based on the
          ``cft_start`` and ``cft_duration`` parameters of the ``CFT`` object
          (``compute_baseline`` must then be set to ``True`` - the default)
        * Or only data during the CFT interval (``is_cft_interval`` must be set to ``True``).
          Then, the Baseline heart rate muse be explicitly provided via ``hr_baseline`` parameter and
          ``compute_baseline`` must be set to ``False``

        This function sanitizes the input and, independent from the input, always returns a tuple with the
        selected CFT Interval (including the column ``time_relative`` with the time since the start of the
        interval), the mean heart rate during the Baseline Interval, and the kind of the input times.

        Parameters
        ----------
        data : :class:`~pandas.DataFrame`
            input data
        is_cft_interval : bool, optional
            ``True`` if the heart rate data passed via ``data`` contains only the CFT Interval,
            ``False`` if it contains the data during the whole CFT procedure. Default: ``False``
        compute_baseline : bool, optional
            ``True`` if Baseline Interval is included in data passed via ``data`` and Baseline heart rate
            should be computed or ``False`` if Baseline heart rate is passed separately via ``hr_baseline``.
            Default: ``True``
        hr_baseline : float, optional
            mean heart rate during Baseline Interval or ``None`` if Baseline interval is present in ``data`` and
            Baseline heart rate is computed from there. Default: ``None``

        Returns
        -------
        recording : _CftRecording
            baseline heart rate and CFT Interval
        time_kind : str
            kind of the input times

        """
        if compute_baseline:
            if is_cft_interval:
                raise ValueError(
                    "`compute_baseline` must be set to False and `baseline_hr` be supplied "
                    "when only CFT data is passed (`is_cft_interval` is `True`)"
                )
        elif hr_baseline is None:
            raise ValueError("`baseline_hr` must be supplied as parameter when `compute_baseline` is set to False!")

        heartbeats, time_kind = _prepare_heartbeats(data)
        extractor = self._extractor()
        if is_cft_interval:
            members = heartbeats.assign(time_relative=heartbeats["r_peak_time"] - heartbeats["r_peak_time"].iloc[0])
            exposure = _Interval(members, np.array([], dtype=int), False, False, 0)
            return _CftRecording(float(hr_baseline), 0, exposure, exposure), time_kind
        return extractor._prepare_recording(heartbeats, None if compute_baseline else float(hr_baseline)), time_kind

    def cft_plot(
        self,
        data: pd.DataFrame,
        **kwargs,
    ) -> tuple[plt.Figure, plt.Axes]:
        """Draw Cold Face Test (CFT) plot.

        Parameters
        ----------
        data : :class:`~pandas.DataFrame`
            input data of *one* recording, either as heartbeat-level data or as a time-indexed heart rate series.
            See :class:`~biopsykit.protocols.CFT` for the input format and the interval convention.
        **kwargs: dict, optional
            optional parameters to be passed to the plot, such as:

            * ``time_baseline`` : duration of Baseline Interval to include in plot or ``None`` to include the
              whole Baseline Interval in the plot.
            * ``time_recovery`` : duration of Recovery Interval to include in plot or ``None`` to include the
              whole Recovery Interval in the plot.
            * ``plot_datetime_index`` : ``True`` to plot x axis with absolute time (:class:`~pandas.DatetimeIndex`),
              or ``False`` to plot data with relative time (starting from second 0). Absolute time is only available for
              datetime data, otherwise relative time is plotted. Default: ``False``
            * ``ax``: pre-existing axes for the plot. Otherwise, a new figure and axes object is created and
              returned.
            * ``figsize``: tuple specifying figure dimensions
            * ``ylims``: list to manually specify y axis limits, float to specify y axis margin
              (see :meth:`matplotlib.axes.Axes.margins` for further information), or ``None`` to automatically
              infer y axis limits.
            * ``plot_onset``: whether to plot CFT onset annotations or not: Default: ``True``
            * ``plot_peak_brady``: whether to plot CFT peak bradycardia annotations or not: Default: ``True``
            * ``plot_mean``: whether to plot CFT mean bradycardia annotations or not. Default: ``True``
            * ``plot_baseline``: whether to plot heart rate baseline annotations or not. Default: ``True``
            * ``plot_poly_fit``: whether to plot CFT polynomial fit annotations or not. Default: ``True``

        Returns
        -------
        fig : :class:`~matplotlib.figure.Figure`
            figure object
        ax : :class:`~matplotlib.axes.Axes`
            axes object

        """
        ax: plt.Axes = kwargs.pop("ax", None)

        if ax is None:
            fig, ax = plt.subplots(figsize=kwargs.get("figsize"))
        else:
            fig = ax.get_figure()

        time_baseline = kwargs.get("time_baseline", self.structure.get("Baseline", 0))
        time_recovery = kwargs.get("time_recovery", self.structure.get("Recovery", 0))

        heartbeats, _ = _prepare_heartbeats(data)
        if heartbeats["r_peak_time"].isna().any():
            raise ValueError(
                "Cannot plot heartbeats without time. The time is missing at positions "
                f"{_positions(heartbeats['r_peak_time'].isna())}; remove or complete them before plotting."
            )
        cft_params = self.compute_cft_parameter(data, return_dict=True)

        # time-indexed heart rate: absolute datetimes or seconds since the first heartbeat
        data = heartbeats.set_index("r_peak_time")[["heart_rate_bpm"]]
        if not (kwargs.get("plot_datetime_index", False) and isinstance(data.index, pd.DatetimeIndex)):
            data.index = pd.Index((data.index - data.index[0]).total_seconds().to_numpy(), name="time")

        times_dict = self._cft_plot_get_cft_times(data, time_baseline, time_recovery)
        df_plot = self._cft_plot_extract_plot_interval(data, times_dict)

        bbox = {
            "fc": (1, 1, 1, plt.rcParams["legend.framealpha"]),
            "ec": plt.rcParams["legend.edgecolor"],
            "boxstyle": "round",
        }

        hr_plot(heart_rate=df_plot, ax=ax, plot_mean=False)
        self._cft_plot_add_phase_annotations(ax, times_dict, **kwargs)
        self._cft_plot_add_param_annotations(data, cft_params, times_dict, ax, bbox, **kwargs)

        self._cft_plot_style_axis(data, ax, **kwargs)

        fig.tight_layout()
        fig.autofmt_xdate(rotation=0, ha="center")
        return fig, ax

    @staticmethod
    def _cft_plot_style_axis(data: pd.DataFrame, ax: plt.Axes, **kwargs):
        ylims = kwargs.get("ylims")
        if isinstance(ylims, tuple | list):
            ax.set_ylim(ylims)
        else:
            ymargin = 0.2
            if isinstance(ylims, float):
                ymargin = ylims
            ax.margins(x=0, y=ymargin)

        if isinstance(data.index, pd.DatetimeIndex):
            ax.set_xlabel("Time")
        else:
            ax.set_xlabel("Time [s]")

    def _cft_plot_get_cft_times(
        self, data: pd.DataFrame, time_baseline: int, time_recovery: int
    ) -> dict[str, int | datetime.datetime]:
        if isinstance(data.index, pd.DatetimeIndex):
            cft_start = data.index[0] + pd.Timedelta(seconds=self.cft_start)
            plot_start = cft_start - pd.Timedelta(seconds=time_baseline)
            cft_end = cft_start + pd.Timedelta(seconds=self.cft_duration)
            plot_end = cft_end + pd.Timedelta(seconds=time_recovery)
        else:
            cft_start = data.index[0] + self.cft_start
            plot_start = cft_start - time_baseline
            cft_end = cft_start + self.cft_duration
            plot_end = cft_end + time_recovery

        cft_times = {
            "plot_start": plot_start,
            "cft_start": cft_start,
            "cft_end": cft_end,
            "plot_end": plot_end,
        }
        return cft_times

    def _cft_plot_extract_plot_interval(
        self, data: pd.DataFrame, times_dict: dict[str, int | datetime.datetime]
    ) -> pd.DataFrame:
        plot_start = times_dict["plot_start"]
        plot_end = times_dict["plot_end"]
        # absolute (label-based) selection of the displayed range, including both ends so that the lines reach the
        # borders of the plot. The features use the half-open intervals of the CFT, see `extract_cft_interval`.
        return data.loc[plot_start:plot_end]

    def _cft_plot_add_phase_annotations(self, ax: plt.Axes, times_dict: dict[str, int | datetime.datetime], **kwargs):
        times = list(zip(list(times_dict.values()), list(times_dict.values())[1:], strict=False))
        # filter empty phases, e.g., when no baseline or no recovery phase is present
        times = list(filter(lambda t: (t[-1] - t[0]) != 0, times))

        bg_colors = kwargs.get("background_color", self.cft_plot_params.get("background_color"))
        if bg_colors is None:
            bg_color_base = kwargs.get("background_base_color", self.cft_plot_params.get("background_base_color"))
            if isinstance(bg_color_base, list):
                bg_colors = bg_color_base
            else:
                bg_colors = list(sns.dark_palette(bg_color_base, n_colors=len(times), reverse=True))
        bg_alphas = kwargs.get("background_alpha", self.cft_plot_params.get("background_alpha"))
        bg_alphas = [bg_alphas] * len(times)
        names = kwargs.get("phase_names", self.cft_plot_params["phase_names"])

        for (start, end), bg_color, bg_alpha, name in zip(times, bg_colors, bg_alphas, names, strict=False):
            ax.axvspan(xmin=start, xmax=end, color=bg_color, alpha=bg_alpha, lw=0)
            ax.text(
                x=start + 0.5 * (end - start),
                y=0.95,
                transform=ax.get_xaxis_transform(),
                s=name,
                zorder=3,
                ha="center",
                va="center",
                color=kwargs.get("phase_text_color"),
            )
        rect = mpatch.Rectangle(
            xy=(0, 0.9),
            width=1,
            height=0.1,
            color="white",
            alpha=0.4,
            zorder=1,
            lw=0,
            transform=ax.transAxes,
        )
        ax.add_patch(rect)

    def _cft_plot_add_param_annotations(self, data, cft_params, times_dict, ax, bbox, **kwargs):
        if kwargs.get("plot_baseline", True):
            self._cft_plot_add_baseline(cft_params, times_dict, ax)
        if kwargs.get("plot_mean", True):
            self._cft_plot_add_mean_bradycardia(data, cft_params, times_dict, ax, bbox)
        if kwargs.get("plot_onset", True):
            self._cft_plot_add_onset(data, cft_params, times_dict, ax, bbox)
        if kwargs.get("plot_peak_brady", True):
            self._cft_plot_add_peak_bradycardia(data, cft_params, times_dict, ax, bbox)
        if kwargs.get("plot_poly_fit", True):
            self._cft_plot_add_poly_fit(data, cft_params, times_dict, ax)

    def _cft_plot_add_peak_bradycardia(
        self,
        data: pd.DataFrame,
        cft_params: dict,
        cft_times: dict,
        ax: plt.Axes,
        bbox: dict,
    ) -> None:
        color_key = "fau"
        if isinstance(data.index, pd.DatetimeIndex):
            brady_loc = cft_params["peak_brady"]
            brady_x = brady_loc
            brady_y = float(data.loc[brady_loc].iloc[0])
        else:
            brady_loc = cft_params["cft_start_idx"] + cft_params["peak_brady_idx"]
            brady_x = data.index[brady_loc]
            brady_y = float(data.iloc[brady_loc].iloc[0])

        hr_baseline = cft_params["baseline_hr"]
        max_hr_cft = float(self.extract_cft_interval(data).max().iloc[0])
        cft_start = cft_times["cft_start"]

        color = getattr(colors_all, color_key)
        color_adjust = getattr(colors_all, f"{color_key}_dark")

        # Peak Bradycardia vline
        ax.axvline(x=brady_x, ls="--", lw=2, alpha=0.6, color=color)

        # Peak Bradycardia marker
        ax.plot(
            brady_x,
            brady_y,
            color=color,
            marker="o",
            markersize=7,
        )

        # Peak Bradycardia hline
        xmax = brady_x + pd.Timedelta(seconds=20) if isinstance(data.index, pd.DatetimeIndex) else brady_x + 20

        ax.hlines(
            y=brady_y,
            xmin=brady_x,
            xmax=xmax,
            ls="--",
            lw=2,
            color=color_adjust,
            alpha=0.6,
        )

        # Peak Bradycardia arrow
        if isinstance(data.index, pd.DatetimeIndex):
            brady_x_offset = brady_x + pd.Timedelta(seconds=10)
        else:
            brady_x_offset = brady_x + 10

        ax.annotate(
            "",
            xy=(brady_x_offset, brady_y),
            xytext=(brady_x_offset, hr_baseline),
            arrowprops={
                "arrowstyle": "<->",
                "lw": 2,
                "color": color_adjust,
                "shrinkA": 0.0,
                "shrinkB": 0.0,
            },
        )

        # Peak Bradycardia Text
        ax.annotate(
            "$Peak_{CFT}$: " + "{:.1f} %".format(cft_params["peak_brady_percent"]),
            xy=(brady_x_offset, brady_y),
            xytext=(10, -5),
            textcoords="offset points",
            bbox=bbox,
            ha="left",
            va="top",
        )

        # Peak Bradycardia Latency arrow
        ax.annotate(
            "",
            xy=(cft_start, max_hr_cft),
            xytext=(brady_x, max_hr_cft),
            arrowprops={
                "arrowstyle": "<->",
                "lw": 2,
                "color": color,
                "shrinkA": 0.0,
                "shrinkB": 0.0,
            },
        )

        # Peak Bradycardia Latency Text
        ax.annotate(
            "$Latency_{CFT}$: " + "{:.1f} s".format(cft_params["peak_brady_latency"]),
            xy=(brady_x, max_hr_cft),
            xytext=(-7.5, 10),
            textcoords="offset points",
            bbox=bbox,
            ha="right",
            va="bottom",
        )

    def _cft_plot_add_baseline(
        self,
        cft_params: dict,
        cft_times: dict,
        ax: plt.Axes,
    ) -> None:
        color_key = "tech"

        # Baseline HR
        ax.hlines(
            y=cft_params["baseline_hr"],
            xmin=cft_times["plot_start"],
            xmax=cft_times["cft_end"],
            ls="--",
            lw=2,
            color=getattr(colors_all, color_key),
            alpha=0.6,
        )

    def _cft_plot_add_mean_bradycardia(
        self,
        data: pd.DataFrame,
        cft_params: dict,
        cft_times: dict,
        ax: plt.Axes,
        bbox: dict,
    ) -> None:
        color_key = "wiso"
        mean_hr = cft_params["mean_hr_bpm"]
        cft_start = cft_times["cft_start"]
        cft_end = cft_times["cft_end"]

        # Mean HR during CFT
        ax.hlines(
            y=mean_hr,
            xmin=cft_start,
            xmax=cft_end,
            ls="--",
            lw=2,
            color=getattr(colors_all, color_key),
            alpha=0.6,
        )

        x_offset = cft_end - pd.Timedelta(seconds=5) if isinstance(data.index, pd.DatetimeIndex) else cft_end - 5

        # Mean Bradycardia arrow
        ax.annotate(
            "",
            xy=(x_offset, mean_hr),
            xytext=(x_offset, cft_params["baseline_hr"]),
            arrowprops={
                "arrowstyle": "<->",
                "lw": 2,
                "color": getattr(colors_all, f"{color_key}_dark"),
                "shrinkA": 0.0,
                "shrinkB": 0.0,
            },
        )

        # Mean Bradycardia Text
        ax.annotate(
            "$Mean_{CFT}$: " + "{:.1f} %".format(cft_params["mean_brady_percent"]),
            xy=(x_offset, mean_hr),
            xytext=(-5, -5),
            textcoords="offset points",
            bbox=bbox,
            ha="right",
            va="top",
        )

    def _cft_plot_add_onset(
        self,
        data: pd.DataFrame,
        cft_params: dict,
        cft_times: dict,
        ax: plt.Axes,
        bbox: dict,
    ) -> None:
        color_key = "med"
        color = getattr(colors_all, color_key)

        if pd.isna(cft_params["onset_idx"]):
            # no onset (fewer than three consecutive beats below baseline): nothing to annotate
            return

        if isinstance(data.index, pd.DatetimeIndex):
            onset_idx = cft_params["onset"]
            onset_x = onset_idx
            onset_y = float(data.loc[onset_idx].iloc[0])
        else:
            onset_idx = cft_params["cft_start_idx"] + cft_params["onset_idx"]
            onset_y = float(data.iloc[onset_idx].iloc[0])
            onset_x = data.index[onset_idx]

        # CFT Onset vline
        ax.axvline(onset_x, ls="--", lw=2, alpha=0.6, color=color)

        # CFT Onset marker
        ax.plot(
            onset_x,
            onset_y,
            color=color,
            marker="o",
            markersize=7,
        )

        # CFT Onset arrow
        ax.annotate(
            "",
            xy=(onset_x, onset_y),
            xytext=(cft_times["cft_start"], onset_y),
            arrowprops={
                "arrowstyle": "<->",
                "lw": 2,
                "color": color,
                "shrinkA": 0.0,
                "shrinkB": 0.0,
            },
        )

        # CFT Onset Text
        ax.annotate(
            "$Onset_{CFT}$: " + "{:.1f} s".format(cft_params["onset_latency"]),
            xy=(onset_x, onset_y),
            xytext=(-10, -10),
            textcoords="offset points",
            bbox=bbox,
            ha="right",
            va="top",
        )

    def _cft_plot_add_poly_fit(
        self,
        data: pd.DataFrame,
        cft_params: dict,
        times_dict: dict,
        ax: plt.Axes,
    ) -> None:
        color_key = "phil"
        df_cft = self.extract_cft_interval(data)
        # time zero of the polynomial is the start of the CFT Interval
        x_poly = df_cft.index - times_dict["cft_start"]
        x_poly = np.asarray(x_poly.total_seconds() if isinstance(df_cft.index, pd.DatetimeIndex) else x_poly)
        y_poly = cft_params["poly_fit_a2"] * x_poly**2 + cft_params["poly_fit_a1"] * x_poly + cft_params["poly_fit_a0"]

        ax.plot(
            df_cft.index,
            y_poly,
            lw=2,
            color=getattr(colors_all, color_key),
            alpha=0.6,
            zorder=2,
        )
