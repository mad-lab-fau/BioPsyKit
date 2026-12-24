import math
import warnings
from typing import ClassVar

import neurokit2 as nk
import numpy as np
import pandas as pd
from typing_extensions import Self

from biopsykit.signals._base_extraction import HANDLE_MISSING_EVENTS, CanHandleMissingEventsMixin
from biopsykit.signals.ecg._rpeak_validation import _call_backend, _validate_sampling_rate_hz
from biopsykit.signals.ecg.event_extraction import BaseEcgExtraction
from biopsykit.utils.dtypes import EcgRawDataFrame, is_ecg_raw_dataframe
from biopsykit.utils.exceptions import (
    EcgProcessingError,
    InsufficientRPeaksError,
    InsufficientSignalDurationError,
    ValidationError,
)

__all__ = ["RPeakExtractionNeurokit"]


class RPeakExtractionNeurokit(BaseEcgExtraction, CanHandleMissingEventsMixin):
    """Algorithm to extract R-peaks based on the NeuroKit2 algorithm.

    The R-peak is estimated using the NeuroKit2 algorithm, which is based on the Pan-Tompkins algorithm.

    For more information on the NeuroKit2 library, see [Mak21]_.

    Invalid parameters and invalid input are always errors: an unsupported ``method`` or an invalid
    ``handle_missing_events`` raise :class:`ValueError`, an invalid ``sampling_rate_hz`` raises
    :class:`~biopsykit.utils.exceptions.EcgProcessingError`, an ``ecg`` that is not a valid ECG dataframe with
    exactly one real-valued numeric column raises :class:`~biopsykit.utils.exceptions.ValidationError`, and infinite
    ECG values raise :class:`ValueError`. These errors do not depend on ``handle_missing_events``.

    The following cases of unavailable R-peaks follow ``handle_missing_events``:

    * a signal shorter than the minimum duration of the method (``MIN_DURATION_S`` = 1 s, or the larger value in
      ``METHOD_MIN_DURATION_S``; including empty signals and a single sample):
      :class:`~biopsykit.utils.exceptions.InsufficientSignalDurationError`
    * a signal that contains only missing values, or a detection with fewer than four R-peaks:
      :class:`~biopsykit.utils.exceptions.InsufficientRPeaksError` (a subclass of
      :class:`~biopsykit.utils.exceptions.EcgProcessingError`)

    ``"raise"`` raises the error, ``"warn"`` emits a warning and ``"ignore"`` is silent. ``"warn"`` and ``"ignore"``
    return an empty, typed ``points_`` table and an ``ecg_processed_`` table on the input index, with zero peak
    indicators and missing quality/heart rate. Results are cleared before every call, including failed reruns.
    Consumers must handle empty R-peak results before applying outlier correction or HRV extraction.

    **Duration limits.** The default method ``"neurokit"`` fails inside NeuroKit for signals of up to 0.74 s (all
    sampling rates from 50 to 2000 Hz), hence ``MIN_DURATION_S = 1`` s. Two other methods fail for longer signals
    and have their own minimum in ``METHOD_MIN_DURATION_S`` (a shorter signal follows the duration policy above):
    ``"manikandan2012"`` fails for up to 2.48 s on the example ECGs (3 s minimum), and ``"khamis2016"`` fails for up
    to 1.85 s at 1000 Hz and 3.7 s at 2000 Hz (4 s minimum). ``"khamis2016"`` does not work at 50 Hz at all. These
    measurements used NeuroKit 0.2.13 on simulated ECG and the two example ECGs. Other failures inside NeuroKit are
    not predictable from the duration (e.g., ``"gamboa2008"`` fails for the example ECG of any duration and
    ``"manikandan2012"`` fails sporadically for some simulated signal lengths); they raise
    :class:`~biopsykit.utils.exceptions.EcgProcessingError` (with the NeuroKit error as ``__cause__``) and are never
    swallowed. If only the NeuroKit signal quality estimation fails (it needs about 4 s of signal), the detected
    R-peaks are kept, ``r_peak_quality`` and ``ecg_quality`` are NaN, and a warning is emitted. Like the warning for
    missing samples, it is not emitted with ``handle_missing_events="ignore"``.

    If the signal contains some missing values, a warning names the number of missing samples (unless
    ``handle_missing_events`` is ``"ignore"``). NeuroKit detects no R-peaks after the first missing sample, so the
    detection runs on a copy in which each gap is filled with the last valid value before it (leading gaps with the
    first valid value). R-peaks within gaps are discarded, ``rr_interval_ms`` and ``heart_rate_bpm`` of an R-peak whose
    interval to the next R-peak spans missing samples are NaN, and ``ecg_quality`` and the interpolated
    ``heart_rate_bpm`` of ``ecg_processed_`` are NaN at missing samples. Signals without missing values are processed
    as before.

    Parameters
    ----------
    handle_missing_events : one of {"warn", "raise", "ignore"}, optional
        How to handle unavailable R-peaks (see above). Default: "warn"
    method : str, optional
        R-peak detection method passed to :func:`neurokit2.ecg_peaks`. Must be one of ``SUPPORTED_METHODS``
        (NeuroKit method names and aliases, case-insensitive). Default: "neurokit"

    Raises
    ------
    ValueError
        If ``method`` or ``handle_missing_events`` is invalid, or ``ecg`` contains infinite values.
    EcgProcessingError
        If ``sampling_rate_hz`` is invalid, or if the NeuroKit peak detection fails on valid input (also malformed
        detection output).
    ValidationError
        If ``ecg`` is not an ECG dataframe with exactly one real-valued numeric column.
    InsufficientSignalDurationError
        If the signal is shorter than the minimum duration of the method and ``handle_missing_events="raise"``.
    InsufficientRPeaksError
        If the signal contains only missing values or at most three distinct R-peaks are detected and
        ``handle_missing_events="raise"``.

    References
    ----------
    .. [Mak21] Makowski, D., Pham, T., Lau, Z. J., Brammer, J. C., Lesspinasse, F., Pham, H., Schölzel, C., & S.H. Chen
        (2021). NeuroKit2: A Python Toolbox for Neurophysiological Signal Processing. Behavior Research Methods.
        https://doi.org/10.3758/s13428-020-01516-y

    """

    #: Minimum signal duration in seconds. The default NeuroKit detector fails for signals of 0.5 s or less (smoothing
    #: windows), measured for sampling rates from 50 to 2000 Hz.
    MIN_DURATION_S: ClassVar[float] = 1.0

    #: Minimum signal duration in seconds for detector methods that need more than ``MIN_DURATION_S`` (measured on
    #: simulated ECG and the two example ECGs for sampling rates from 50 to 2000 Hz, plus a safety margin, rounded up
    #: to 0.5 s). See the class docstring.
    METHOD_MIN_DURATION_S: ClassVar[dict[str, float]] = {
        **dict.fromkeys(("manikandan", "manikandan2012"), 3.0),
        **dict.fromkeys(("khamis", "khamis2016", "unsw"), 4.0),
    }

    #: Minimum number of detected R-peaks (exclusive): detections with this many or fewer peaks are "too few".
    _MAX_TOO_FEW_RPEAKS: ClassVar[int] = 3

    #: R-peak detection methods of :func:`neurokit2.ecg_peaks` (NeuroKit2 0.2.x, ``ecg_findpeaks``), incl. aliases.
    SUPPORTED_METHODS: ClassVar[tuple[str, ...]] = (
        "neurokit",
        "nk",
        "nk2",
        "neurokit2",
        "pantompkins",
        "pantompkins1985",
        "nabian",
        "nabian2018",
        "gamboa",
        "gamboa2008",
        "ssf",
        "slopesumfunction",
        "zong",
        "zong2003",
        "wqrs",
        "hamilton",
        "hamilton2002",
        "christov",
        "christov2004",
        "engzee",
        "engzee2012",
        "engzeemod",
        "engzeemod2012",
        "manikandan",
        "manikandan2012",
        "elgendi",
        "elgendi2010",
        "kalidas",
        "kalidas2017",
        "swt",
        "khamis",
        "khamis2016",
        "unsw",
        "martinez",
        "martinez2004",
        "rodrigues",
        "rodrigues2020",
        "rodrigues2021",
        "asi",
        "vg",
        "vgraph",
        "fastnvg",
        "emrich",
        "emrich2023",
        "koka",
        "koka2022",
        "promac",
        "all",
    )

    method: str

    ecg_processed_: pd.DataFrame

    def __init__(self, handle_missing_events: HANDLE_MISSING_EVENTS = "warn", method: str = "neurokit"):
        """Initialize new ``RPeakExtractionNeurokit`` algorithm instance.

        Parameters
        ----------
        handle_missing_events : one of {"warn", "raise", "ignore"}, optional
            How to handle unavailable R-peaks (too short signal, only missing values, too few R-peaks).
            Default: "warn"
        method : str, optional
            R-peak detection method passed to :func:`neurokit2.ecg_peaks`. Default: "neurokit"

        """
        self.method = method
        super().__init__(handle_missing_events=handle_missing_events)

    def _assert_params(self) -> None:
        """Raise ``ValueError`` if ``handle_missing_events`` or ``method`` is invalid."""
        self._check_valid_missing_handling()
        self._check_valid_method()

    def _min_duration_s(self) -> float:
        """Minimum signal duration in seconds for the configured method."""
        return max(self.MIN_DURATION_S, self.METHOD_MIN_DURATION_S.get(str(self.method).lower(), 0.0))

    def _check_valid_method(self) -> None:
        if not isinstance(self.method, str) or self.method.lower() not in self.SUPPORTED_METHODS:
            raise ValueError(f"Invalid method {self.method!r}. Must be one of {list(self.SUPPORTED_METHODS)}.")

    def extract(
        self,
        *,
        ecg: EcgRawDataFrame,
        sampling_rate_hz: float,
    ) -> Self:
        """Extract R-peaks from the ECG signal.

        Parameters
        ----------
        ecg : :obj:`~biopsykit.utils.dtypes.EcgRawDataFrame`
            ECG signal (dataframe with the single column ``ecg``)
        sampling_rate_hz : float
            Sampling rate of the ECG signal in Hz

        Returns
        -------
        Self
            The instance with ``points_`` and ``ecg_processed_`` set.

        Raises
        ------
        ValueError
            If ``method`` or ``handle_missing_events`` is invalid, or ``ecg`` contains infinite values.
        EcgProcessingError
            If ``sampling_rate_hz`` is invalid, or if the NeuroKit peak detection fails on valid input (also malformed
            detection output).
        ValidationError
            If ``ecg`` is not an ECG dataframe with exactly one real-valued numeric column.
        InsufficientSignalDurationError
            If the signal is shorter than the minimum duration of the method and ``handle_missing_events="raise"``.
        InsufficientRPeaksError
            If the signal contains only missing values or at most three distinct R-peaks are detected and
            ``handle_missing_events="raise"``.

        """
        self.__dict__.pop("points_", None)
        self.__dict__.pop("ecg_processed_", None)
        self._assert_params()
        sampling_rate_hz = _validate_sampling_rate_hz(sampling_rate_hz, "sampling_rate_hz")
        is_ecg_raw_dataframe(ecg)
        if len(ecg.columns) > 1:
            raise ValidationError("Dataframe must have only one column to be converted to a Series!")
        ecg = ecg["ecg"]
        self._validate_signal_values(ecg)

        min_duration_s = self._min_duration_s()
        min_samples = math.ceil(min_duration_s * sampling_rate_hz)
        if len(ecg) < min_samples:
            return self._handle_unavailable(
                InsufficientSignalDurationError(
                    f"The ECG signal has {len(ecg)} samples ({len(ecg) / sampling_rate_hz:.3g} s at "
                    f"{sampling_rate_hz:g} Hz), but R-peak extraction with method '{self.method}' requires at least "
                    f"{min_duration_s:g} s ({min_samples} samples)."
                ),
                ecg,
            )

        n_missing = int(ecg.isna().sum())
        if n_missing == len(ecg):
            return self._handle_unavailable(
                InsufficientRPeaksError("No R-peaks can be detected: the ECG signal contains only missing values."),
                ecg,
            )
        missing = ecg.isna().to_numpy()
        if n_missing > 0:
            if self.handle_missing_events != "ignore":
                warnings.warn(
                    f"The ECG signal contains {n_missing} missing samples (of {len(ecg)}). No R-peaks are detected "
                    "in missing segments, and RR intervals and heart rate that span missing samples are NaN.",
                    UserWarning,
                    stacklevel=2,
                )
            # NeuroKit detects no R-peaks after the first NaN sample, so detect on a gap-filled copy and discard
            # everything that falls into the gaps afterwards.
            ecg_detect = ecg.astype("float64").ffill().bfill()
        else:
            ecg_detect = ecg

        instant_peaks, rpeak_idx, positions = self._detect_r_peaks(ecg_detect, sampling_rate_hz, missing)

        n_distinct = len(np.unique(positions))
        if n_distinct <= self._MAX_TOO_FEW_RPEAKS:
            return self._handle_unavailable(
                InsufficientRPeaksError(
                    f"Too few R peaks detected ({n_distinct}; more than {self._MAX_TOO_FEW_RPEAKS} are "
                    "required). Please check your ECG signal."
                ),
                ecg,
            )
        if len(positions) != n_distinct or (np.diff(positions) <= 0).any():
            raise EcgProcessingError(
                f"R-peak detection with method '{self.method}' returned non-unique or non-increasing R-peak positions."
            )

        ecg_processed = self._build_ecg_processed(ecg, ecg_detect, instant_peaks, rpeak_idx, sampling_rate_hz, missing)
        rpeaks = self._extract_r_peaks(ecg_processed, rpeak_idx, sampling_rate_hz=sampling_rate_hz, missing=missing)

        rpeaks = rpeaks.assign(heart_rate_bpm=(60 / rpeaks["rr_interval_ms"]) * 1000)
        ecg_processed = ecg_processed.assign(heart_rate_bpm=self._interpolate_heart_rate(rpeaks, missing))

        self.ecg_processed_ = ecg_processed
        self.points_ = rpeaks

        return self

    def _detect_r_peaks(
        self, ecg_detect: pd.Series, sampling_rate_hz: float, missing: np.ndarray
    ) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
        """Run the NeuroKit R-peak detection and discard R-peaks at missing samples."""
        instant_peaks, rpeak_idx = _call_backend(
            f"R-peak detection with method '{self.method}'",
            nk.ecg_peaks,
            ecg_detect,
            sampling_rate=int(sampling_rate_hz),
            method=self.method,
        )
        positions = self._validate_positions(rpeak_idx, len(ecg_detect))
        instant_peaks = np.squeeze(instant_peaks.to_numpy())
        if missing.any():
            instant_peaks = np.where(missing, 0, instant_peaks)
            positions = positions[~missing[positions]]
        rpeak_idx = pd.DataFrame(positions, columns=["r_peak_sample"])
        rpeak_idx.index.name = "heartbeat_id"
        return instant_peaks, rpeak_idx, positions

    @staticmethod
    def _interpolate_heart_rate(rpeaks: pd.DataFrame, missing: np.ndarray) -> np.ndarray:
        """Interpolate the heart rate of the R-peaks to all samples; NaN at missing samples."""
        x_new = np.arange(0, len(missing))
        if not missing.any():
            return _call_backend(
                "Heart rate interpolation",
                nk.signal_interpolate,
                x_values=np.squeeze(rpeaks["r_peak_sample"].values),
                y_values=np.squeeze(rpeaks["heart_rate_bpm"].values),
                x_new=x_new,
            )
        hr_valid = rpeaks.dropna(subset=["heart_rate_bpm"])
        if len(hr_valid) < 2:
            return np.full(len(missing), np.nan)
        heart_rate = np.asarray(
            _call_backend(
                "Heart rate interpolation",
                nk.signal_interpolate,
                x_values=hr_valid["r_peak_sample"].to_numpy(),
                y_values=hr_valid["heart_rate_bpm"].to_numpy(),
                x_new=x_new,
            ),
            dtype=float,
        )
        heart_rate[missing] = np.nan
        return heart_rate

    @staticmethod
    def _validate_signal_values(ecg: pd.Series) -> None:
        """Check that the ECG is real-valued numeric (ValidationError) and finite or missing (ValueError)."""
        dtype = ecg.dtype
        if len(ecg) > 0 and (
            not pd.api.types.is_numeric_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_complex_dtype(dtype)
        ):
            raise ValidationError("The column 'ecg' must be real-valued numeric.")
        if np.isinf(ecg.to_numpy(dtype=float, na_value=np.nan)).any():
            raise ValueError("The ECG signal must not contain infinite values.")

    def _validate_positions(self, rpeak_idx: object, n_samples: int) -> np.ndarray:
        """Return the detected positions as integer array or raise ``EcgProcessingError`` for malformed output."""
        try:
            positions = np.asarray(rpeak_idx["ECG_R_Peaks"])
            valid = positions.ndim == 1 and (len(positions) == 0 or np.issubdtype(positions.dtype, np.integer))
        except Exception as e:
            raise EcgProcessingError(f"R-peak detection with method '{self.method}' returned malformed output.") from e
        if not valid or (len(positions) > 0 and (positions.min() < 0 or positions.max() >= n_samples)):
            raise EcgProcessingError(f"R-peak detection with method '{self.method}' returned malformed output.")
        return positions.astype(int)

    def _handle_unavailable(self, error: ValueError, ecg: pd.Series) -> Self:
        """Apply ``handle_missing_events`` to an unavailable-R-peaks error: raise, or warn and return empty results."""
        if self.handle_missing_events == "raise":
            raise error
        if self.handle_missing_events == "warn":
            warnings.warn(
                f"{error} If you want to ignore this warning, set handle_missing_events to 'ignore'.",
                UserWarning,
                stacklevel=3,
            )
        self._set_empty_results(ecg)
        return self

    def _set_empty_results(self, ecg: pd.Series) -> None:
        self.points_ = pd.DataFrame(
            {
                "r_peak_time": pd.Series(dtype=ecg.index.dtype),
                "r_peak_sample": pd.Series(dtype="int64"),
                "rr_interval_ms": pd.Series(dtype="float64"),
                "r_peak_quality": pd.Series(dtype="float64"),
                "heart_rate_bpm": pd.Series(dtype="float64"),
            },
            index=pd.RangeIndex(0, name="heartbeat_id"),
        )
        self.ecg_processed_ = (
            ecg.to_frame("ecg")
            .assign(r_peak_indicator=0, ecg_quality=np.nan, r_peak_outlier=0, heart_rate_bpm=np.nan)
            .astype(
                {"ecg": "Float64", "r_peak_indicator": "Int64", "ecg_quality": "Float64", "r_peak_outlier": "Int64"}
            )
        )

    def _build_ecg_processed(
        self,
        ecg: pd.Series,
        ecg_detect: pd.Series,
        instant_peaks: np.ndarray,
        rpeak_idx: pd.DataFrame,
        sampling_rate_hz: float,
        missing: np.ndarray,
    ) -> pd.DataFrame:
        # compute quality indicator. The quality estimation needs a minimum signal length (about 4 s); if it fails, the
        # detected R-peaks are still valid and are kept with missing quality.
        try:
            quality = nk.ecg_quality(
                ecg_detect, rpeaks=rpeak_idx.squeeze().to_numpy(), sampling_rate=int(sampling_rate_hz)
            )
            if missing.any():
                quality = np.where(missing, np.nan, np.asarray(quality, dtype=float))
        except Exception as e:  # noqa: BLE001
            if self.handle_missing_events != "ignore":
                warnings.warn(
                    f"The ECG signal quality could not be estimated ({e}). The R-peaks are kept, but "
                    "'r_peak_quality' and 'ecg_quality' are NaN.",
                    UserWarning,
                    stacklevel=4,
                )
            quality = np.full(len(ecg), np.nan)

        # construct new dataframe
        ecg_result = pd.DataFrame(
            {
                "ecg": ecg,
                "r_peak_indicator": instant_peaks,
                "ecg_quality": quality,
                "r_peak_outlier": np.zeros(len(ecg)),
            },
            index=ecg.index,
        )
        return ecg_result.astype(
            {"ecg": "Float64", "ecg_quality": "Float64", "r_peak_indicator": "Int64", "r_peak_outlier": "Int64"}
        )

    @staticmethod
    def _extract_r_peaks(
        ecg_result: pd.DataFrame,
        rpeak_idx: pd.DataFrame,
        sampling_rate_hz: float,
        missing: np.ndarray | None = None,
    ) -> pd.DataFrame:
        # copy new dataframe consisting of R peaks indices (and their respective quality indicator)
        rpeaks = ecg_result.loc[ecg_result["r_peak_indicator"] == 1.0, ["ecg_quality"]]
        rpeaks = rpeaks.rename(columns={"ecg_quality": "r_peak_quality"})
        rpeaks = rpeaks.assign(r_peak_sample=rpeak_idx.squeeze().to_numpy())
        # compute RR interval
        rpeaks = rpeaks.assign(rr_interval_ms=(rpeaks["r_peak_sample"].diff().shift(-1) / sampling_rate_hz) * 1000)
        if missing is not None and missing.any():
            # an RR interval (from this R-peak to the next) that spans missing samples is unknown
            n_missing_before = np.concatenate([[0], np.cumsum(missing)])
            samples = rpeaks["r_peak_sample"].to_numpy()
            spans_gap = np.zeros(len(samples), dtype=bool)
            spans_gap[:-1] = n_missing_before[samples[1:]] > n_missing_before[samples[:-1] + 1]
            rpeaks.loc[spans_gap, "rr_interval_ms"] = np.nan
        # Estimate only the unobserved terminal interval from measured intervals, excluding the missing value.
        rpeaks.iloc[-1, rpeaks.columns.get_loc("rr_interval_ms")] = rpeaks["rr_interval_ms"].mean()
        rpeaks = rpeaks[["r_peak_sample", "rr_interval_ms", "r_peak_quality"]]
        rpeaks.index.name = "r_peak_time"
        rpeaks = rpeaks.reset_index()
        rpeaks.index.name = "heartbeat_id"

        rpeaks = rpeaks.astype({"r_peak_sample": int, "rr_interval_ms": float, "r_peak_quality": float})
        return rpeaks
