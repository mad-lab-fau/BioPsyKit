import math
import warnings
from typing import ClassVar

import neurokit2 as nk
import numpy as np
import pandas as pd
from typing_extensions import Self

from biopsykit.signals._base_extraction import HANDLE_MISSING_EVENTS, CanHandleMissingEventsMixin
from biopsykit.signals.ecg._rpeak_validation import _call_backend, _validate_ecg_input, _validate_sampling_rate_hz
from biopsykit.signals.ecg.event_extraction import BaseEcgExtraction
from biopsykit.utils.dtypes import EcgRawDataFrame
from biopsykit.utils.exceptions import (
    EcgProcessingError,
    InsufficientRPeaksError,
    InsufficientSignalDurationError,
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
    ``handle_missing_events`` is ``"ignore"``): the NeuroKit detection can miss R-peaks around missing values. The
    detection itself is not changed.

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
        _validate_ecg_input(ecg, single_column=True)
        ecg = ecg["ecg"]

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
        if n_missing > 0 and self.handle_missing_events != "ignore":
            warnings.warn(
                f"The ECG signal contains {n_missing} missing samples (of {len(ecg)}). R-peaks around missing "
                "samples can be missed by the detection. Impute or remove missing samples first if this is not "
                "intended.",
                UserWarning,
                stacklevel=2,
            )

        instant_peaks, rpeak_idx = _call_backend(
            f"R-peak detection with method '{self.method}'",
            nk.ecg_peaks,
            ecg,
            sampling_rate=int(sampling_rate_hz),
            method=self.method,
        )
        positions = self._validate_positions(rpeak_idx, len(ecg))
        rpeak_idx = pd.DataFrame(positions, columns=["r_peak_sample"])
        rpeak_idx.index.name = "heartbeat_id"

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

        indicator = self._validate_indicator(instant_peaks, positions, len(ecg))

        ecg_processed = self._build_ecg_processed(ecg, indicator, rpeak_idx, sampling_rate_hz)
        rpeaks = self._extract_r_peaks(ecg_processed, rpeak_idx, sampling_rate_hz=sampling_rate_hz)

        rpeaks = rpeaks.assign(heart_rate_bpm=(60 / rpeaks["rr_interval_ms"]) * 1000)
        heart_rate_interpolated = _call_backend(
            "Heart rate interpolation",
            nk.signal_interpolate,
            x_values=np.squeeze(rpeaks["r_peak_sample"].values),
            y_values=np.squeeze(rpeaks["heart_rate_bpm"].values),
            x_new=np.arange(0, len(ecg_processed)),
        )
        ecg_processed = ecg_processed.assign(heart_rate_bpm=heart_rate_interpolated)

        self.ecg_processed_ = ecg_processed
        self.points_ = rpeaks

        return self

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

    def _validate_indicator(self, instant_peaks: object, positions: np.ndarray, n_samples: int) -> np.ndarray:
        """Return the R-peak indicator array after checking that it marks exactly the detected positions.

        The R-peak times and samples both derive from the positions. An indicator array that disagrees with them
        (shifted, all zero, wrong length) is malformed backend output and raises ``EcgProcessingError``.
        """
        message = f"R-peak detection with method '{self.method}' returned inconsistent R-peak indicators and positions."
        try:
            indicator = np.asarray(instant_peaks["ECG_R_Peaks"])
            consistent = (
                indicator.shape == (n_samples,)
                and np.isin(indicator, (0, 1)).all()
                and np.array_equal(np.flatnonzero(indicator == 1), positions)
            )
        except Exception as e:
            raise EcgProcessingError(message) from e
        if not consistent:
            raise EcgProcessingError(message)
        return indicator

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
        self, ecg: pd.Series, instant_peaks: np.ndarray, rpeak_idx: pd.DataFrame, sampling_rate_hz: float
    ) -> pd.DataFrame:
        # compute quality indicator. The quality estimation needs a minimum signal length (about 4 s); if it fails, the
        # detected R-peaks are still valid and are kept with missing quality.
        try:
            quality = nk.ecg_quality(ecg, rpeaks=rpeak_idx.squeeze().to_numpy(), sampling_rate=int(sampling_rate_hz))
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
    def _extract_r_peaks(ecg_result: pd.DataFrame, rpeak_idx: pd.DataFrame, sampling_rate_hz: float) -> pd.DataFrame:
        # R-peak times and samples both derive from the validated detected positions
        positions = rpeak_idx["r_peak_sample"].to_numpy()
        rpeaks = ecg_result.iloc[positions][["ecg_quality"]]
        rpeaks = rpeaks.rename(columns={"ecg_quality": "r_peak_quality"})
        rpeaks = rpeaks.assign(r_peak_sample=positions)
        # compute RR interval
        rpeaks = rpeaks.assign(rr_interval_ms=(rpeaks["r_peak_sample"].diff().shift(-1) / sampling_rate_hz) * 1000)
        # Estimate only the unobserved terminal interval from measured intervals, excluding the missing value.
        rpeaks.iloc[-1, rpeaks.columns.get_loc("rr_interval_ms")] = rpeaks["rr_interval_ms"].mean()
        rpeaks = rpeaks[["r_peak_sample", "rr_interval_ms", "r_peak_quality"]]
        rpeaks.index.name = "r_peak_time"
        rpeaks = rpeaks.reset_index()
        rpeaks.index.name = "heartbeat_id"

        rpeaks = rpeaks.astype({"r_peak_sample": int, "rr_interval_ms": float, "r_peak_quality": float})
        return rpeaks
