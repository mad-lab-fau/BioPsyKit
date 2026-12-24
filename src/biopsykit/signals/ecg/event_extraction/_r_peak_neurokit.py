import math
import warnings
from typing import ClassVar

import neurokit2 as nk
import numpy as np
import pandas as pd
from typing_extensions import Self

from biopsykit.signals._base_extraction import HANDLE_MISSING_EVENTS, CanHandleMissingEventsMixin
from biopsykit.signals.ecg._rpeak_validation import _validate_sampling_rate_hz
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
    :class:`~biopsykit.utils.exceptions.EcgProcessingError`, and an ``ecg`` that is not a valid ECG dataframe with
    exactly one column raises :class:`~biopsykit.utils.exceptions.ValidationError`. These errors do not depend on
    ``handle_missing_events``.

    The following cases of unavailable R-peaks follow ``handle_missing_events``:

    * a signal shorter than ``MIN_DURATION_S`` seconds (including empty signals and a single sample):
      :class:`~biopsykit.utils.exceptions.InsufficientSignalDurationError`
    * a signal that contains only missing values, or a detection with fewer than four R-peaks:
      :class:`~biopsykit.utils.exceptions.InsufficientRPeaksError` (a subclass of
      :class:`~biopsykit.utils.exceptions.EcgProcessingError`)

    ``"raise"`` raises the error, ``"warn"`` emits a warning and ``"ignore"`` is silent. ``"warn"`` and ``"ignore"``
    return an empty, typed ``points_`` table and an ``ecg_processed_`` table on the input index, with zero peak
    indicators and missing quality/heart rate. Results are cleared before every call, including failed reruns.
    Consumers must handle empty R-peak results before applying outlier correction or HRV extraction.

    Failures of the NeuroKit peak detection on valid input are never swallowed: they raise
    :class:`~biopsykit.utils.exceptions.EcgProcessingError` (with the NeuroKit error as ``__cause__``). Other
    detector methods than the default ``"neurokit"`` may fail on short but sufficiently long signals this way
    (e.g., ``"manikandan2012"`` needs more than 2.25 s). If only the NeuroKit signal quality estimation fails
    (it needs about 4 s of signal), the detected R-peaks are kept, ``r_peak_quality`` and ``ecg_quality`` are NaN, and
    a warning is emitted (unless ``handle_missing_events`` is ``"ignore"``).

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
        If ``method`` or ``handle_missing_events`` is invalid.
    EcgProcessingError
        If ``sampling_rate_hz`` is invalid, or if the NeuroKit peak detection fails on valid input.
    ValidationError
        If ``ecg`` is not an ECG dataframe with exactly one column.
    InsufficientSignalDurationError
        If the signal is shorter than ``MIN_DURATION_S`` seconds and ``handle_missing_events="raise"``.
    InsufficientRPeaksError
        If the signal contains only missing values or fewer than four R-peaks are detected and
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
            If ``method`` or ``handle_missing_events`` is invalid.
        EcgProcessingError
            If ``sampling_rate_hz`` is invalid, or if the NeuroKit peak detection fails on valid input.
        ValidationError
            If ``ecg`` is not an ECG dataframe with exactly one column.
        InsufficientSignalDurationError
            If the signal is shorter than ``MIN_DURATION_S`` seconds and ``handle_missing_events="raise"``.
        InsufficientRPeaksError
            If the signal contains only missing values or fewer than four R-peaks are detected and
            ``handle_missing_events="raise"``.

        """
        self.__dict__.pop("points_", None)
        self.__dict__.pop("ecg_processed_", None)
        self._check_valid_missing_handling()
        self._check_valid_method()
        sampling_rate_hz = _validate_sampling_rate_hz(sampling_rate_hz, "sampling_rate_hz")
        is_ecg_raw_dataframe(ecg)
        if len(ecg.columns) > 1:
            raise ValidationError("Dataframe must have only one column to be converted to a Series!")
        ecg = ecg["ecg"]

        min_samples = math.ceil(self.MIN_DURATION_S * sampling_rate_hz)
        if len(ecg) < min_samples:
            return self._handle_unavailable(
                InsufficientSignalDurationError(
                    f"The ECG signal has {len(ecg)} samples ({len(ecg) / sampling_rate_hz:.3g} s at "
                    f"{sampling_rate_hz:g} Hz), but R-peak extraction requires at least {self.MIN_DURATION_S:g} s "
                    f"({min_samples} samples)."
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

        try:
            instant_peaks, rpeak_idx = nk.ecg_peaks(ecg, sampling_rate=int(sampling_rate_hz), method=self.method)
            rpeak_idx = pd.DataFrame(rpeak_idx["ECG_R_Peaks"], columns=["r_peak_sample"])
        except Exception as e:
            raise EcgProcessingError(f"R-peak detection with method '{self.method}' failed: {e}") from e
        rpeak_idx.index.name = "heartbeat_id"
        instant_peaks = np.squeeze(instant_peaks.to_numpy())

        if len(rpeak_idx) <= self._MAX_TOO_FEW_RPEAKS:
            return self._handle_unavailable(
                InsufficientRPeaksError(
                    f"Too few R peaks detected ({len(rpeak_idx)}; more than {self._MAX_TOO_FEW_RPEAKS} are "
                    "required). Please check your ECG signal."
                ),
                ecg,
            )

        ecg_processed = self._build_ecg_processed(ecg, instant_peaks, rpeak_idx, sampling_rate_hz)
        rpeaks = self._extract_r_peaks(ecg_processed, rpeak_idx, sampling_rate_hz=sampling_rate_hz)

        rpeaks = rpeaks.assign(heart_rate_bpm=(60 / rpeaks["rr_interval_ms"]) * 1000)
        heart_rate_interpolated = nk.signal_interpolate(
            x_values=np.squeeze(rpeaks["r_peak_sample"].values),
            y_values=np.squeeze(rpeaks["heart_rate_bpm"].values),
            x_new=np.arange(0, len(ecg_processed)),
        )
        ecg_processed = ecg_processed.assign(heart_rate_bpm=heart_rate_interpolated)

        self.ecg_processed_ = ecg_processed
        self.points_ = rpeaks

        return self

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
        # copy new dataframe consisting of R peaks indices (and their respective quality indicator)
        rpeaks = ecg_result.loc[ecg_result["r_peak_indicator"] == 1.0, ["ecg_quality"]]
        rpeaks = rpeaks.rename(columns={"ecg_quality": "r_peak_quality"})
        rpeaks = rpeaks.assign(r_peak_sample=rpeak_idx.squeeze().to_numpy())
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
