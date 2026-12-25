import warnings
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import ClassVar

import neurokit2 as nk
import numpy as np
import pandas as pd
from tpcp import Algorithm
from typing_extensions import Self

from biopsykit.signals.ecg._rpeak_validation import (
    _assert_min_rpeaks,
    _call_backend,
    _check_rpeak_values,
    _validate_rpeaks_schema,
    _validate_sampling_rate_hz,
)

_SCHEMA_REFERENCE_RATE_HZ = 1000


class HrvExtraction(Algorithm):
    """Extract heart rate variability (HRV) features from R-peaks.

    The minimum number of R-peaks depends on the selected HRV types: at least 2 for time-domain features and at
    least 4 for frequency-domain and nonlinear features. With several types, the largest minimum applies. Fewer
    R-peaks raise :class:`~biopsykit.utils.exceptions.InsufficientRPeaksError`. NeuroKit may still fail for
    short signals even if enough R-peaks are present (e.g., frequency-domain features).

    Invalid input raises an error that is a :class:`ValueError`: an invalid ``hrv_types`` value raises
    :class:`ValueError`, an invalid ``sampling_rate_hz`` raises
    :class:`~biopsykit.utils.exceptions.EcgProcessingError`, and R-peaks that are not a valid R-peak result dataframe
    raise :class:`~biopsykit.utils.exceptions.ValidationError`. Missing values in the R-peaks (``r_peak_sample``) give
    NaN for all HRV parameters of the configured HRV types (one row), instead of dropping the missing R-peaks. Infinite
    or non-increasing R-peak samples raise :class:`ValueError`.

    If the R-peaks have an ``rr_interval_ms`` column, a missing ``rr_interval_ms`` (except for the last R-peak) marks
    an RR interval that spans missing ECG samples (a gap, see
    :class:`~biopsykit.signals.ecg.event_extraction.RPeakExtractionNeurokit`). These RR intervals are excluded, and
    NeuroKit excludes differences of successive RR intervals across a gap (e.g., for ``HRV_RMSSD``). Frequency-domain
    features interpolate the RR series across gaps. If fewer valid RR intervals remain than the HRV types need, all HRV
    parameters are NaN. Without missing ``rr_interval_ms``, the HRV is computed from ``r_peak_sample`` as before.
    """

    _action_methods = "extract"

    HRV_TYPES: ClassVar[list[str]] = ["hrv_time", "hrv_frequency", "hrv_nonlinear"]

    HRV_METHODS: ClassVar[dict[str, Callable]] = {
        "hrv_time": nk.hrv_time,
        "hrv_nonlinear": nk.hrv_nonlinear,
        "hrv_frequency": nk.hrv_frequency,
    }

    MIN_RPEAKS: ClassVar[dict[str, int]] = {"hrv_time": 2, "hrv_frequency": 4, "hrv_nonlinear": 4}

    hrv_types: str | Sequence[str]

    hrv_extracted_: pd.DataFrame

    # TODO Outlier Correction Algorithm Injection (Lipponen2019)
    def __init__(self, hrv_types: str | Sequence[str] = "default"):
        """Initialize new ``HrvExtraction`` algorithm instance.

        This algorithm extracts heart rate variability (HRV) features from the R-peak data using the NeuroKit2 library.

        Parameters
        ----------
        hrv_types : str or sequence of str, optional
            The types of HRV features to extract. Options are:
                * "default": Extracts the default HRV features (time- and frequency-domain).
                * "all": Extracts all available HRV features (time, frequency, and nonlinear).
                * "time" or "hrv_time": Extracts time-domain HRV features.
                * "frequency" or "hrv_frequency": Extracts frequency-domain HRV features.
                * "nonlinear" or "hrv_nonlinear": Extracts nonlinear HRV features.
            Default: "default"

        """
        self.hrv_types = hrv_types
        super().__init__()

    def _sanitize_hrv_types(self) -> list[str]:
        """Resolve HRV aliases locally without modifying the constructor parameter."""
        hrv_types = self.hrv_types
        if isinstance(hrv_types, str):
            if hrv_types == "default":
                hrv_types = ["hrv_time", "hrv_frequency"]
            elif hrv_types == "all":
                hrv_types = self.HRV_TYPES
            else:
                hrv_types = [hrv_types]
        elif not isinstance(hrv_types, Sequence) or not all(isinstance(hrv_type, str) for hrv_type in hrv_types):
            raise ValueError(f"Invalid hrv_types: {hrv_types!r}. Must be a string or a sequence of strings.")
        if len(hrv_types) == 0:
            raise ValueError("Invalid hrv_types: at least one HRV type is required.")

        hrv_types = [f"hrv_{hrv_type}" if not hrv_type.startswith("hrv_") else hrv_type for hrv_type in hrv_types]
        for hrv_type in hrv_types:
            if hrv_type not in self.HRV_TYPES:
                raise ValueError(f"Invalid hrv_type: {hrv_type}. Must be one of {self.HRV_TYPES}.")
        return hrv_types

    def _assert_params(self) -> None:
        """Raise ``ValueError`` if ``hrv_types`` is invalid."""
        self._sanitize_hrv_types()

    def _required_rpeaks(self) -> int:
        return max((self.MIN_RPEAKS[hrv_type] for hrv_type in self._sanitize_hrv_types()), default=0)

    def extract(self, *, rpeaks: pd.DataFrame, sampling_rate_hz: float) -> Self:
        """Extract heart rate variability (HRV) features from the R-peak data.

        Parameters
        ----------
        rpeaks : :class:`~pandas.DataFrame`
            The R-peak data. The DataFrame contains the R-peak locations, with the index
            representing the heartbeat IDs and the column "r_peak_sample" containing the R-peak samples.
        sampling_rate_hz : float
            The sampling rate of the ECG signal in Hz.

        Returns
        -------
        Self
            The instance with ``hrv_extracted_`` set (one row).

        Raises
        ------
        ValueError
            If ``hrv_types`` is invalid, or if ``r_peak_sample`` contains infinite values or is not strictly
            increasing.
        EcgProcessingError
            If ``sampling_rate_hz`` is not a finite positive number, or if NeuroKit fails on valid input. The latter
            includes recordings without any variability (all RR intervals identical), for which the nonlinear
            parameters are undefined (NeuroKit raises ``ZeroDivisionError``). This is a backend failure, not a "too few
            R-peaks" case: it does not depend on the number of R-peaks.
        ValidationError
            If ``rpeaks`` is not a valid R-peak result dataframe (dataframe with a real-valued ``r_peak_sample``
            column).
        InsufficientRPeaksError
            If there are fewer R-peaks than the selected HRV types require.

        """
        hrv_types = self._sanitize_hrv_types()
        sampling_rate_hz = _validate_sampling_rate_hz(sampling_rate_hz, "sampling_rate_hz")
        _validate_rpeaks_schema(rpeaks, require_rr_interval=False)
        _assert_min_rpeaks(rpeaks, self._required_rpeaks(), type(self).__name__)
        if _check_rpeak_values(rpeaks, require_rr_interval=False):
            # missing R-peaks must not be dropped silently: NaN for every HRV parameter
            self.hrv_extracted_ = self._nan_result()
            return self

        hrv_methods = {key: self.HRV_METHODS[key] for key in hrv_types if key in self.HRV_METHODS}

        # compute HRV parameters
        hrv_input = self._hrv_input(rpeaks, sampling_rate_hz)
        if hrv_input is None:
            # too few RR intervals remain after excluding the ones that span gaps
            self.hrv_extracted_ = self._nan_result()
            return self
        hrv_data = [
            _call_backend(f"HRV extraction ({key})", hrv_methods[key], hrv_input, sampling_rate=sampling_rate_hz)
            for key in hrv_methods
        ]
        hrv_data = pd.concat(hrv_data, axis=1)

        if "HRV_MeanNN" in hrv_data.columns:
            # compute HRV_MeanHR from HRV_MeanNN (in ms)
            hrv_data = hrv_data.assign(HRV_MeanHR=60_000 / hrv_data["HRV_MeanNN"])
            # reorder columns to have HRV_MeanHR as the first column
            cols = hrv_data.columns.tolist()
            cols.insert(0, cols.pop(cols.index("HRV_MeanHR")))
            hrv_data = hrv_data[cols]

        self.hrv_extracted_ = hrv_data
        return self

    def _hrv_input(self, rpeaks: pd.DataFrame, sampling_rate_hz: float) -> pd.Series | dict | None:
        """Return the NeuroKit HRV input: R-peak samples, or RR intervals without the ones that span gaps."""
        if "rr_interval_ms" not in rpeaks.columns:
            return rpeaks["r_peak_sample"]
        spans_gap = np.isnan(rpeaks["rr_interval_ms"].to_numpy(dtype=float, na_value=np.nan)[:-1])
        if not spans_gap.any():
            return rpeaks["r_peak_sample"]
        samples = rpeaks["r_peak_sample"].to_numpy(dtype=float)
        valid = ~spans_gap
        if valid.sum() < self._required_rpeaks() - 1 or valid.sum() < 1:
            return None
        rri_ms = np.diff(samples) / sampling_rate_hz * 1000
        rri_time_s = samples[1:] / sampling_rate_hz
        return {"RRI": rri_ms[valid], "RRI_Time": rri_time_s[valid]}

    def _nan_result(self) -> pd.DataFrame:
        """Return one row with NaN for every HRV parameter of the configured HRV types."""
        columns = _hrv_column_schema(tuple(self._sanitize_hrv_types()))
        return pd.DataFrame(np.nan, index=pd.RangeIndex(1), columns=list(columns))


@lru_cache(maxsize=32)
def _hrv_column_schema(hrv_types: tuple[str, ...]) -> tuple[str, ...]:
    """Return the output columns of ``HrvExtraction`` for the given HRV types.

    The columns are derived by running the extraction on a deterministic, regular reference series of R-peaks.
    The column set does not depend on the sampling rate, so the reference series always uses 1000 Hz (and thus also
    works for the user's very low sampling rates). Some nonlinear columns depend on the recording length, so the
    schema reflects a recording of about 8 minutes. NeuroKit offers no static list of the columns, and other phases
    of the same call may not exist (e.g., a single subject with one missing phase), hence the reference series.
    Columns that exist for other (longer or shorter) recordings are aligned by ``pandas.concat`` and are NaN where a
    recording does not provide them.
    """
    fs = _SCHEMA_REFERENCE_RATE_HZ
    rng = np.random.default_rng(0)
    rr_samples = np.round(fs * (0.8 + 0.05 * rng.standard_normal(600))).astype(int)
    reference = pd.DataFrame({"r_peak_sample": np.cumsum(rr_samples)})
    extraction = HrvExtraction(hrv_types=list(hrv_types))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        extraction.extract(rpeaks=reference, sampling_rate_hz=fs)
    return tuple(extraction.hrv_extracted_.columns)
