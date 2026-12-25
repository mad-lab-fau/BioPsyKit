import neurokit2 as nk
import numpy as np
import pandas as pd
from tpcp import Algorithm

from biopsykit.signals.ecg._rpeak_validation import (
    _assert_min_rpeaks,
    _call_backend,
    _validate_rpeaks_schema,
    _validate_sampling_rate_hz,
)

__all__ = ["RPeakOutlierCorrectionHrvLipponen2019"]


class RPeakOutlierCorrectionHrvLipponen2019(Algorithm):
    r"""R-peak outlier correction algorithm based on Lipponen and Tarvainen (2019) [Lip19]_.

    This algorithm identifies and corrects erroneous peak placements based on outliers in peak-to-peak differences.

    .. warning ::
        This algorithm might *add* additional R peaks or *remove* certain ones, so results of this function
        might **not** match with the previously detected R peaks anymore. Thus, R peaks resulting from this might not
        be used in combination with the raw ECG signal for further processing.


    The R-peak positions are reconstructed from the first R-peak and the cumulative ``rr_interval_ms`` and rounded to
    the nearest sample (so that regular rhythms keep their sample positions) before the correction is applied.

    The last ``rr_interval_ms`` is not used (there is no following R-peak) and may be missing. Any other missing
    ``rr_interval_ms`` marks an RR interval that spans missing ECG samples (a gap, see
    :class:`~biopsykit.signals.ecg.event_extraction.RPeakExtractionNeurokit`): the R-peaks before and after each gap
    are reconstructed and corrected as separate segments, each starting at its measured first R-peak. Missing or
    infinite values in the first ``r_peak_sample`` of a segment, infinite ``rr_interval_ms``, and reconstructed or
    corrected R-peak positions that are not strictly increasing (e.g., RR intervals that are not positive or two
    R-peaks that fall on the same sample) raise a ``ValueError``.

    Requires at least 2 R-peaks (contract minimum; RR intervals need two peaks). Fewer R-peaks
    raise :class:`~biopsykit.utils.exceptions.InsufficientRPeaksError`.

    Attributes
    ----------
    points_ : :class:`~pandas.DataFrame`
        The corrected R-peak data. The DataFrame contains the corrected R-peak locations, with the index
        representing the heartbeat IDs, the column "r_peak_sample" containing the corrected R-peak samples, and the
        column "rr_interval_ms" containing the RR interval to the next corrected R-peak in ms. It is NaN for the last
        R-peak and for RR intervals that span a gap.


    References
    ----------
    .. [Lip19] Lipponen, J. A., & Tarvainen, M. P. (2019). A robust algorithm for heart rate variability time series
        artefact correction using novel beat classification. Journal of Medical Engineering and Technology, 43(3),
        173-181. https://doi.org/10.1080/03091902.2019.1640306

    """

    _action_methods = "correct_outlier"

    _MIN_RPEAKS = 2

    points_: pd.DataFrame

    def __init__(self):
        """Initialize new ``RPeakOutlierCorrectionHrvLipponen2019`` algorithm instance."""
        super().__init__()

    def _required_rpeaks(self) -> int:
        return self._MIN_RPEAKS

    def correct_outlier(
        self,
        *,
        rpeaks: pd.DataFrame,
        sampling_rate_hz: float,
    ):
        """Correct outliers in the R-peak data.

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
            The instance with ``points_`` set.

        Raises
        ------
        EcgProcessingError
            If ``sampling_rate_hz`` is not a finite positive number.
        ValidationError
            If ``rpeaks`` is not a valid R-peak result dataframe (columns ``r_peak_sample`` and ``rr_interval_ms``).
        InsufficientRPeaksError
            If there are fewer than 2 R-peaks.
        EcgProcessingError
            If the NeuroKit correction fails on valid input.
        ValueError
            If the first ``r_peak_sample`` of a segment is missing or infinite, an ``rr_interval_ms`` is infinite, or
            the reconstructed or corrected R-peak positions are not strictly increasing.

        """
        sampling_rate_hz = _validate_sampling_rate_hz(sampling_rate_hz, "sampling_rate_hz")
        _validate_rpeaks_schema(rpeaks, require_rr_interval=True)
        _assert_min_rpeaks(rpeaks, self._required_rpeaks(), type(self).__name__)
        # The positions of all but the first R-peak are rebuilt from the cumulative RR intervals. The last
        # RR interval (to a following R-peak that does not exist) is not used, so it may be missing.
        samples = rpeaks["r_peak_sample"].to_numpy(dtype=float, na_value=np.nan)
        rr_used = rpeaks["rr_interval_ms"].iloc[:-1].to_numpy(dtype=float, na_value=np.nan)
        # A missing RR interval spans missing ECG samples (a gap): each gap-free segment is corrected on its own and
        # starts at its measured first R-peak.
        gaps = np.flatnonzero(np.isnan(rr_used))
        starts = np.concatenate([[0], gaps + 1])
        ends = np.concatenate([gaps, [len(samples) - 1]])
        if not np.isfinite(samples[starts]).all() or np.isinf(rr_used).any():
            raise ValueError(
                "RPeakOutlierCorrectionHrvLipponen2019 needs the first 'r_peak_sample' (and the first one after each "
                "missing 'rr_interval_ms') to be present and finite, and all 'rr_interval_ms' to be finite or missing. "
                "Remove or impute missing R-peaks first."
            )
        segments = [
            self._correct_segment(samples[start], rr_used[start:end], sampling_rate_hz)
            for start, end in zip(starts, ends, strict=True)
        ]
        rpeaks_corrected = np.concatenate(segments)
        self._assert_strictly_increasing(rpeaks_corrected, "corrected")
        rr_corrected = np.append(np.diff(rpeaks_corrected) / sampling_rate_hz * 1000, np.nan)
        segment_ends = np.cumsum([len(segment) for segment in segments])[:-1] - 1
        rr_corrected[segment_ends] = np.nan
        rpeaks_result = pd.DataFrame({"r_peak_sample": rpeaks_corrected, "rr_interval_ms": rr_corrected})
        rpeaks_result.index.name = "heartbeat_id"

        self.points_ = rpeaks_result
        return self

    def _correct_segment(self, first_sample: float, rr_ms: np.ndarray, sampling_rate_hz: float) -> np.ndarray:
        """Reconstruct the R-peaks of one gap-free segment from its RR intervals and apply the Kubios correction."""
        # Round to the nearest sample: truncating would move a peak by one sample whenever floating-point error leaves
        # the cumulative sum slightly below an integer.
        rpeaks_corrected = np.rint(pd.Series(rr_ms).cumsum().to_numpy() * sampling_rate_hz / 1000).astype(int)
        first = int(first_sample) if float(first_sample).is_integer() else first_sample
        rpeaks_corrected = np.append(first, rpeaks_corrected + first)
        self._assert_strictly_increasing(rpeaks_corrected, "reconstructed")
        _, rpeaks_corrected = _call_backend(
            "R-peak correction (NeuroKit signal_fixpeaks)",
            nk.signal_fixpeaks,
            rpeaks_corrected,
            int(sampling_rate_hz),
            iterative=False,
            method="Kubios",
        )
        return np.asarray(rpeaks_corrected).astype(int)

    @staticmethod
    def _assert_strictly_increasing(samples: np.ndarray, stage: str) -> None:
        if (np.diff(samples) <= 0).any():
            raise ValueError(
                f"The {stage} R-peak samples are not strictly increasing: two R-peaks fall on the same sample or "
                "RR intervals are not positive. Check 'rr_interval_ms' and 'sampling_rate_hz' (RR intervals must "
                "be resolvable at the sampling rate)."
            )
