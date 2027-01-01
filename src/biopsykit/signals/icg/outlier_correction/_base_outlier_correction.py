import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import median_abs_deviation
from tpcp import Algorithm

__all__ = ["BaseBPointOutlierCorrection"]

from biopsykit.signals._heartbeat_alignment import _align_to_heartbeat_ids, _format_heartbeat_ids
from biopsykit.utils.dtypes import BPointDataFrame, CPointDataFrame


class BaseBPointOutlierCorrection(Algorithm):
    """Base class for outlier correction algorithms for B-Point data.

    This class provides a template for outlier correction algorithms for B-Point data. It includes methods for
    detecting outliers and stationarizing B-Point data. The actual outlier correction algorithm must be implemented in
    a subclass.

    Attributes
    ----------
    points_ : :class:`~pandas.DataFrame`
        DataFrame containing the B-Point data with the outliers corrected. Each row contains the B-point location (in
        samples from beginning of signal) for each heartbeat, index functions as id of heartbeat. B-point locations can
        be NaN if no B-points were detected for certain heartbeats.

    """

    _action_methods = "correct_outlier"

    points_: BPointDataFrame

    def __init__(self) -> None:
        """Initialize new Outlier Correction Algorithm."""
        super().__init__()

    def correct_outlier(
        self,
        *,
        b_points: BPointDataFrame,
        c_points: CPointDataFrame | None,
        sampling_rate_hz: float,
        **kwargs,
    ):
        raise NotImplementedError("Method 'correct_outlier' must be implemented in a subclass!")

    @staticmethod
    def detect_b_point_outlier(stationary_data: pd.DataFrame) -> pd.DataFrame:
        """Detect outliers in stationary B-Point data.

        Outliers are detected based on the scaled median absolute deviation (MAD) of the stationary data, following
        Forouzanfar et al. (2018): "The outliers were detected as those points that were three times of the scaled
        median absolute deviation (MAD) away from the median", i.e., B-points that "occur too early or too late compared
        to the rest of the data points". A B-point is an outlier if its absolute deviation from the median is greater
        than ``3 * 1.4826 * MAD``. The scaled MAD (MAD multiplied by ``1 / Phi^-1(3/4) ~ 1.4826``, computed with
        :func:`scipy.stats.median_abs_deviation` and ``scale="normal"``) is a consistent estimator of the standard
        deviation for normally distributed data and corresponds to the default of MATLAB's ``isoutlier``.

        Missing values are handled as follows:

        * Median and MAD are computed from the finite values only, so missing values do not prevent the detection of
          outliers among the remaining values.
        * Missing values (NaN, e.g., heartbeats without a detected B-point) are always returned as outliers, so that
          the outlier correction algorithms estimate (impute) them together with the detected outliers.
        * If all values are missing, all of them are returned.
        * If the MAD is zero (i.e., at least half of the values are equal to the median), every finite value that
          differs from the median is an outlier, and no value is an outlier if all finite values are equal.

        Parameters
        ----------
        stationary_data : :class:`~pandas.DataFrame`
            DataFrame whose ``statio_data`` column contains the B-to-C interval residuals in seconds

        Returns
        -------
        :class:`~pandas.DataFrame`
            DataFrame containing the detected outliers (including missing values), index functions as id of heartbeat

        Raises
        ------
        ValueError
            If the stationary data contain infinite values

        Notes
        -----
        As in the published method, the baseline that is subtracted to stationarize the B-point data is computed from
        all B-points, including the outliers. A large outlier therefore also shifts the baseline (and thus the
        stationarized values) of its neighboring heartbeats, so that neighbors of a large outlier can be flagged and
        over-corrected as well.

        References
        ----------
        Forouzanfar, M., Baker, F. C., De Zambotti, M., McCall, C., Giovangrandi, L., & Kovacs, G. T. A. (2018).
        Toward a better noninvasive assessment of preejection period: A novel automatic algorithm for B-point detection
        and correction on thoracic impedance cardiogram. Psychophysiology, 55(8), e13072.
        https://doi.org/10.1111/psyp.13072

        """
        values = stationary_data["statio_data"].to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(values).any():
            inf_ids = stationary_data.index[np.isinf(values)].tolist()
            raise ValueError(
                f"Stationary B-point data must not contain infinite values, but found infinite values for heartbeat(s) "
                f"{inf_ids}."
            )

        is_missing = np.isnan(values)
        is_outlier = is_missing.copy()
        finite_values = values[~is_missing]
        if finite_values.size > 0:
            median = np.median(finite_values)
            median_abs_dev = median_abs_deviation(finite_values, scale="normal")
            is_outlier[~is_missing] = np.abs(finite_values - median) > (3 * median_abs_dev)

        outliers = pd.DataFrame({"outliers": is_outlier}, index=stationary_data.index)
        return outliers[outliers["outliers"]]

    @staticmethod
    def _cast_b_point_dtypes(b_points: pd.DataFrame) -> pd.DataFrame:
        """Cast the B-point columns to their nullable dtypes. The diagnostic column ``nan_reason`` is optional."""
        dtypes = {"b_point_sample": "Int64"}
        if "nan_reason" in b_points.columns:
            dtypes["nan_reason"] = "object"
        return b_points.astype(dtypes)

    @staticmethod
    def _align_c_points(b_points: BPointDataFrame, c_points: CPointDataFrame) -> CPointDataFrame:
        """Validate heartbeat identity of both tables and return the C-points in the row order of the B-points."""
        return _align_to_heartbeat_ids(b_points, c_points, reference_name="b_points", other_name="c_points")

    _format_heartbeat_ids = staticmethod(_format_heartbeat_ids)

    @staticmethod
    def stationarize_b_points(b_points: pd.DataFrame, c_points: pd.DataFrame, sampling_rate_hz: float) -> pd.DataFrame:
        """Subtract the baseline from the interval between each B-point and its C-point.

        Supply both tables with the same heartbeat IDs in chronological order. The method estimates the baseline
        from one interval per heartbeat in row order. It applies a fourth-order
        Butterworth low-pass filter forward and backward. Each pass has a cutoff of 0.1 cycles per beat.

        Parameters
        ----------
        b_points : :class:`~pandas.DataFrame`
            Dataframe containing the extracted B-Points per heartbeat, index functions as id of heartbeat
        c_points : :class:`~pandas.DataFrame`
            Dataframe containing the extracted C-Points per heartbeat, index functions as id of heartbeat
        sampling_rate_hz : float
            Sampling rate of the ICG signal in Hz. This converts sample differences to seconds.

        Returns
        -------
        :class:`~pandas.DataFrame`
            One row per heartbeat. Both the baseline (``baseline``) and the residual (``statio_data``) are in seconds.
            Their sum equals the B-to-C interval after interpolation. ``b_point_sample`` gives the B-point location
            in ICG samples and ``padlen`` gives the filter padding in beats.

        Notes
        -----
        `Forouzanfar et al. (2018, Section 2.2) <https://pmc.ncbi.nlm.nih.gov/articles/PMC6105363/#P17>`_ specify
        a cutoff of 0.1 Hz and leave the sampling grid for irregular heartbeats unspecified.
        `Stühler (2023, p. 23) <https://www.mad.tf.fau.de/files/2023/03/BA_MA_Thesis_master_final.pdf#page=31>`_
        assumes one beat per second. BioPsyKit uses this assumption. At a constant heart rate of 60 bpm,
        the cutoff corresponds to 0.1 Hz. At 120 bpm, it corresponds to 0.2 Hz. With irregular beats, the
        filter has no single cutoff in Hz.

        """
        b_point_sample = b_points["b_point_sample"].astype(float)
        c_point_sample = c_points["c_point_sample"].astype(float)
        dist_to_c_point = ((c_point_sample - b_point_sample) / sampling_rate_hz).to_frame()
        dist_to_c_point.columns = ["dist_to_c_point_s"]
        dist_to_c_point["b_point_sample"] = b_point_sample
        dist_to_c_point = dist_to_c_point.interpolate().ffill().bfill()

        sos = butter(4, Wn=0.1, btype="lowpass", output="sos", fs=1)

        # padlen for sosfiltfilt according to scipy documentation
        padlen = 3 * (2 * len(sos) + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum()))
        if len(dist_to_c_point) <= padlen:
            # signal needs to be at least as long as padlen => reduce padlen for shorter signals
            padlen = len(dist_to_c_point) - 1
        baseline = sosfiltfilt(sos, dist_to_c_point["dist_to_c_point_s"].values, padlen=padlen)

        # TODO Check if necessary after changing to sos? If yes, find out how it needs to be changed
        #  => changed by changing padlen

        statio_data = (dist_to_c_point["dist_to_c_point_s"] - baseline).to_frame()
        statio_data.columns = ["statio_data"]
        statio_data["b_point_sample"] = dist_to_c_point["b_point_sample"]
        statio_data["baseline"] = baseline
        statio_data = statio_data.assign(padlen=padlen)

        return statio_data
