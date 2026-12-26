"""Module for detection non-wear times from raw acceleration signals."""

import datetime

import numpy as np
import pandas as pd

from biopsykit.signals.imu._input import _as_acc_dataframe
from biopsykit.utils._datatype_validation_helper import _assert_has_columns
from biopsykit.utils._types_internal import arr_t
from biopsykit.utils.array_handling import _window_start_positions, sanitize_sliding_window_input, sliding_window


class WearDetection:
    """Detect non-wear times from raw acceleration signals.

    Non-wear times are estimated over 15 minute intervals over the day.

    The non-wear detection was implemented according to [1] and modified according to [2].


    References
    ----------
    [1] Van Hees, V. T., Renström, F., Wright, A., Gradmark, A., Catt, M., Chen, K. Y., Löf, M., Bluck, L.,
    Pomeroy, J., Wareham, N. J., Ekelund, U., Brage, S., & Franks, P. W. (2011). Estimation of Daily Energy
    Expenditure in Pregnant and Non-Pregnant Women Using a Wrist-Worn Tri-Axial Accelerometer. PLoS ONE, 6(7), e22922.
    https://doi.org/10.1371/journal.pone.0022922

    [2] van Hees, V. T., Gorzelniak, L., Taherian, S., & Ekelund, U. (2013). Separating Movement and Gravity Components
    in an Acceleration Signal and Implications for the Assessment of Human Daily Physical Activity. PLOS ONE, 8(4), 10.
    https://doi.org/doi.org/10.1371/journal.pone.0061691

    """

    sampling_rate: float

    def __init__(self, sampling_rate: float):
        """Initialize a new ``WearDetection`` instance.

        Parameters
        ----------
        sampling_rate : float
            sampling rate of recorded data in Hz

        """
        self.sampling_rate = sampling_rate

    def predict(self, data: arr_t) -> pd.DataFrame:
        """Predict non-wear times from acceleration data.

        Parameters
        ----------
        data : :class:`~pandas.DataFrame` or :class:`~numpy.ndarray`
            input acceleration data with three axes. A dataframe must contain three columns with "acc" in their name.
            An array must have the shape (n_samples, 3) with the columns x, y, z in this order; it is treated like a
            dataframe with the columns ``acc_x``, ``acc_y``, ``acc_z`` and a :class:`~pandas.RangeIndex`, so the sample
            position is its time.

        Returns
        -------
        :class:`~pandas.DataFrame`
            dataframe with one row per 60 minute window that starts every 15 minutes. The column ``wear`` is wear (1)
            or non-wear (0). The columns ``start`` and ``end`` give the extent of the window in the recording; the
            last window may be incomplete and ends with the last sample:

            * datetime index (naive or timezone-aware): timestamps of the first and the last sample of the window
              (``end`` is inclusive, slice with ``data.loc[start:end]``). The timestamps have the type of the index.
            * any other index: zero-based integer sample positions as half-open interval ``[start, end)`` (``end`` is
              exclusive and may equal ``len(data)``, slice with ``data.iloc[start:end]``).

            A recording without samples has no window and gives an empty dataframe with these columns.

        """
        data = _as_acc_dataframe(data)

        window = 60  # min
        overlap = 15  # min
        overlap_percent = 1.0 - (overlap / window)

        acc_sliding = {
            col: sliding_window(
                data[col].values,
                window_sec=window * 60,
                sampling_rate=self.sampling_rate,
                overlap_percent=overlap_percent,
            )
            for col in data
        }

        index_resample = self._resample_index(data.index, window, overlap_percent)

        acc_std = pd.DataFrame({axis: np.nanstd(acc_sliding[axis], ddof=1, axis=1) for axis in acc_sliding})

        acc_std[acc_std >= 0.013] = 1
        acc_std[acc_std < 0.013] = 0
        acc_std = np.nansum(acc_std, axis=1)

        acc_range = pd.DataFrame(
            {axis: np.nanmax(acc_sliding[axis], axis=1) - np.nanmin(acc_sliding[axis], axis=1) for axis in acc_sliding}
        )

        acc_range[acc_range >= 0.15] = 1
        acc_range[acc_range < 0.15] = 0
        acc_range = np.nansum(acc_range, axis=1)

        wear = np.ones(shape=acc_std.shape)
        wear[np.logical_or(acc_std < 1.0, acc_range < 1.0)] = 0.0

        wear = pd.DataFrame(wear, columns=["wear"]).join(index_resample)

        # apply rescoring three times
        wear = self._rescore_wear_detection(wear)
        wear = self._rescore_wear_detection(wear)
        wear = self._rescore_wear_detection(wear)

        return wear

    def _resample_index(self, index: pd.Index, window: int, overlap_percent: float) -> pd.DataFrame:
        window_samples, overlap_samples = sanitize_sliding_window_input(
            window_sec=window * 60, sampling_rate=self.sampling_rate, overlap_percent=overlap_percent
        )
        start = _window_start_positions(len(index), window_samples, overlap_samples)
        # the last window is padded with NaN: it ends with the last sample
        last = np.minimum(start + window_samples, len(index)) - 1

        if isinstance(index, pd.DatetimeIndex):
            # labels are selected by position: keeps the timezone and resolution of the index
            return pd.DataFrame({"start": index[start], "end": index[last]})
        # half-open sample positions [start, end), consistent with the other interval tables
        return pd.DataFrame({"start": start, "end": last + 1})

    @staticmethod
    def _rescore_wear_detection(data: pd.DataFrame) -> pd.DataFrame:
        # group classifications into wear and non-wear blocks
        data["block"] = data["wear"].diff().ne(0).cumsum()
        blocks = list(data.groupby("block"))

        # iterate through blocks
        for (_, prev), (idx_curr, curr), (_, post) in zip(blocks[0:-2], blocks[1:-1], blocks[2:], strict=False):
            if curr["wear"].unique():
                # get hour lengths of the previous, current, and next blocks
                dur_prev, dur_curr, dur_post = (len(dur) * 0.25 for dur in [prev, curr, post])

                if (dur_curr < 3 and dur_curr / (dur_prev + dur_post) < 0.8) or (
                    dur_curr < 6 and dur_curr / (dur_prev + dur_post) < 0.3
                ):
                    # a) if the current block is less than 3 hours and the ratio to previous and post blocks is
                    # less than 80% rescore the wear period as non-wear
                    # b) if the current block is less than 6 hours and the ratio to previous and post blocks is
                    # less than 30% rescore the wear period as non-wear
                    data.loc[data["block"] == idx_curr, "wear"] = 0

        data = data.drop(columns=["block"])
        return data

    @staticmethod
    def get_major_wear_block(data: pd.DataFrame) -> tuple[datetime.datetime | int, datetime.datetime | int] | None:
        """Return major wear block.

        The major wear block is the longest continuous wear block in the data. If several wear blocks have the same
        length, the first one is returned.

        If ``data`` is empty or does not contain any wear block (e.g., because the whole recording is non-wear), no
        wear block is invented and ``None`` is returned. Callers have to check for ``None``.

        Parameters
        ----------
        data : :class:`~pandas.DataFrame`
            data with wear detection applied. The dataframe is expected to have a "wear" column.

        Returns
        -------
        tuple or ``None``
            tuple ``(start, end)`` of the major wear block as datetime or int index, or ``None`` if ``data`` does not
            contain a wear block

        See Also
        --------
        :meth:`~biopsykit.signals.imu.wear_detection.WearDetection.predict`
            apply wear detection on accelerometer data

        """
        data = data.copy()
        _assert_has_columns(data, [["wear"]])

        data["block"] = data["wear"].diff().ne(0).cumsum()
        wear_blocks = list(data.groupby("block").filter(lambda x: (x["wear"] == 1.0).all()).groupby("block"))
        if not wear_blocks:
            return None
        max_block = wear_blocks[np.argmax([len(b) for i, b in wear_blocks])][1]
        max_block = (max_block["start"].iloc[0], max_block["end"].iloc[-1])
        return max_block

    @staticmethod
    def cut_to_wear_block(
        data: pd.DataFrame, wear_block: tuple[datetime.datetime | int, datetime.datetime | int] | None
    ) -> pd.DataFrame:
        """Cut data to wear block.

        Parameters
        ----------
        data : :class:`~pandas.DataFrame`
            input data that contains wear block
        wear_block : tuple or ``None``
            tuple with start and end times of wear block. The type of ``wear_block`` depends on the index of ``data``.
            (datetime or int). ``None`` (no wear block, see :meth:`get_major_wear_block`) results in empty data.

        Returns
        -------
        :class:`~pandas.DataFrame`
            data cut to wear block

        """
        if wear_block is None:
            return data.iloc[:0]
        if isinstance(data.index, pd.DatetimeIndex):
            return data.loc[wear_block[0] : wear_block[-1]]
        return data.iloc[wear_block[0] : wear_block[-1]]
