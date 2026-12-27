"""Module with functions to process IMU data."""

import numpy as np
import pandas as pd

from biopsykit.utils._types_internal import arr_t
from biopsykit.utils.array_handling import _window_start_positions, sanitize_sliding_window_input, sliding_window
from biopsykit.utils.dtypes import Acc3dDataFrame, Gyr3dDataFrame, ImuDataFrame


def convert_acc_data_to_g(
    data: Acc3dDataFrame | ImuDataFrame, inplace: bool | None = False
) -> Acc3dDataFrame | ImuDataFrame | None:
    """Convert acceleration data from :math:`m/s^2` to g.

    Parameters
    ----------
    data : :class:`~biopsykit.utils.dtypes.AccDataFrame` or \
            :class:`~biopsykit.utils.dtypes.ImuDataFrame`
        dataframe containing acceleration data.
    inplace : bool, optional
        whether to perform the operation inplace or not. Default: ``False``

    Returns
    -------
    :class:`~biopsykit.utils.dtypes.AccDataFrame` or :class:`~biopsykit.utils.dtypes.ImuDataFrame`
        acceleration data converted to g

    """
    if not inplace:
        data = data.copy()
    acc_cols = data.filter(like="acc").columns
    data.loc[:, acc_cols] = data.loc[:, acc_cols] / 9.81

    if inplace:
        return None
    return data


def sliding_windows_imu(
    data: arr_t,
    window_samples: int | None = None,
    window_sec: int | None = None,
    sampling_rate: float | None = 0,
    overlap_samples: int | None = None,
    overlap_percent: float | None = None,
) -> pd.DataFrame:
    """Create sliding windows from IMU data.

    The window size of sliding windows can either be specified in *samples* (``window_samples``)
    or in *seconds* (``window_sec``, together with ``sampling_rate``).

    The overlap of windows can either be specified in *samples* (``overlap_samples``)
    or in *percent* (``overlap_percent``).

    If the input data has the shape (m, n) the output data will have the following shape:
    (m * window_size, num_windows), where x depends on the number of data sources (acc, gyr, or both) and the
    axes (x, y, z). The number of windows depends on the input length of the array (n), the window size, and the
    window overlap.

    The output data will be a :class:`~pandas.DataFrame` where the windowed values of each axes are concatenated
    to one row. This means that the output data has a multi-level column index with two levels if the input data only
    has one column level (``axis``):  ``axis`` ("x", "y", "z") as the first level and ``samples`` (array index within
    the window) as second level. If the input data has two column levels (``channel`` and ``axis``) the output
    dataframe will have three levels: ``channel``, ``axis``, and ``samples``.


    Parameters
    ----------
    data : :class:`~pandas.DataFrame`, :class:`~pandas.Series` or :class:`~numpy.ndarray`
        input data with time along the first axis. An array with shape (n_samples, n_axes) is treated like a dataframe
        with the integer column labels ``0 ... n_axes - 1`` (in column order) and a :class:`~pandas.RangeIndex`; a
        1-D array or a series has a single axis.
    window_samples : int, optional
        window size in samples or ``None`` if window size is specified in seconds + sampling rate. Default: ``None``
    window_sec : int, optional
        window size in seconds or ``None`` if window size is specified in samples. Default: ``None``
    sampling_rate : float, optional
        sampling rate of data in Hz. Only needed if window size is specified in seconds (``window_sec`` parameter).
        Default: ``None``
    overlap_samples : int, optional
        overlap of windows in samples or ``None`` if window overlap is specified in percent. Default: ``None``
    overlap_percent : float, optional
        overlap of windows in percent or ``None`` if window overlap is specified in samples. Default: ``None``


    Returns
    -------
    :class:`~pandas.DataFrame`
        sliding windows from input data with one row per window and the multi-level columns described above.
        The index entry of a window is the index entry of its first sample (type, name, and time zone are preserved;
        for an array it is the integer sample position). The last window is padded with NaN if the data does not fill
        it. Data with one window gives a dataframe with one row, and data without samples a dataframe with zero rows
        and the same columns.


    See Also
    --------
    :func:`~biopsykit.utils.array_handling.sliding_window_view`
        create sliding window of input array. low-level function with less input parameter configuration possibilities

    """
    if isinstance(data, pd.Series):
        data = data.to_frame()
    elif not isinstance(data, pd.DataFrame):
        data = np.asarray(data)
        if data.ndim not in (1, 2):
            raise ValueError(f"`data` must be a 1-D or 2-D array, got {data.ndim} dimensions.")
        data = pd.DataFrame(data[:, None] if data.ndim == 1 else data)

    window, overlap = sanitize_sliding_window_input(
        window_samples=window_samples,
        window_sec=window_sec,
        sampling_rate=sampling_rate,
        overlap_samples=overlap_samples,
        overlap_percent=overlap_percent,
    )
    # array with shape (n_windows, window, n_axes); never squeezed, so zero or one window keep their dimensions
    data_window = sliding_window(data, window_samples=window, overlap_samples=overlap)
    # each window is labelled by the index entry of its first sample, selected by position (keeps type and timezone)
    index_resample = data.index[_window_start_positions(len(data), window, overlap)]
    index_resample = index_resample.set_names(data.index.names)

    data_window = {
        axis: pd.DataFrame(data_window[:, :, i], index=index_resample) for i, axis in enumerate(data.columns)
    }
    data_window = pd.concat(data_window, axis=1)
    if data_window.columns.nlevels == 2:
        data_window.columns.names = ["axis", "samples"]
    elif data_window.columns.nlevels == 3:
        data_window.columns.names = ["channel", "axis", "samples"]
    return data_window


def var_norm_windows(data: Acc3dDataFrame | Gyr3dDataFrame) -> pd.DataFrame:
    r"""Compute the norm of the variance of each axis for a windowed signal.

    This function computes the norm of variance according to:

    .. math::
        var_{norm} = \sqrt{var_x^2 + var_y^2 + var_z^2}

    where :math:`var_i` is the variance of axis :math:`i` in the window

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        input data, split into windows using :func:`~biopsykit.signals.imu.sliding_windows_imu`

    Returns
    -------
    :class:`~pandas.DataFrame`
        norm of variance for windowed signal

    """
    var = data.groupby(level="axis", axis=1).apply(lambda x: np.var(x, axis=1))
    norm = pd.DataFrame(np.linalg.norm(var, axis=1), index=var.index, columns=["var_norm"])
    return norm
