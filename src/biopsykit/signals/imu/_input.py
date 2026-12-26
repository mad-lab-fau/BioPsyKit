"""Private helpers to bring array-like IMU input into one canonical layout."""

import numpy as np
import pandas as pd

from biopsykit.utils._datatype_validation_helper import _assert_num_columns
from biopsykit.utils._types_internal import arr_t

ACC_AXES = ("acc_x", "acc_y", "acc_z")
"""Canonical column names and order of 3-D acceleration data."""


def _as_acc_dataframe(data: arr_t) -> pd.DataFrame:
    """Return 3-D acceleration data as dataframe with the canonical columns ``acc_x``, ``acc_y``, ``acc_z``.

    A :class:`~pandas.DataFrame` keeps its index; its columns containing "acc" are selected. A 2-D
    :class:`~numpy.ndarray` with shape (n, 3) is interpreted as columns x, y, z in this order and gets the default
    :class:`~pandas.RangeIndex`, i.e., the sample position is the time identity.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame` or :class:`~numpy.ndarray`
        acceleration data

    Returns
    -------
    :class:`~pandas.DataFrame`
        acceleration data

    Raises
    ------
    ValueError
        if ``data`` is a :class:`~pandas.Series`, an array that is not 2-D with three columns, or a dataframe that does
        not have three ``acc`` columns

    """
    if isinstance(data, pd.DataFrame):
        data = data.filter(like="acc")
        _assert_num_columns(data, 3)
        return data
    if isinstance(data, pd.Series):
        raise ValueError("Acceleration data must have three axes (x, y, z), got a 1-D `pandas.Series`.")  # noqa: TRY004
    data = np.asarray(data)
    if data.ndim != 2 or data.shape[1] != 3:
        raise ValueError(
            f"Acceleration data must be an array with shape (n_samples, 3) with columns x, y, z, "
            f"got shape {data.shape}."
        )
    return pd.DataFrame(data, columns=list(ACC_AXES))
