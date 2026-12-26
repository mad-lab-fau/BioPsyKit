"""Functions to handle multicollinearity in data."""

import numpy as np
import pandas as pd


def remove_multicollinearity_correlation(data: pd.DataFrame, threshold: float | None = 0.8) -> pd.DataFrame:
    """Remove features with multicollinearity based on cross-correlation coefficient.

    Parameters
    ----------
    data : :class:`pandas.DataFrame`
        Input data with features to check for multicollinearity.
    threshold : float, optional
        Cross-correlation coefficient threshold. Features with a correlation coefficient above this value will be
        removed. Default: 0.8

    Returns
    -------
    :class:`pandas.DataFrame`
        Dataframe without features with high multicollinearity.

    """
    # k=1 excludes the diagonal, i.e. the correlation of each feature with itself
    corr_data = pd.DataFrame(np.triu(np.abs(data.corr()), k=1), columns=data.columns)

    multicoll_columns = (corr_data >= threshold).any()
    return data.loc[:, ~multicoll_columns]
