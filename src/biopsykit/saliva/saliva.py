"""Functions for processing saliva data and computing established features (AUC, slope, maximum increase, ...)."""

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
import scipy.stats as ss

from biopsykit.saliva.utils import (
    _check_sample_times,
    _drop_samples,
    _get_group_cols,
    _get_saliva_idx_labels,
    _get_sample_times,
    _prepare_sample_order,
    _samples_to_remove,
    _sort_by_sample_order,
    _sort_samples_within_participants,
    _unstack_samples,
)
from biopsykit.utils._participant_level import _get_participant_level
from biopsykit.utils.dtypes import (
    SalivaFeatureDataFrame,
    SalivaMeanSeDataFrame,
    SalivaRawDataFrame,
    _SalivaFeatureDataFrame,
    _SalivaMeanSeDataFrame,
    is_saliva_feature_dataframe,
    is_saliva_mean_se_dataframe,
    is_saliva_raw_dataframe,
)
from biopsykit.utils.exceptions import DataFrameTransformationError
from biopsykit.utils.functions import se

# ``np.trapezoid`` was introduced in NumPy 2.0 as the replacement for ``np.trapz``. biopsykit still supports NumPy 1.x
# (see the numpy constraint in pyproject.toml), so fall back to ``np.trapz`` there.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def max_value(
    data: SalivaRawDataFrame,
    saliva_type: str | Sequence[str] | None = "cortisol",
    remove_s0: bool | None = None,
    *,
    order: str | Sequence | None = None,
    remove_first: bool = False,
    participant_level: str | None = None,
) -> SalivaFeatureDataFrame | dict[str, SalivaFeatureDataFrame]:
    """Compute maximum value.

    The output feature name will be ``max_val``, preceded by the name of the saliva type to allow better
    conversion into long-format later on (if desired). So e.g., for cortisol, it will be: ``cortisol_max_val``.

    Parameters
    ----------
    data : :obj:`~biopsykit.utils.dtypes.SalivaRawDataFrame`
        saliva data in `SalivaRawDataFrame` format
    saliva_type : str or sequence of str
        saliva type or sequence of saliva types to compute features on
    remove_s0 : bool, optional
        Deprecated. Remove samples labeled 0, "0", or "S0".
    remove_first : bool, optional
        Remove the first sample in sample order. Default: False.

    order : str or list-like, optional
        Sample order as in :func:`auc`.
    participant_level : str, optional
        name of the index level containing participant IDs or ``None`` to use the default name ``participant`` (the
        former default name ``subject`` is still recognized, but deprecated). Default: ``None``

    Returns
    -------
    :obj:`~biopsykit.utils.dtypes.SalivaFeatureDataFrame` or dict of such
        dataframe containing the computed features, or a dict of such if ``saliva_type`` is a sequence

    Raises
    ------
    :exc:`~biopsykit.utils.exceptions.ValidationError`
        if ``data`` is not a :obj:`~biopsykit.utils.dtypes.SalivaRawDataFrame`

    """
    # check input
    participant_level = _get_participant_level(data, participant_level)
    is_saliva_raw_dataframe(data, saliva_type, participant_level=participant_level)
    data, order = _prepare_sample_order(data, order)

    if isinstance(saliva_type, Sequence) and not isinstance(saliva_type, str):
        dict_result = {}
        for saliva in saliva_type:
            saliva_col = [saliva]
            if "time" in data:
                saliva_col = [*saliva_col, "time"]
            dict_result[saliva] = max_value(
                data[saliva_col],
                order=order,
                saliva_type=saliva,
                remove_s0=remove_s0,
                remove_first=remove_first,
                participant_level=participant_level,
            )
        return dict_result

    remove = _samples_to_remove(order, remove_first, remove_s0)
    data = _unstack_samples(data[saliva_type], order).drop(columns=remove)

    max_val = data.max(axis=1)

    out = pd.DataFrame(
        max_val,
        columns=[f"{saliva_type}_max_val"],
        index=max_val.index,
    )
    out.columns.name = "saliva_feature"

    # check output
    is_saliva_feature_dataframe(out, saliva_type, participant_level=participant_level)
    return out


def initial_value(
    data: SalivaRawDataFrame,
    saliva_type: str | Sequence[str] | None = "cortisol",
    remove_s0: bool | None = None,
    *,
    order: str | Sequence | None = None,
    remove_first: bool = False,
    participant_level: str | None = None,
) -> SalivaFeatureDataFrame | dict[str, SalivaFeatureDataFrame]:
    """Compute initial saliva sample.

    The output feature name will be ``ini_val``, preceded by the name of the saliva type to allow better
    conversion into long-format later on (if desired). So e.g., for cortisol, it will be: ``cortisol_ini_val``.

    Parameters
    ----------
    data : :obj:`~biopsykit.utils.dtypes.SalivaRawDataFrame`
        saliva data in `SalivaRawDataFrame` format
    saliva_type : str or sequence of str
        saliva type or sequence of saliva types to compute features on
    remove_s0 : bool, optional
        Deprecated. Remove samples labeled 0, "0", or "S0".
    remove_first : bool, optional
        Remove the first sample in sample order. Default: False.

    order : str or list-like, optional
        Sample order as in :func:`auc`.
    participant_level : str, optional
        name of the index level containing participant IDs or ``None`` to use the default name ``participant`` (the
        former default name ``subject`` is still recognized, but deprecated). Default: ``None``

    Returns
    -------
    :obj:`~biopsykit.utils.dtypes.SalivaFeatureDataFrame` or dict of such
        dataframe containing the computed features, or a dict of such if ``saliva_type`` is a sequence

    Raises
    ------
    :exc:`~biopsykit.utils.exceptions.ValidationError`
        if ``data`` is not a :obj:`~biopsykit.utils.dtypes.SalivaRawDataFrame`

    """
    # check input
    participant_level = _get_participant_level(data, participant_level)
    is_saliva_raw_dataframe(data, saliva_type, participant_level=participant_level)
    data, order = _prepare_sample_order(data, order)

    if isinstance(saliva_type, Sequence) and not isinstance(saliva_type, str):
        dict_result = {}
        for saliva in saliva_type:
            saliva_col = [saliva]
            if "time" in data:
                saliva_col = [*saliva_col, "time"]
            dict_result[saliva] = initial_value(
                data[saliva_col],
                order=order,
                saliva_type=saliva,
                remove_s0=remove_s0,
                remove_first=remove_first,
                participant_level=participant_level,
            )
        return dict_result

    remove = _samples_to_remove(order, remove_first, remove_s0)
    data = _unstack_samples(data[saliva_type], order).drop(columns=remove)

    ini_val = data.iloc[:, 0] if data.shape[1] else pd.Series(np.nan, index=data.index)

    out = pd.DataFrame(
        ini_val.values,
        columns=[f"{saliva_type}_ini_val"],
        index=ini_val.index,
    )
    out.columns.name = "saliva_feature"

    # check output
    is_saliva_feature_dataframe(out, saliva_type, participant_level=participant_level)
    return out


def max_increase(
    data: SalivaRawDataFrame,
    saliva_type: str | Sequence[str] | None = "cortisol",
    remove_s0: bool | None = None,
    percent: bool | None = False,
    *,
    order: str | Sequence | None = None,
    remove_first: bool = False,
    participant_level: str | None = None,
) -> SalivaFeatureDataFrame | dict[str, SalivaFeatureDataFrame]:
    """Compute maximum increase between first saliva sample and all others.

    The maximum increase (`max_inc`) is defined as the difference between the `first` sample and the maximum of
    all `subsequent` samples.

    If the first sample should be excluded from computation, e.g., because the first sample was just collected for
    controlling against high initial saliva levels, set ``remove_first=True``.

    The output is either the absolute increase or the relative increase to the first sample in percent
    (if ``percent`` is ``True``).

    The output feature name will be ``max_inc``, preceded by the name of the saliva type to allow better
    conversion into long-format later on (if desired). So e.g., for cortisol, it will be: ``cortisol_max_inc``.

    Parameters
    ----------
    data : :obj:`~biopsykit.utils.dtypes.SalivaRawDataFrame`
        saliva data in `SalivaRawDataFrame` format
    saliva_type : str or sequence of str
        saliva type or sequence of saliva types to compute features on
    remove_s0 : bool, optional
        Deprecated. Remove samples labeled 0, "0", or "S0".
    remove_first : bool, optional
        Remove the first sample in sample order. Default: False.
    percent : bool, optional
        whether to compute ``max_inc`` in percent (i.e., relative increase) or not. Default: ``False``

    order : str or list-like, optional
        Sample order as in :func:`auc`.
    participant_level : str, optional
        name of the index level containing participant IDs or ``None`` to use the default name ``participant`` (the
        former default name ``subject`` is still recognized, but deprecated). Default: ``None``

    Returns
    -------
    :obj:`~biopsykit.utils.dtypes.SalivaFeatureDataFrame` or dict of such
        dataframe containing the computed features, or a dict of such if ``saliva_type`` is a sequence

    Raises
    ------
    :exc:`~biopsykit.utils.exceptions.ValidationError`
        if ``data`` is not a :obj:`~biopsykit.utils.dtypes.SalivaRawDataFrame`

    """
    # check input
    participant_level = _get_participant_level(data, participant_level)
    is_saliva_raw_dataframe(data, saliva_type, participant_level=participant_level)
    data, order = _prepare_sample_order(data, order)

    if isinstance(saliva_type, Sequence) and not isinstance(saliva_type, str):
        dict_result = {}
        for saliva in saliva_type:
            saliva_col = [saliva]
            if "time" in data:
                saliva_col = [*saliva_col, "time"]
            dict_result[saliva] = max_increase(
                data[saliva_col],
                order=order,
                saliva_type=saliva,
                remove_s0=remove_s0,
                remove_first=remove_first,
                percent=percent,
                participant_level=participant_level,
            )
        return dict_result

    remove = _samples_to_remove(order, remove_first, remove_s0)
    data = _unstack_samples(data[saliva_type], order).drop(columns=remove)

    ini_val = data.iloc[:, 0] if data.shape[1] else pd.Series(np.nan, index=data.index)
    max_inc = data.iloc[:, 1:].max(axis=1) - ini_val
    if percent:
        max_inc = 100.0 * max_inc / np.abs(ini_val)

    out = pd.DataFrame(
        max_inc,
        columns=[f"{saliva_type}_max_inc_percent" if percent else f"{saliva_type}_max_inc"],
        index=max_inc.index,
    )
    out.columns.name = "saliva_feature"

    # check output
    is_saliva_feature_dataframe(out, saliva_type, participant_level=participant_level)
    return out


def auc(
    data: SalivaRawDataFrame,
    saliva_type: str | Sequence[str] | None = "cortisol",
    remove_s0: bool | None = None,
    compute_auc_post: bool | None = False,
    sample_times: np.ndarray | Sequence[int] | pd.Series | pd.DataFrame | None = None,
    *,
    order: str | Sequence | None = None,
    remove_first: bool = False,
    participant_level: str | None = None,
) -> SalivaFeatureDataFrame | dict[str, SalivaFeatureDataFrame]:
    r"""Compute area-under-the-curve (AUC) for saliva samples.

    The area-under-the-curve is computed according to Pruessner et al. (2003) using the trapezoidal rule
    (:func:`numpy.trapezoid`, or :func:`numpy.trapz` for NumPy < 2). To compute an AUC the saliva time points are
    required in minutes. They can either be part of the :obj:`~biopsykit.utils.dtypes.SalivaRawDataFrame`
    (`time` column) or can be supplied as extra parameter (``sample_times``).

    Pruessner defined two types of AUC, which are computed by default:

    * AUC with respect to `ground` (:math:`AUC_{G}`), and
    * AUC with respect to the first sample, i.e., AUC with respect to `increase` (:math:`AUC_{I}`)

    If the first sample should be excluded from computation, e.g., because the first sample was just collected for
    controlling against high initial saliva levels, set ``remove_first=True``.

    If saliva samples were collected during an acute stress task :math:`AUC_{I}` can additionally be computed
    only for the saliva values *after* the stressor by setting ``compute_auc_post`` to ``True``.

    .. note::
        For a *pre/post* stress scenario *post*-stress saliva samples are indicated by time points :math:`t \geq 0`,
        saliva sampled collected *before* start of the stressor are indicated by time points :math:`t < 0`.
        This means that a saliva sample collected at time :math:`t = 0` is defined as *right after stressor*.

    The feature names will be ``auc_g``, ``auc_i`` (and ``auc_i_post`` if ``compute_auc_post`` is ``True``),
    preceded by the name of the saliva type to allow better conversion into long-format later on (if desired).
    So e.g., for cortisol, it will be: ``cortisol_auc_g``.

    .. note::
        Missing saliva values or missing sample times (NaN) result in NaN for the affected features. If shared (1D)
        sample times contain a missing time, ``auc_i_post`` is NaN for all subjects, even if no time is ``>= 0``
        (e.g., ``[-30, nan, -10]``). For per-subject (2D) sample times, ``auc_i_post`` is not computed (a warning
        is issued).

    .. note::
        Saliva samples are matched to their sample times by label (`time` column, or pandas ``sample_times``) or by
        sample order (list or array ``sample_times``), see ``sample_times``. The AUC is computed over the samples in
        sample order (see ``order``). By default, samples are sorted by label, with numbers in string labels compared
        by value (``"S2"`` before ``"S10"``). For other labels (e.g., ``"pre"``, ``"post"``, ``"followup"``, or
        pseudonyms), pass ``order``.

    Parameters
    ----------
    data : :obj:`~biopsykit.utils.dtypes.SalivaRawDataFrame`
        saliva data in `SalivaRawDataFrame` format
    saliva_type : str or sequence of str
        saliva type or sequence of saliva types to compute features on
    remove_s0 : bool, optional
        Deprecated. Remove samples labeled 0, "0", or "S0".
    remove_first : bool, optional
        Remove the first sample in sample order. Default: False.
    compute_auc_post : bool, optional
        whether to additionally compute :math:`AUC_I` only for saliva samples *post* stressor.
        Saliva samples *post* stressor are defined as all samples with non-negative ``sample_times``.
        Default: ``False``
    sample_times: :any:`numpy.ndarray`, list, :class:`~pandas.Series`, or :class:`~pandas.DataFrame`, optional
        Saliva sampling times (corresponding to x-axis values for computing AUC). By default (``None``),
        sample times are taken from the `time` column of ``data`` (matched by participant and sample).
        Alternatively, sample times can be passed to this argument:

        * list or :any:`numpy.ndarray` (matched by **position**): shape (n_samples,) if saliva times are the same
          for all participants, or (n_participants, n_samples) if saliva times are individual for all participants.
          Samples (columns) are in sample order (see ``order``). Participants (rows) are in the sorted order of the
          other index levels of ``data`` (as returned by ``data.unstack("sample")``).
        * :class:`~pandas.Series` or :class:`~pandas.DataFrame` (matched by **label**): a Series indexed by sample
          labels (same times for all participants), a Series with participant and `sample` index levels (long format,
          e.g., the output of :func:`~biopsykit.saliva.utils.sample_times_datetime_to_minute`), or a DataFrame with
          one row per participant and one column per sample label (wide format). The participant index levels must be
          index levels of ``data``. Every sample and participant of ``data`` needs an entry, additional entries are
          ignored.

        List or array sample times always include the first sample, also if ``remove_first`` or ``remove_s0`` is
        ``True`` (pandas sample times need no entry for the removed sample). Missing sample times (NaN) give NaN
        for the affected features.
        Per-participant sample times of a single participant are treated as shared sample times.
    order : str or list-like, optional
        Order of the saliva samples, similar to the ``order`` parameter of seaborn functions. The order defines which
        sample a list or array ``sample_times`` entry (and a ``sample_idx``) refers to, and sample times must
        increase in this order.

        * ``None`` (default): sample labels sorted by value, where numbers in string labels are compared by value
          (``"S2"`` before ``"S10"``); categorical labels keep their category order. This only gives the order of
          collection for labels such as ``"S1"``, ..., ``"S10"`` or ``0``, ..., ``6``, not for labels such as
          ``"pre"``/``"post"`` or pseudonyms.
        * list-like of sample labels: explicit order, e.g., ``order=["pre", "post", "followup"]``. Every sample
          label of ``data`` must be included (otherwise a ``ValueError`` is raised); additional labels are ignored.
        * str: name of an index level or a column of ``data`` whose values define the order, e.g., ``order="time"``
          (order by the `time` column) or ``order="sample_no"`` (order by an index level ``sample_no``). The values
          must give the same order of the samples for every participant.
    participant_level : str, optional
        name of the index level containing participant IDs or ``None`` to use the default name ``participant`` (the
        former default name ``subject`` is still recognized, but deprecated). Default: ``None``

    Returns
    -------
    :obj:`~biopsykit.utils.dtypes.SalivaFeatureDataFrame` or dict of such
        dataframe containing the computed features, or a dict of such if ``saliva_type`` is a sequence

    Raises
    ------
    :exc:`~biopsykit.utils.exceptions.ValidationError`
        if ``data`` is not a :obj:`~biopsykit.utils.dtypes.SalivaRawDataFrame`
    ValueError
        if ``sample_times`` contain infinite values, if ``compute_auc_post`` is ``True`` and no sample time is
        ``>= 0``, if ``sample_times`` do not match the samples of ``data`` (shape, or missing or duplicate labels),
        if ``data`` contains duplicate samples, or if ``order`` does not define the order of all samples (missing or
        duplicate labels, unknown name, or an order that differs between participants)

    References
    ----------
    Pruessner, J. C., Kirschbaum, C., Meinlschmid, G., & Hellhammer, D. H. (2003).
    Two formulas for computation of the area under the curve represent measures of total hormone concentration
    versus time-dependent change. Psychoneuroendocrinology, 28(7), 916-931.
    https://doi.org/10.1016/S0306-4530(02)00108-7

    """
    # check input
    participant_level = _get_participant_level(data, participant_level)
    is_saliva_raw_dataframe(data, saliva_type, participant_level=participant_level)
    # sample labels in sample order (resolved on the full data, since 'order' may name a column)
    data, order = _prepare_sample_order(data, order)

    if isinstance(saliva_type, Sequence) and not isinstance(saliva_type, str):
        dict_result = {}
        for saliva in saliva_type:
            saliva_col = [saliva]
            if "time" in data:
                saliva_col = [*saliva_col, "time"]
            dict_result[saliva] = auc(
                data[saliva_col],
                saliva_type=saliva,
                remove_s0=remove_s0,
                remove_first=remove_first,
                compute_auc_post=compute_auc_post,
                sample_times=sample_times,
                order=order,
                participant_level=participant_level,
            )
        return dict_result

    remove = _samples_to_remove(order, remove_first, remove_s0)
    sample_times = _get_sample_times(data, saliva_type, sample_times, remove, order=order)
    _check_sample_times(sample_times)

    # one row per participant, one column per sample (in sample order, matching ``sample_times``)
    data = _unstack_samples(data[saliva_type], order).drop(columns=remove)

    if data.shape[1] == 0:
        auc_data = {"auc_g": np.full(len(data), np.nan), "auc_i": np.full(len(data), np.nan)}
        if compute_auc_post:
            auc_data["auc_i_post"] = np.full(len(data), np.nan)
    else:
        invalid = data.isna().any(axis=1) | np.isnan(np.broadcast_to(sample_times, data.shape)).any(axis=1)
        auc_data = {
            "auc_g": _trapezoid(data, sample_times),
            "auc_i": _trapezoid(data.sub(data.iloc[:, 0], axis=0), sample_times),
        }
        if compute_auc_post:
            auc_data = _auc_compute_auc_post(data, auc_data, sample_times)
        for key in ("auc_g", "auc_i"):
            auc_data[key][invalid] = np.nan

    out = pd.DataFrame(auc_data, index=data.index).add_prefix(f"{saliva_type}_")
    out.columns.name = "saliva_feature"

    # check output
    is_saliva_feature_dataframe(out, saliva_type, participant_level=participant_level)

    return _SalivaFeatureDataFrame(out)


def _auc_compute_auc_post(
    data: SalivaRawDataFrame, auc_data: dict[str, np.ndarray], sample_times: np.ndarray
) -> dict[str, np.ndarray]:
    idxs_post = None
    if sample_times.ndim == 1:
        if np.isnan(sample_times).any():
            # a missing sample time makes the post-stressor window undefined
            auc_data["auc_i_post"] = np.full(len(data), np.nan)
            return auc_data
        idxs_post = np.where(sample_times >= 0)[0]
    elif sample_times.ndim == 2:
        warnings.warn(
            "Not computing `auc_i_post` values because this is only implemented if `saliva_times` "
            "are the same for all subjects."
        )
    if idxs_post is not None:
        if len(idxs_post) == 0:
            raise ValueError("Cannot compute post-stressor AUC without nonnegative sample times.")
        data_post = data.iloc[:, idxs_post]
        auc_data["auc_i_post"] = _trapezoid(data_post.sub(data_post.iloc[:, 0], axis=0), sample_times[idxs_post])
    return auc_data


def slope(
    data: SalivaRawDataFrame,
    sample_labels: tuple | Sequence | None = None,
    sample_idx: tuple[int, int] | Sequence[int] | None = None,
    saliva_type: str | Sequence[str] | None = "cortisol",
    sample_times: np.ndarray | Sequence[int] | pd.Series | pd.DataFrame | None = None,
    *,
    order: str | Sequence | None = None,
    participant_level: str | None = None,
) -> SalivaFeatureDataFrame | dict[str, SalivaFeatureDataFrame]:
    """Compute the slope between two saliva samples.

    The samples to compute the slope can either be specified by `index` (parameter `sample_idx`) [0, num_of_samples-1]
    or by `label` (parameter `sample_idx`).

    The output feature name for the slope between saliva samples with labels `label1` and `label2` will be
    ``slope<label1><label2>``, preceded by the name of the saliva type to allow better conversion into
    long-format later on (if desired). So e.g., for cortisol, it will be: ``cortisol_slopeS1S2``.

    Parameters
    ----------
    data : :obj:`~biopsykit.utils.dtypes.SalivaRawDataFrame`
        saliva data in `SalivaRawDataFrame` format
    saliva_type : str or sequence of str
        saliva type or sequence of saliva types to compute features on
    sample_labels : list or tuple
        pair of saliva sample labels to compute slope between.
        Labels correspond to the names in the `sample` column of the dataframe.
        An error will the raised if not exactly 2 samples are specified.
    sample_idx : list or tuple
        pair of saliva sample indices to compute slope between. Indices refer to the sample order (see
        ``order``). An error will the raised if not exactly 2 sample are specified
    sample_times: :any:`numpy.ndarray`, list, :class:`~pandas.Series`, or :class:`~pandas.DataFrame`, optional
        Saliva sampling times (corresponding to x-axis values for computing slope). By default (``None``),
        sample times are taken from the `time` column of ``data`` (matched by participant and sample).
        Alternatively, sample times can be passed to this argument:

        * list or :any:`numpy.ndarray` (matched by **position**): shape (n_samples,) if saliva times are the same
          for all participants, or (n_participants, n_samples) if saliva times are individual for all participants.
          Samples (columns) are in sample order (see ``order``). Participants (rows) are in the sorted order of the
          other index levels of ``data`` (as returned by ``data.unstack("sample")``).
        * :class:`~pandas.Series` or :class:`~pandas.DataFrame` (matched by **label**): a Series indexed by sample
          labels (same times for all participants), a Series with participant and `sample` index levels (long format,
          e.g., the output of :func:`~biopsykit.saliva.utils.sample_times_datetime_to_minute`), or a DataFrame with
          one row per participant and one column per sample label (wide format). The participant index levels must be
          index levels of ``data``. Every sample and participant of ``data`` needs an entry, additional entries are
          ignored.

        Missing sample times (NaN) give NaN for the affected features.
    order : str or list-like, optional
        Order of the saliva samples, similar to the ``order`` parameter of seaborn functions. The order defines which
        sample a list or array ``sample_times`` entry (and a ``sample_idx`` index) refers to, and sample times must
        increase in this order.

        * ``None`` (default): sample labels sorted by value, where numbers in string labels are compared by value
          (``"S2"`` before ``"S10"``); categorical labels keep their category order. This only gives the order of
          collection for labels such as ``"S1"``, ..., ``"S10"`` or ``0``, ..., ``6``, not for labels such as
          ``"pre"``/``"post"`` or pseudonyms.
        * list-like of sample labels: explicit order, e.g., ``order=["pre", "post", "followup"]``. Every sample
          label of ``data`` must be included (otherwise a ``ValueError`` is raised); additional labels are ignored.
        * str: name of an index level or a column of ``data`` whose values define the order, e.g., ``order="time"``
          (order by the `time` column) or ``order="sample_no"`` (order by an index level ``sample_no``). The values
          must give the same order of the samples for every participant.
    participant_level : str, optional
        name of the index level containing participant IDs or ``None`` to use the default name ``participant`` (the
        former default name ``subject`` is still recognized, but deprecated). Default: ``None``

    Returns
    -------
    :obj:`~biopsykit.utils.dtypes.SalivaFeatureDataFrame` or dict of such
        dataframe containing the computed features, or a dict of such if ``saliva_type`` is a sequence

    Raises
    ------
    IndexError
        if invalid `sample_labels` or `sample_idx` is provided
    ValueError
        if ``sample_times`` contain infinite values, if ``sample_times`` do not match the samples of ``data`` (shape,
        or missing or duplicate labels), if ``data`` contains duplicate samples, or if ``order`` does not define the
        order of all samples (missing or duplicate labels, unknown name, or an order that differs between participants)
    :exc:`~biopsykit.utils.exceptions.ValidationError`
        if ``data`` is not a :obj:`~biopsykit.utils.dtypes.SalivaRawDataFrame`

    """
    # check input
    participant_level = _get_participant_level(data, participant_level)
    is_saliva_raw_dataframe(data, saliva_type, participant_level=participant_level)

    if sample_idx is None and sample_labels is None:
        raise IndexError("Either `sample_labels` or `sample_idx` must be supplied as parameter!")

    if sample_idx is not None and sample_labels is not None:
        raise IndexError("Either `sample_labels` or `sample_idx` must be supplied as parameter, not both!")

    # sample labels in sample order (resolved on the full data, since 'order' may name a column)
    data, order = _prepare_sample_order(data, order)

    if isinstance(saliva_type, Sequence) and not isinstance(saliva_type, str):
        dict_result = {}
        for saliva in saliva_type:
            saliva_col = [saliva]
            if "time" in data:
                saliva_col = [*saliva_col, "time"]
            dict_result[saliva] = slope(
                data[saliva_col],
                sample_labels=sample_labels,
                sample_idx=sample_idx,
                saliva_type=saliva,
                sample_times=sample_times,
                order=order,
                participant_level=participant_level,
            )
        return dict_result

    sample_times = _get_sample_times(data, saliva_type, sample_times, order=order)
    _check_sample_times(sample_times)

    # one row per participant, one column per sample (in sample order, matching ``sample_times``)
    data = _unstack_samples(data[saliva_type], order)

    sample_labels, sample_idx = _get_saliva_idx_labels(data.columns, sample_labels=sample_labels, sample_idx=sample_idx)

    out = pd.DataFrame(
        np.diff(data.iloc[:, sample_idx]) / np.diff(sample_times[..., sample_idx]),
        index=data.index,
        columns=["{}_slope{}{}".format(saliva_type, *sample_labels)],
    )
    out.columns.name = "saliva_feature"

    # check output
    is_saliva_feature_dataframe(out, saliva_type, participant_level=participant_level)

    return _SalivaFeatureDataFrame(out)


def standard_features(
    data: pd.DataFrame,
    saliva_type: str | Sequence[str] | None = "cortisol",
    group_cols: str | Sequence[str] | None = None,
    keep_index: bool | None = True,
    *,
    order: str | Sequence | None = None,
    participant_level: str | None = None,
) -> SalivaFeatureDataFrame | dict[str, SalivaFeatureDataFrame]:
    """Compute a set of `standard features` on saliva data.

    The following list of features is computed:

    * ``argmax``: Argument (=index) of the maximum value
    * ``mean``: Mean value
    * ``std``: Standard deviation
    * ``skew``: Skewness
    * ``kurt``: Kurtosis

    For all features the built-in pandas functions (e.g. :meth:`pandas.DataFrame.mean`) will be used,
    except for ``argmax``, which will use numpy's function (:func:`numpy.argmax`). The functions will be applied on the
    dataframe using the `aggregate` functions from pandas (:meth:`pandas.DataFrame.agg`).

    The output feature names will be ``argmax``, ``mean``, ``std``, ``skew``, ``kurt``, preceded by the name of the
    saliva type to allow better conversion into long-format later on (if desired).
    So e.g., for cortisol, it will be: ``cortisol_argmax``.

    Parameters
    ----------
    data : :obj:`~biopsykit.utils.dtypes.SalivaRawDataFrame`
        saliva data in `SalivaRawDataFrame` format
    saliva_type : str or sequence of str
        saliva type or sequence of saliva types to compute features on
    group_cols: str or sequence of str, optional
        columns to group on before applying the aggregate function. If ``group_cols`` is ``None`` (the default),
        data will be grouped on by all columns except the `sample` column. Usually, data wants to be grouped by
        `participant` (followed by `condition`, `day`, `night`, etc., if applicable).
    keep_index : bool, optional
        whether to try keeping the old index or use the new index returned by the groupby-aggregate-function.
        Keeping the old index is e.g. useful if the dataframe has a multiindex with several levels, but grouping is
        only performed on a subset of these levels. Default: ``True``

    order : str or list-like, optional
        Sample order as in :func:`auc`.
    participant_level : str, optional
        name of the index level containing participant IDs or ``None`` to use the default name ``participant`` (the
        former default name ``subject`` is still recognized, but deprecated). Default: ``None``

    Returns
    -------
    :obj:`~biopsykit.utils.dtypes.SalivaFeatureDataFrame` or dict of such
        dataframe containing the computed features, or a dict of such if ``saliva_type`` is a sequence

    Raises
    ------
    :exc:`~biopsykit.utils.exceptions.ValidationError`
        if ``data`` is not a :obj:`~biopsykit.utils.dtypes.SalivaRawDataFrame`
    :exc:`~biopsykit.utils.exceptions.DataFrameTransformationError`
        if ``keep_index`` is ``True``, but applying the old index fails

    """
    # check input
    participant_level = _get_participant_level(data, participant_level)
    is_saliva_raw_dataframe(data, saliva_type, participant_level=participant_level)
    data, order = _prepare_sample_order(data, order)

    if isinstance(saliva_type, Sequence) and not isinstance(saliva_type, str):
        dict_result = {}
        for saliva in saliva_type:
            dict_result[saliva] = standard_features(
                data,
                saliva_type=saliva,
                group_cols=group_cols,
                keep_index=keep_index,
                order=order,
                participant_level=participant_level,
            )
        return dict_result

    group_cols = _get_group_cols(data, group_cols, "sample", "standard_features")

    data = _sort_samples_within_participants(data, order)
    out = data.groupby(group_cols)[[saliva_type]].agg(
        [
            ("argmax", _argmax),
            ("mean", "mean"),
            ("std", "std"),
            ("skew", ss.skew),
            ("kurtosis", ss.kurtosis),
        ],
    )
    if keep_index:
        try:
            out = _restore_index(out, data, group_cols)
        except ValueError as e:
            raise DataFrameTransformationError(
                "DataFrame transformation failed: Unable to keep old dataframe index because index does not match with "
                "output data shape, possibly because 'groupby' recuded the index. "
                "Consider setting 'keep_index' to 'False'. "
                f"The exact error was:\n\n{e!s}"
            ) from e

    # drop 'saliva_type' multiindex column and add as prefix to columns to ensure consistent naming with
    # the other saliva functions
    out.columns = out.columns.droplevel(0)
    out = out.add_prefix(f"{saliva_type}_")
    out.columns.name = "saliva_feature"

    # check output
    is_saliva_feature_dataframe(out, saliva_type, participant_level=participant_level)

    return _SalivaFeatureDataFrame(out)


def _argmax(data: pd.Series) -> float:
    """Return the position of the maximum value, ignoring missing values, or NaN if all values are missing."""
    return np.nan if data.isna().all() else data.argmax()


def _restore_index(out: pd.DataFrame, data: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    """Assign ``index`` to the aggregated ``out`` by matching the grouping keys, not the row positions.

    Raises
    ------
    ValueError
        if the grouping keys do not map one-to-one to the rows of ``index``

    """
    group_cols = list(group_cols)
    index = data.unstack(level="sample").index
    if set(group_cols).issubset(index.names):
        keys = index.to_frame(index=False)[group_cols]
    else:
        frame = data.reset_index()
        participants = list(index.names)
        mapping = frame[list(dict.fromkeys([*participants, *group_cols]))].drop_duplicates()
        mapping = mapping.set_index(participants)
        if not mapping.index.is_unique:
            raise ValueError("grouping keys vary within a participant")
        keys = mapping.reindex(index).reset_index()[group_cols]
    key_index = pd.MultiIndex.from_frame(keys) if len(group_cols) > 1 else pd.Index(keys[group_cols[0]])
    if not key_index.is_unique or len(key_index) != len(out) or not key_index.isin(out.index).all():
        raise ValueError("grouping keys do not map one-to-one to the original index")
    out = out.loc[key_index]
    out.index = index
    return out


def mean_se(
    data: SalivaRawDataFrame,
    saliva_type: str | Sequence[str] | None = "cortisol",
    group_cols: str | list[str] | None = None,
    remove_s0: bool | None = None,
    *,
    order: str | Sequence | None = None,
    remove_first: bool = False,
    participant_level: str | None = None,
) -> SalivaMeanSeDataFrame | dict[str, SalivaMeanSeDataFrame]:
    """Compute mean and standard error per saliva sample.

    Parameters
    ----------
    data : :class:`~biopsykit.utils.dtypes.SalivaRawDataFrame`
        saliva data in `SalivaRawDataFrame` format
    saliva_type : str or sequence of str
        saliva type or sequence of saliva types to compute features on
    group_cols: str or list of str, optional
        columns to group on before computing mean and se. If ``group_cols`` is ``None`` (the default),
        data will be grouped on by all columns except the `sample` column. Usually, data wants to be grouped by
        `participant` (followed by `condition`, `day`, `night`, etc., if applicable).
    remove_s0 : bool, optional
        Deprecated. Remove samples labeled 0, "0", or "S0".
    remove_first : bool, optional
        Remove the first sample in sample order. Default: False.

    order : str or list-like, optional
        Sample order as in :func:`auc`.
    participant_level : str, optional
        name of the index level containing participant IDs or ``None`` to use the default name ``participant`` (the
        former default name ``subject`` is still recognized, but deprecated). Default: ``None``

    Returns
    -------
    :class:`~biopsykit.utils.dtypes.SalivaMeanSeDataFrame`
        dataframe with mean and standard error per saliva sample or a dict of such if ``saliva_type`` is a sequence

    Raises
    ------
    :exc:`~biopsykit.utils.exceptions.ValidationError`
        if ``data`` is not a :obj:`~biopsykit.utils.dtypes.SalivaRawDataFrame`


    """
    # check input
    participant_level = _get_participant_level(data, participant_level)
    is_saliva_raw_dataframe(data, saliva_type, participant_level=participant_level)
    data, order = _prepare_sample_order(data, order)

    if isinstance(saliva_type, Sequence) and not isinstance(saliva_type, str):
        dict_result = {}
        # group columns that are data columns (not index levels) must stay in the selection
        group_data_cols = [
            col for col in ([group_cols] if isinstance(group_cols, str) else group_cols or []) if col in data.columns
        ]
        for biomarker in saliva_type:
            biomarker_cols = [biomarker]
            if "time" in data:
                biomarker_cols = ["time", *biomarker_cols]
            biomarker_cols = list(dict.fromkeys([*group_data_cols, *biomarker_cols]))
            dict_result[biomarker] = mean_se(
                data[biomarker_cols],
                saliva_type=biomarker,
                group_cols=group_cols,
                remove_s0=remove_s0,
                remove_first=remove_first,
                order=order,
                participant_level=participant_level,
            )
        return dict_result

    data = _drop_samples(data, _samples_to_remove(order, remove_first, remove_s0))

    group_cols = _get_group_cols(data, group_cols, participant_level, "mean_se")
    _mean_se_assert_group_cols(data, group_cols)

    if "time" in data.columns and "time" not in group_cols:
        # add 'time' column to grouper if it's in the data and wasn't added yet because otherwise
        # we would loose this column
        group_cols = [*group_cols, "time"]

    data_mean_se = data.groupby(group_cols).agg(["mean", se])[saliva_type]
    is_saliva_mean_se_dataframe(data_mean_se)

    return _SalivaMeanSeDataFrame(_sort_by_sample_order(data_mean_se, order))


def _mean_se_assert_group_cols(data: pd.DataFrame, group_cols: Sequence[str]):
    if group_cols == list(data.index.names):
        # if data should be grouped by *all* index levels we can not compute an aggregation
        raise DataFrameTransformationError(
            "Cannot compute mean and standard error on data because *all* index "
            "columns were selected as group columns, so each sample value would be one group of its own!"
        )
    if "sample" not in group_cols:
        raise DataFrameTransformationError(
            "Error computing mean and standard error on data: 'sample' index level needs to be added as group column!"
        )
