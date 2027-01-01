"""Utility functions for working with saliva dataframes."""

import re
import warnings
from collections.abc import Sequence
from datetime import datetime, time

import numpy as np
import numpy.typing as npt
import pandas as pd

from biopsykit.utils._datatype_validation_helper import _assert_has_index_levels, _assert_is_dtype
from biopsykit.utils._types_internal import arr_t
from biopsykit.utils.dtypes import SalivaFeatureDataFrame, SalivaRawDataFrame, _SalivaRawDataFrame

__all__ = [
    "extract_saliva_columns",
    "get_saliva_column_suggestions",
    "saliva_feature_wide_to_long",
    "sample_times_datetime_to_minute",
]


def saliva_feature_wide_to_long(
    data: SalivaFeatureDataFrame,
    saliva_type: str,
) -> pd.DataFrame:
    """Convert ``SalivaFeatureDataFrame`` from wide-format into long-format.

    Parameters
    ----------
    data : :class:`~biopsykit.utils.dtypes.SalivaFeatureDataFrame`
        dataframe containing saliva features in wide-format, i.e. one column per saliva sample, one row per subject.
    saliva_type : str
        saliva type (e.g. 'cortisol')

    Returns
    -------
    :class:`~pandas.DataFrame`
        dataframe with saliva features in long-format

    """
    data = data.filter(like=saliva_type)
    index_cols = list(data.index.names)
    j = "saliva_feature"
    # iteratively build up long-format dataframe
    data = pd.wide_to_long(
        data.reset_index(),
        stubnames=saliva_type,
        i=index_cols,
        j=j,
        sep="_",
        suffix=r"\w+",
    )

    # reorder levels and sort
    return data.reorder_levels([*index_cols, j]).sort_index()


def get_saliva_column_suggestions(
    data: pd.DataFrame, saliva_type: str | Sequence[str]
) -> list[str] | dict[str, list[str]]:
    r"""Automatically extract possible saliva data columns from a pandas dataframe.

    This is for example useful when one large dataframe is used to store demographic information,
    questionnaire data and saliva data.

    Sample IDs in column names follow this convention: every run of digits in a column name is one number (e.g., the
    sample number or a day number), and the suggested pattern matches it with the capture group ``(\d+)``. So
    ``cortisol1``, ..., ``cortisol10`` share the single pattern ``^cortisol(\d+)$``. Digits that are part of the
    analyte name (``il6``, ``IL6``, ``il-6``, ``IL-6``, ``il_6``, ``IL_6``) are kept literally, so ``il6_1``, ...,
    ``il6_12`` give ``^il6_(\d+)$``. All other characters are matched literally (regex special characters are
    escaped).

    For ``cortisol``, ``amylase``, and ``il6``, a column belongs to the analyte if its name contains one of the known
    spellings. For ``crp``, ``progesterone``, and ``estradiol``, the analyte name is matched case-insensitively and
    must not be part of a longer word. Spaces, dashes (also Unicode dashes), underscores, and brackets are treated as
    the same separator:

    * ``crp``: ``CRP``, ``hsCRP``, ``hs-CRP``, ``C-reactive protein``
    * ``progesterone``: ``progesterone``
    * ``estradiol``: ``estradiol``, ``oestradiol``, optionally with ``17-beta`` (``17β``, ``17ß``) before or after,
      whose digits are no sample numbers

    The full names ``progesterone`` and ``estradiol`` may be directly followed by a sample ID like ``S1``; ``CRP``
    may not (write ``CRP_S1``).

    For these three analytes, the following columns are never suggested and have to be selected manually via
    ``col_pattern`` in :func:`extract_saliva_columns` if they are wanted:

    * abbreviations such as ``P4`` or ``E2``
    * other compounds, e.g., ``17-OH-progesterone``, ``ethinyl-estradiol``, ``17-alpha-estradiol``, or esters and
      conjugates such as ``estradiol valerate``
    * ratios and derived values (names with words such as ``ratio``, ``delta``, ``change``, ``mean``, or ``index``)
    * names that also contain another analyte, e.g., ``estradiol_progesterone``
    * column labels that are not strings

    This list cannot cover every derived value, so check the suggested pattern for your column names.

    Parameters
    ----------
    data: :class:`~pandas.DataFrame`
        dataframe which should be extracted
    saliva_type: str or sequence of str
        saliva type or sequence of saliva types to use to extract columns (e.g. 'cortisol')

    Returns
    -------
    list or dict
        list of suggested column patterns (regular expressions) or dict of such if ``saliva_type`` is a sequence.
        More than one pattern means that the column names are ambiguous (e.g., ``amys0`` and ``amyls0``).

    """
    # check if input is dataframe
    _assert_is_dtype(data, pd.DataFrame)

    if isinstance(saliva_type, Sequence) and not isinstance(saliva_type, str):
        data = _inference_columns(data, saliva_type)
        dict_result = {}
        for saliva in saliva_type:
            dict_result[saliva] = get_saliva_column_suggestions(data=data, saliva_type=saliva)
        return dict_result

    valid_types = [*_dict_saliva_type_suggs, *_dict_saliva_type_regexes]
    if saliva_type not in valid_types:
        raise ValueError(f"Invalid saliva type '{saliva_type}'! Must be one of {valid_types}.")

    if saliva_type in _dict_saliva_type_regexes:
        sugg_filt = [col for col in data.columns if _is_analyte_column(col, saliva_type)]
    else:
        sugg_filt = [col for col in data.columns if any(k in col for k in _dict_saliva_type_suggs[saliva_type])]
    sugg_filt = list(filter(lambda s: any(str(i) in s for i in range(20)), sugg_filt))
    sugg_filt = list(
        filter(
            lambda s: all(
                k not in s
                for k in (
                    "AUC",
                    "auc",
                    "TSST",
                    "max",
                    "log",
                    "inc",
                    "lg",
                    "ln",
                    "GenExp",
                    "inv",
                )
            ),
            sugg_filt,
        )
    )
    # build one regex per column naming scheme: each run of digits (outside the analyte name) is one number
    patterns = {_column_name_to_pattern(col) for col in sugg_filt}
    return sorted(pattern for pattern in patterns if pattern is not None)


def _column_name_to_pattern(column: str) -> str | None:
    r"""Convert a column name into a regex with one ``(\d+)`` group per run of digits.

    Digits that are part of an analyte name (e.g., ``il6``) are kept literally.

    Returns
    -------
    str or None
        regex pattern, or ``None`` if the column name contains no number outside the analyte name

    """
    # splitting with a capture group gives the analyte names at the odd positions; they are kept literally
    parts = _ANALYTE_NAMES_WITH_DIGITS.split(column)
    pattern = "".join(
        re.escape(part) if i % 2 else re.sub(r"\d+", lambda _: _NUMBER_GROUP, re.escape(part))
        for i, part in enumerate(parts)
    )
    if _NUMBER_GROUP not in pattern:
        return None
    return f"^{pattern}$"


def extract_saliva_columns(
    data: pd.DataFrame, saliva_type: str | Sequence[str], col_pattern: str | Sequence[str | None] | None = None
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    """Extract saliva sample columns from a pandas dataframe.

    Parameters
    ----------
    data: :class:`~pandas.DataFrame`
        dataframe to extract columns from
    saliva_type: str or sequence of str
        saliva type or sequence of saliva types to use to extract columns (e.g. 'cortisol')
    col_pattern: str or sequence of str, optional
        String pattern or sequence of patterns to identify saliva columns, one pattern per saliva type.
        A single string pattern is valid for exactly one saliva type. A sequence of patterns must contain exactly
        as many entries as there are saliva types. ``None`` infers all patterns using
        :func:`get_saliva_column_suggestions`; individual entries may also be ``None`` to infer that pattern.
        For pairs that include ``crp``, ``progesterone``, or ``estradiol``, a column selected by an inferred pattern
        must not be selected for the other saliva type, too. Columns selected by explicitly passed patterns only may
        overlap.

    Returns
    -------
    :class:`~pandas.DataFrame` or dict
        pandas dataframe with extracted columns or dict of such if ``saliva_type`` is a sequence

    Raises
    ------
    ValueError
        if no or ambiguous column patterns are inferred, or if an inferred pattern of a pair with ``crp``,
        ``progesterone``, or ``estradiol`` selects a column that is also selected for the other saliva type

    """
    if isinstance(saliva_type, Sequence) and not isinstance(saliva_type, str):
        if col_pattern is None:
            col_pattern = [None] * len(saliva_type)
        elif isinstance(col_pattern, str):
            col_pattern = [col_pattern]
        if len(saliva_type) != len(col_pattern):
            raise ValueError("'saliva_type' and 'col_pattern' must have same length!")
        candidates = _inference_columns(data, saliva_type)
        result = {
            saliva: extract_saliva_columns(
                data=candidates if col_p is None else data, saliva_type=saliva, col_pattern=col_p
            )
            for saliva, col_p in zip(saliva_type, col_pattern, strict=True)
        }
        inferred = [saliva for saliva, col_p in zip(saliva_type, col_pattern, strict=True) if col_p is None]
        _assert_disjoint_columns(result, inferred)
        return result

    if isinstance(col_pattern, Sequence) and not isinstance(col_pattern, str):
        if len(col_pattern) != 1:
            raise ValueError("'saliva_type' and 'col_pattern' must have same length!")
        col_pattern = col_pattern[0]

    if col_pattern is None:
        col_suggs = get_saliva_column_suggestions(data, saliva_type)
        if len(col_suggs) == 0:
            raise ValueError(
                f"No saliva columns for saliva type '{saliva_type}' were found! Please specify 'col_pattern' manually."
            )
        if len(col_suggs) > 1:
            raise ValueError(
                f"Column names for saliva type '{saliva_type}' are ambiguous: more than one possible column pattern "
                f"was found ({col_suggs}). Please specify the correct one via 'col_pattern'."
            )
        col_pattern = col_suggs[0]
    return data.filter(regex=col_pattern)


def _sample_times_datetime_to_minute_apply(
    sample_times: pd.DataFrame | pd.Series,
) -> pd.DataFrame | pd.Series:
    if isinstance(sample_times.to_numpy().flatten()[0], pd.Timedelta | np.timedelta64):
        return sample_times.apply(pd.to_timedelta)
    return sample_times.astype(str).apply(pd.to_datetime)


def sample_times_datetime_to_minute(
    sample_times: pd.Series | pd.DataFrame, *, order: str | Sequence | None = None
) -> pd.Series | pd.DataFrame:
    """Convert sample times from datetime or timedelta objects into minutes.

    In order to compute certain saliva features (such as :func:`~biopsykit.saliva.auc` or
    :func:`~biopsykit.saliva.slope`) the saliva sampling times are needed.
    This function can be used to convert sampling times into minutes relative to the first saliva sample.

    Parameters
    ----------
    sample_times : :class:`~pandas.Series` or :class:`~pandas.DataFrame`
        saliva sampling times in a Python datetime- or timedelta-related format.
        If ``sample_times`` is a Series, it is assumed to be in long-format and will be unstacked into wide-format
        along the `sample` level.
        If ``sample_times`` is a DataFrame, it is assumed to be in wide-format already.
        If values in ``sample_times`` are ``str``, they are assumed to be strings with time information only
        (**not** including date), e.g., "09:00", "09:15", ...
    order : str or list-like, optional
        Sample order as in :func:`~biopsykit.saliva.auc`. For wide input, use sample labels.

    Returns
    -------
    :class:`~pandas.DataFrame`
        dataframe in wide-format with saliva sampling times in minutes relative to the first saliva sample

    Raises
    ------
    ValueError
        if sample times are not in a datetime- or timedelta-related format

    """
    if isinstance(sample_times.to_numpy().flatten()[0], str):
        sample_times = _get_sample_times_str(sample_times)

    if not isinstance(
        sample_times.to_numpy().flatten()[0], time | datetime | pd.Timedelta | np.timedelta64 | np.datetime64
    ):
        raise TypeError(
            "Sample times must be instance of `datetime.datetime()`, `datetime.time()`,"
            " `np.datetime64`, `np.timedelta64`, or `pd.Timedelta`!"
        )

    is_series = isinstance(sample_times, pd.Series)
    if is_series:
        _assert_has_index_levels(sample_times, index_levels=["sample"], match_atleast=True)
        # unstack the multi-index dataframe in the 'samples' level so that time differences can be computed in minutes.
        # Then stack it back together
        frame, labels = _prepare_sample_order(sample_times.to_frame("time"), order)
        sample_times = _unstack_samples(frame["time"], labels)
    else:
        labels = sample_times.columns
        if order is None or (isinstance(order, str) and order == "sample"):
            if isinstance(labels.dtype, pd.CategoricalDtype):
                labels = labels.sort_values()
            labels = labels[_sample_order(labels)]
        elif isinstance(order, str):
            raise ValueError("For wide sample times, order must be a sequence of sample labels.")
        else:
            requested = pd.Index(list(order))
            if not requested.is_unique or not labels.isin(requested).all():
                raise ValueError("order must include every sample label exactly once.")
            labels = requested[requested.isin(labels)]
        sample_times = sample_times.loc[:, labels]

    sample_times = _sample_times_datetime_to_minute_apply(sample_times)

    sample_times = sample_times.diff(axis=1).apply(lambda s: s.dt.total_seconds() / 60)
    sample_times = sample_times.cumsum(axis=1)
    sample_times.iloc[:, 0] = sample_times.iloc[:, 0].fillna(0)
    if is_series:
        sample_times = sample_times.stack()
    return sample_times


def _get_sample_times_str(sample_times: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    if isinstance(sample_times, pd.DataFrame):
        return pd.to_timedelta(sample_times.stack()).unstack("sample")
    return pd.to_timedelta(sample_times)


_S0_LABELS = (0, "0", "S0")
"""Sample labels removed by the deprecated ``remove_s0`` parameter."""

_REMOVE_S0_DEPRECATION = (
    "`remove_s0` is deprecated and will be removed in a future version; use `remove_first` instead. "
    "Note that `remove_s0=True` removes the sample labeled 'S0', '0', or 0 (and nothing if there is no such sample), "
    "whereas `remove_first=True` always removes the first sample in sample order (see `order`)."
)


def _samples_to_remove(
    order: pd.Index, remove_first: bool | None = False, remove_s0: bool | None = None, stacklevel: int = 3
) -> pd.Index:
    """Return the sample labels that are removed by ``remove_first`` or the deprecated ``remove_s0``.

    Parameters
    ----------
    order : :class:`~pandas.Index`
        sample labels in sample order (see :func:`_resolve_sample_order`)
    remove_first : bool, optional
        ``True`` to remove the first sample in sample order
    remove_s0 : bool, optional
        deprecated: ``True`` to remove the sample labeled ``S0``, ``"0"``, or ``0`` (if present). ``None`` if not given.
    stacklevel : int, optional
        stack level of the deprecation warning

    Returns
    -------
    :class:`~pandas.Index`
        sample labels to remove (possibly empty)

    Raises
    ------
    ValueError
        if both ``remove_first`` and ``remove_s0`` are ``True``

    """
    if remove_s0 is not None:
        if remove_s0 and remove_first:
            raise ValueError("'remove_s0' and 'remove_first' must not both be True. Use only 'remove_first'.")
        warnings.warn(_REMOVE_S0_DEPRECATION, FutureWarning, stacklevel=stacklevel)
    if remove_first:
        return order[:1]
    if remove_s0:
        return order[order.isin(_S0_LABELS)]
    return order[:0]


def _drop_samples(data: SalivaRawDataFrame, labels: pd.Index | None) -> SalivaRawDataFrame:
    """Drop the saliva samples with the given labels (e.g., from :func:`_samples_to_remove`) from ``data``."""
    if labels is None or len(labels) == 0:
        return data
    return _SalivaRawDataFrame(data.drop(list(labels), level="sample"))


def _check_sample_times(sample_times: npt.NDArray) -> None:
    """Check that sample times are not infinite and monotonously increasing.

    Missing sample times (NaN) are allowed and features that depend on a missing time are NaN. Monotonicity is
    checked on the non-missing times of each row (shared 1D times or per-subject 2D times).

    Parameters
    ----------
    sample_times : array-like
        list of sample times

    Raises
    ------
    ValueError
        if ``sample_times`` contains infinite values or if values in ``sample_times`` are not monotonously increasing

    """
    if np.isinf(sample_times).any():
        raise ValueError("'sample_times' must not contain infinite values.")
    times = np.asarray(sample_times, dtype=float)
    for row in np.atleast_2d(times):
        if np.any(np.diff(row[~np.isnan(row)]) <= 0):
            raise ValueError("'sample_times' must be increasing!")


def _sample_order(labels: pd.Index) -> npt.NDArray[np.int_]:
    """Return the positions that put sample labels into sample order.

    The sample order is the sorted order of the sample labels:

    * String labels are sorted with numbers compared by value, i.e., runs of digits are zero-padded to a common width
      before sorting (``"S2"`` before ``"S10"``, ``"2"`` before ``"10"``). If all runs of digits have the same width
      (e.g., ``"S0"``, ..., ``"S9"``), this is the plain lexicographic order.
    * Categorical labels keep their category order.
    * All other labels (e.g., integers) are sorted by value. Labels that cannot be compared with each other (e.g., a
      mix of integers and strings) keep their order.

    Parameters
    ----------
    labels : :class:`~pandas.Index`
        sample labels, as returned by unstacking the `sample` index level

    Returns
    -------
    :class:`~numpy.ndarray`
        positions of ``labels`` in sample order

    """
    positions = np.arange(len(labels))
    if isinstance(labels.dtype, pd.CategoricalDtype):
        return positions
    labels = list(labels)
    if all(isinstance(label, str) for label in labels):
        width = max((len(run) for label in labels for run in re.findall(r"\d+", label)), default=0)
        keys = [(re.sub(r"\d+", lambda m: m.group().zfill(width), label), label) for label in labels]
    else:
        keys = labels
    try:
        return np.array(sorted(positions, key=lambda i: keys[i]), dtype=int)
    except TypeError:
        return positions


def _resolve_sample_order(data: pd.DataFrame, order: str | Sequence | None = None) -> pd.Index:
    """Resolve the order of the saliva samples in ``data``.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        saliva data in `SalivaRawDataFrame` format
    order : str or list-like, optional
        * ``None``: default sample order (see :func:`_sample_order`).
        * list-like of sample labels: explicit order. Every sample label of ``data`` must be included, additional
          labels are ignored.
        * str: name of an index level or a column of ``data`` whose values define the order of the samples. The
          values must give the same order of the samples for every participant.

    Returns
    -------
    :class:`~pandas.Index`
        sample labels of ``data`` in sample order

    Raises
    ------
    ValueError
        if ``data`` contains duplicate samples, if ``order`` misses sample labels of ``data`` or contains duplicates,
        or if ``order`` is a name that does not define a unique sample order

    """
    _assert_unique_sample_index(data)
    # sample labels in the (sorted) order in which pandas unstacks them
    if data.index.nlevels > 1:
        labels = pd.Series(np.zeros(len(data)), index=data.index).unstack(level="sample").columns
    else:
        labels = data.index.unique()
        if isinstance(labels.dtype, pd.CategoricalDtype):
            labels = labels.sort_values()
    if order is None:
        return labels[_sample_order(labels)]
    if isinstance(order, str):
        return _sample_order_from_values(data, order, labels)

    order = pd.Index(list(order))
    duplicates = order[order.duplicated()].unique()
    if len(duplicates) > 0:
        raise ValueError(f"'order' contains duplicate sample labels: {list(duplicates)}")
    missing = labels[~labels.isin(order)]
    if len(missing) > 0:
        raise ValueError(
            f"'order' does not contain the sample labels {list(missing)} of 'data'. 'order' must include every sample."
        )
    return order[order.isin(labels)]


def _prepare_sample_order(data: pd.DataFrame, order: str | Sequence | None = None) -> tuple[pd.DataFrame, pd.Index]:
    """Resolve the sample order and move an index level that defines it into a column.

    An index level that describes the samples (e.g., ``sample_no``) would split each participant into several rows
    when unstacking the `sample` level, so it is moved into a column of ``data`` before resolving the order. Index
    levels that identify samples (i.e., dropping them would give duplicate samples, e.g., ``subject``) are kept.

    Returns
    -------
    data : :class:`~pandas.DataFrame`
        saliva data (with the index level ``order`` moved into a column, if applicable)
    order : :class:`~pandas.Index`
        sample labels of ``data`` in sample order (see :func:`_resolve_sample_order`)

    """
    if (
        isinstance(order, str)
        and order != "sample"
        and order in data.index.names
        and order not in data.columns
        and data.index.nlevels > 2
        and data.index.droplevel(order).is_unique
    ):
        data = data.reset_index(order)
    return data, _resolve_sample_order(data, order)


def _sample_order_from_values(data: pd.DataFrame, name: str, labels: pd.Index) -> pd.Index:
    """Order the samples by the values of the index level or column ``name`` of ``data``."""
    in_index = name in data.index.names
    in_columns = name in data.columns
    if in_index == in_columns:
        where = "both an index level and a column" if in_index else "neither an index level nor a column"
        raise ValueError(f"'order' must name an index level or a column of 'data', but '{name}' is {where}.")
    values = data.index.get_level_values(name) if in_index else data[name].to_numpy()
    # one row per participant, one column per sample
    series = pd.Series(values, index=data.index)
    wide = (series.to_frame().T if data.index.nlevels == 1 else series.unstack(level="sample")).reindex(columns=labels)
    undefined = wide.columns[wide.isna().all()]
    if len(undefined) > 0:
        raise ValueError(f"'order' ('{name}') has no values for the samples {list(undefined)} of 'data'.")
    # order the samples by their smallest value, then check that every participant has this order
    first_values = wide.min()
    order = labels[np.argsort(first_values.to_numpy(), kind="stable")]
    for participant, row in wide[order].iterrows():
        values = row.dropna()
        if not all(a < b for a, b in zip(values.iloc[:-1], values.iloc[1:], strict=True)):
            raise ValueError(
                f"'order' ('{name}') does not define a unique sample order that is the same for every participant: "
                f"participant {participant} has the values {values.to_dict()} (expected strictly increasing in the "
                f"order {list(order)})."
            )
    return order


def _unstack_samples(data: pd.Series, order: pd.Index | None = None) -> pd.DataFrame:
    """Unstack the `sample` index level of a saliva series into columns ordered by sample order.

    Parameters
    ----------
    data : :class:`~pandas.Series`
        one column of saliva data in `SalivaRawDataFrame` format (e.g., the saliva type or the `time` column)
    order : :class:`~pandas.Index`, optional
        sample labels in sample order (see :func:`_resolve_sample_order`). Labels that are not in ``data`` are
        ignored. ``None`` to use the default sample order (see :func:`_sample_order`).

    Returns
    -------
    :class:`~pandas.DataFrame`
        wide-format data with one row per participant and one column per sample (in sample order)

    """
    wide = data.unstack(level="sample")
    if order is None:
        return wide.iloc[:, _sample_order(wide.columns)]
    return wide.loc[:, order[order.isin(wide.columns)]]


def _sort_by_sample_order(data: pd.DataFrame, order: pd.Index) -> pd.DataFrame:
    """Sort rows by all index levels (like a pandas ``groupby``), with the `sample` level in sample order.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        dataframe with a `sample` index level, e.g., the output of :func:`~biopsykit.saliva.mean_se`
    order : :class:`~pandas.Index`
        sample labels in sample order (see :func:`_resolve_sample_order`)

    Returns
    -------
    :class:`~pandas.DataFrame`
        sorted dataframe

    """
    keys = [
        order.get_indexer(data.index.get_level_values(name))
        if name == "sample"
        else pd.factorize(data.index.get_level_values(name), sort=True)[0]
        for name in data.index.names
    ]
    return data.iloc[np.lexsort(keys[::-1])]


def _sort_samples_within_participants(data: pd.DataFrame, order: pd.Index) -> pd.DataFrame:
    """Sort the rows of each participant into sample order; participants keep the order of their first row.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        saliva data in `SalivaRawDataFrame` format
    order : :class:`~pandas.Index`
        sample labels in sample order (see :func:`_resolve_sample_order`)

    Returns
    -------
    :class:`~pandas.DataFrame`
        sorted saliva data

    """
    participants = pd.factorize(data.index.droplevel("sample"))[0]
    ranks = order.get_indexer(data.index.get_level_values("sample"))
    return data.iloc[np.lexsort((ranks, participants))]


def _assert_unique_sample_index(data: pd.DataFrame) -> None:
    """Raise a ``ValueError`` if a saliva sample occurs more than once in the index of ``data``."""
    duplicates = data.index[data.index.duplicated()].unique()
    if len(duplicates) > 0:
        raise ValueError(f"'data' contains duplicate saliva samples in its index: {list(duplicates)}")


def _get_sample_times(
    data: pd.DataFrame,
    saliva_type: str,
    sample_times: npt.NDArray | Sequence[int] | pd.Series | pd.DataFrame | None = None,
    remove: pd.Index | None = None,
    order: pd.Index | None = None,
) -> npt.NDArray:
    """Get saliva sample times aligned to the saliva samples in ``data``.

    The sample times are matched to the wide-format saliva data, i.e., to
    ``_unstack_samples(data[saliva_type], order)`` (after removing the samples ``remove``, see
    :func:`_samples_to_remove`):

    * ``None``: the `time` column of ``data`` (aligned by participant and sample label).
    * :class:`~pandas.Series` or :class:`~pandas.DataFrame`: aligned by label (see :func:`_labeled_sample_times`).
    * array-like: aligned by position (see :func:`_positional_sample_times`).

    Returns
    -------
    :class:`~numpy.ndarray`
        shared sample times with shape (n_samples,) or per-participant sample times with shape
        (n_participants, n_samples). Per-participant times of a single participant are returned as shared times.

    Raises
    ------
    ValueError
        if no sample times are available, if ``data`` contains duplicate samples, or if ``sample_times`` do not match
        the samples (labels or shape) of ``data``

    """
    _assert_unique_sample_index(data)
    # samples used for the computation (without the removed samples)
    wide_all = _unstack_samples(data[saliva_type], order)
    wide = wide_all if remove is None else wide_all.drop(columns=remove)
    if sample_times is None:
        times = _sample_times_from_column(data, saliva_type, order)
    elif isinstance(sample_times, pd.Series | pd.DataFrame):
        # labeled times only need entries for the samples that are used
        times = _labeled_sample_times(sample_times, wide)
    else:
        # positional times always include the first sample
        times = _positional_sample_times(sample_times, wide_all)

    if isinstance(times, pd.Series):
        return times.loc[wide.columns].to_numpy()
    times = times.loc[wide.index, wide.columns].to_numpy()
    if times.shape[0] == 1:
        # a single participant: per-participant times are shared times
        return times[0]
    return times


def _sample_times_from_column(
    data: pd.DataFrame, saliva_type: str, order: pd.Index | None = None
) -> pd.Series | pd.DataFrame:
    if "time" in data.index.names:
        data = data.reset_index("time")
    if "time" not in data.columns:
        raise ValueError("No sample times specified!")
    # the time column is long-format sample times, aligned to all samples (including a first sample to be removed)
    times = _labeled_sample_times(data["time"], _unstack_samples(data[saliva_type], order))
    first = times.iloc[0]
    if all(np.array_equal(row, first.to_numpy(), equal_nan=True) for row in times.to_numpy()):
        # all participants have the same saliva times
        return first
    return times


def _positional_sample_times(sample_times: arr_t | Sequence, wide: pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Assign sample times given as list or array to the samples of the wide-format saliva data by position.

    The positions follow the sample order (see :func:`_sample_order`), and rows follow the sorted participant keys
    (as returned by unstacking the `sample` index level). Accepted shapes are (n_samples,) for shared times and
    (n_participants, n_samples) for per-participant times. Axes of length 1 are dropped (so (1, n_samples) and
    (n_samples, 1) are shared times), except the sample axis of per-participant times for a single sample, i.e.,
    (n_participants, 1).
    """
    n_participants, n_samples = wide.shape
    times = np.asarray(sample_times)
    squeezed = np.squeeze(times)
    if times.ndim >= 2 and n_samples == 1 and n_participants > 1 and squeezed.shape == (n_participants,):
        # one sample with individual times: squeezing would lose the sample axis
        squeezed = squeezed.reshape(n_participants, 1)
    if times.ndim >= 1 and squeezed.ndim == 0:
        # one participant with one sample
        squeezed = squeezed.reshape(1)
    times = squeezed
    if times.ndim == 2 and times.shape == (n_participants, n_samples):
        return pd.DataFrame(times, index=wide.index, columns=wide.columns)
    if times.ndim == 1:
        if times.shape[0] != n_samples:
            raise ValueError(
                "'sample_times' does not correspond to the number of saliva samples in 'data'! "
                f"Expected {n_samples}, got {times.shape[0]}."
            )
        return pd.Series(times, index=wide.columns)
    if times.ndim == 2:
        raise ValueError(
            "Dimensions of 'sample_times' does not correspond to dimensions of 'data'! "
            f"Expected ({n_samples},) or {(n_participants, n_samples)}, got {times.shape}."
        )
    raise ValueError(f"'sample_times' has invalid dimensions! Expected 1 or 2, got {times.ndim}")


def _labeled_sample_times(sample_times: pd.Series | pd.DataFrame, wide: pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Align sample times given as pandas object to the wide-format saliva data by label.

    * :class:`~pandas.Series` with one index level (named `sample` or unnamed): shared times per sample label.
    * :class:`~pandas.Series` (or one-column :class:`~pandas.DataFrame`) with a `sample` index level and participant
      index levels (long format): per-participant times.
    * :class:`~pandas.DataFrame` without `sample` index level (wide format): one row per participant, one column per
      sample label.

    Participant index levels must be a subset of the non-`sample` index levels of the saliva data (an unnamed index
    is matched to the only participant level). Every sample label and every participant of the saliva data must be
    present in ``sample_times``; additional labels are ignored. Missing times (NaN, or a participant-sample pair
    without a time in long format) are kept as NaN.

    Raises
    ------
    ValueError
        if labels of the saliva data are not present in ``sample_times``, if ``sample_times`` contains duplicate
        labels, or if its index levels cannot be matched

    """
    if isinstance(sample_times, pd.DataFrame) and "sample" in sample_times.index.names:
        if sample_times.shape[1] != 1:
            raise ValueError(
                "'sample_times' in long format (with a 'sample' index level) must have exactly one column, "
                f"got {list(sample_times.columns)}."
            )
        sample_times = sample_times.iloc[:, 0]

    if isinstance(sample_times, pd.Series):
        _assert_unique_labels(sample_times.index, "index")
        if sample_times.index.nlevels == 1:
            if sample_times.index.name not in (None, "sample"):
                raise ValueError(
                    "A 'sample_times' series needs a 'sample' index level (or an unnamed index of sample labels), "
                    f"got index level '{sample_times.index.name}'."
                )
            _assert_labels_present(wide.columns, sample_times.index, "sample labels")
            return sample_times
        if "sample" not in sample_times.index.names:
            raise ValueError(
                "A 'sample_times' series with several index levels needs a 'sample' index level, "
                f"got {list(sample_times.index.names)}."
            )
        sample_times = sample_times.unstack(level="sample")
    else:
        _assert_unique_labels(sample_times.columns, "sample labels (columns)")
        _assert_unique_labels(sample_times.index, "participant labels (index)")

    _assert_labels_present(wide.columns, sample_times.columns, "sample labels")
    return _align_participants(sample_times, wide.index)


def _align_participants(sample_times: pd.DataFrame, participants: pd.Index) -> pd.DataFrame:
    level_names = list(sample_times.index.names)
    if level_names == [None] and participants.nlevels == 1:
        level_names = list(participants.names)
        sample_times = sample_times.rename_axis(index=level_names)
    unknown = [name for name in level_names if name not in participants.names]
    if unknown:
        raise ValueError(
            f"Index levels {unknown} of 'sample_times' are no participant index levels of 'data' "
            f"({list(participants.names)}). Sample times given as pandas DataFrame are matched by label, so their "
            "index must be named after participant index levels of 'data'; pass a list or numpy array (e.g., "
            "'sample_times.to_numpy()') to match them by position."
        )
    keys = participants.to_frame(index=False)[level_names]
    keys = pd.MultiIndex.from_frame(keys) if len(level_names) > 1 else pd.Index(keys.iloc[:, 0])
    _assert_labels_present(keys, sample_times.index, "participants")
    sample_times = sample_times.reindex(keys)
    sample_times.index = participants
    return sample_times


def _assert_unique_labels(labels: pd.Index, name: str) -> None:
    duplicates = labels[labels.duplicated()].unique()
    if len(duplicates) > 0:
        raise ValueError(f"'sample_times' contains duplicate {name}: {list(duplicates)}")


def _assert_labels_present(expected: pd.Index, actual: pd.Index, name: str) -> None:
    missing = expected[~expected.isin(actual)].unique()
    if len(missing) > 0:
        raise ValueError(
            f"'sample_times' has no entry for the {name} {list(missing)} of 'data'. Sample times given as pandas "
            "Series or DataFrame are matched by label; pass a list or numpy array to match them by position."
        )


def _get_saliva_idx_labels(
    columns: pd.Index,
    sample_labels: tuple | Sequence | None = None,
    sample_idx: tuple[int, int] | Sequence[int] | None = None,
) -> tuple[Sequence, Sequence]:
    """Get sample labels and indices from data, if only one of both was specified.

    Parameters
    ----------
    columns : :class:`pandas.Index`
        dataframe columns
    sample_labels : list, optional
        list of sample labels
    sample_idx : list, optional
        list of sample indices

    Returns
    -------
    sample_labels:
        list of sample labels
    sample_idx:
        list of sample indices

    """
    if sample_labels is not None:
        try:
            sample_idx = [columns.get_loc(label) for label in sample_labels]
        except KeyError as e:
            raise IndexError(f"Invalid sample_labels `{sample_labels}`") from e
    else:
        try:
            # ensure list
            sample_idx = list(sample_idx)
            sample_labels = columns[sample_idx]
        except IndexError as e:
            raise IndexError("`sample_idx[1]` is out of bounds!") from e

    if len(sample_idx) != 2:
        raise IndexError(f"Exactly 2 indices needed for computing slope. Got {len(sample_idx)} indices.")

    sample_idx = _get_saliva_idx_labels_sanitize(sample_idx, columns)
    return sample_labels, sample_idx


def _get_saliva_idx_labels_sanitize(sample_idx: list[int], columns: Sequence[str]):
    # replace idx values like '-1' with the actual index
    if sample_idx[0] < 0:
        sample_idx[0] = len(columns) + sample_idx[0]

    if sample_idx[1] < 0:
        sample_idx[1] = len(columns) + sample_idx[1]

    # check that second index is bigger than first index
    if sample_idx[0] >= sample_idx[1]:
        raise IndexError(f"`sample_idx[1]` must be bigger than `sample_idx[0]`. Got {sample_idx}")
    return sample_idx


def _get_group_cols(
    data: SalivaRawDataFrame, group_cols: str | Sequence[str], group_type: str, function_name: str
) -> list[str]:
    """Get appropriate columns for grouping.

    Parameters
    ----------
    data : :class:`~biopsykit.utils.dtypes.SalivaRawDataFrame`
        saliva data in `SalivaRawDataFrame` format
    group_cols : str or list of str
        list of index levels and column names to group by
    group_type : str
        index level that is aggregated and therefore removed from the default group columns: 'sample' (for computing
        features per participant) or the name of the participant level (for computing values per sample)
    function_name : str
        function name for error message: 'standard_features' or 'mean_se'

    Returns
    -------
    list of str
        list of group by columns

    """
    if isinstance(group_cols, str):
        # ensure list
        group_cols = [group_cols]
    elif group_cols is None:
        # group by all available index levels
        group_cols = list(data.index.names)
        group_cols.remove(group_type)

    if any(col not in list(data.index.names) + list(data.columns) for col in group_cols):
        # check for valid groupers
        raise ValueError(
            f"Computing {function_name} failed: Not all of '{group_cols}' are valid index levels or column names!"
        )
    return group_cols


_dict_saliva_type_suggs: dict[str, Sequence[str]] = {
    "cortisol": ["cortisol", "cort", "Cortisol", "_c_"],
    "amylase": ["amylase", "amy", "Amylase", "sAA"],
    "il6": ["il6", "IL6", "il-6", "IL-6", "il_6", "IL_6"],
}
"""Dictionary containing possible column patterns for different saliva types."""

_dict_saliva_type_regexes: dict[str, re.Pattern] = {
    "crp": re.compile(r"(?<![a-z])(?:(?:hs)?crp|(?:hs_?)?c_?reactive_?protein)(?![a-z])"),
    "progesterone": re.compile(r"(?<![a-z])progesterone(?:(?![a-z])|(?=s\d))"),
    "estradiol": re.compile(r"(?<![a-z])o?estradiol(?:(?![a-z])|(?=s\d))"),
}
"""Saliva types whose column names are matched as whole words (applied to normalized column names)."""

_DERIVED_VALUE_REGEX = re.compile(
    r"δ|(?<![a-z])(?:ratios?|quotient|delta|diff|difference|change|slope|mean|median|std|z_?score|percent|pct|index|"
    r"norm|normalized|albumin|testosterone|dhea|cortisol|cort|amylase|amy|saa|il_?6)(?![a-z])"
)
"""Words of normalized column names that mark ratios, derived values, or values of several analytes."""

_OTHER_COMPOUND_REGEXES: dict[str, re.Pattern] = {
    "progesterone": re.compile(
        r"hydroxy|medroxy|desoxy|deoxy|dihydro|acetate|caproate|(?<![a-z])ohp?(?![a-z])",
    ),
    "estradiol": re.compile(
        r"ethinyl|ethynyl|alpha|\u03b1|\u0251|(?<!\d)17_?a(?![a-z])|valerate|benzoate|cypionate|enanthate|glucuronide|sul(?:f|ph)ate"
    ),
}
"""Words of normalized column names that mark compounds other than the analyte."""


def _is_analyte_column(column: object, saliva_type: str) -> bool:
    """Check whether a column can be inferred to contain raw values of ``saliva_type`` (word-matched types only)."""
    if not isinstance(column, str):
        return False
    # all separators (incl. Unicode dashes and brackets) are equivalent
    name = re.sub(r"[\W_]+", "_", column.lower())
    if not _dict_saliva_type_regexes[saliva_type].search(name) or _DERIVED_VALUE_REGEX.search(name):
        return False
    if "%" in column:
        return False
    if any(regex.search(name) for other, regex in _dict_saliva_type_regexes.items() if other != saliva_type):
        return False
    other_compound = _OTHER_COMPOUND_REGEXES.get(saliva_type)
    return other_compound is None or not other_compound.search(name)


def _inference_columns(data: pd.DataFrame, saliva_types: Sequence[str]) -> pd.DataFrame:
    """Columns used to infer patterns for several saliva types.

    If one of them is matched as a whole word, column labels that are not strings are ignored for all of them.
    """
    if not set(saliva_types) & set(_dict_saliva_type_regexes):
        return data
    return data.loc[:, [isinstance(column, str) for column in data.columns]]


def _assert_disjoint_columns(columns: dict[str, pd.DataFrame], inferred: Sequence[str]) -> None:
    """Raise a ``ValueError`` if an inferred column assignment shares a column with another saliva type."""
    for saliva_type in inferred:
        for other, frame in columns.items():
            # pairs of the established saliva types keep their behavior
            if other == saliva_type or not {saliva_type, other} & set(_dict_saliva_type_regexes):
                continue
            shared = columns[saliva_type].columns.intersection(frame.columns)
            if len(shared) > 0:
                raise ValueError(
                    f"Columns {list(shared)} were selected for both '{saliva_type}' and '{other}'. "
                    "Please specify the columns of each saliva type via 'col_pattern'."
                )


# 17-beta before or after (o)estradiol, with any separators
_ESTRADIOL_17_BETA = (
    r"(?i:(?<!\d)17[\W_]*(?:beta|β|ß|ϐ|b)[\W_]*(?=o?estradiol)"
    r"|(?<=estradiol[\W_])17[\W_]*(?:beta|β|ß|ϐ)(?![a-z]))"
)

_ANALYTE_NAMES_WITH_DIGITS = re.compile(
    "({}|{})".format(
        "|".join(
            re.escape(name)
            for name in sorted(
                {name for names in _dict_saliva_type_suggs.values() for name in names if re.search(r"\d", name)},
                key=lambda name: (-len(name), name),
            )
        ),
        _ESTRADIOL_17_BETA,
    )
)
"""Regex matching analyte names that contain digits (e.g., ``il6``); these digits are no sample numbers."""

_NUMBER_GROUP = r"(\d+)"
"""Capture group that matches one number (e.g., a multi-digit sample ID) in a saliva column name."""
