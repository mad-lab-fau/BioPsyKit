"""Module containing several advanced plotting functions."""

import numbers
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from decimal import Decimal
from numbers import Real
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure, SubFigure
from statannotations.Annotator import Annotator

from biopsykit.utils.functions import se

_PVALUE_THRESHOLDS = [[1e-3, "***"], [1e-2, "**"], [0.05, "*"]]


def lineplot(
    data: pd.DataFrame, x: str, y: str, hue: str | None = None, style: str | None = None, **kwargs
) -> tuple[plt.Figure, plt.Axes]:
    """Draw a line plot with error bars with the possibility of several semantic groupings.

    This is an extension to seaborn's lineplot function (:func:`seaborn.lineplot`).
    It offers the same interface, but several improvements:

    * Data points are not only connected as line, but are also drawn with marker.
    * Lines can have an offset along the categorical (x) axis for better visualization
      (seaborn equivalent: ``dodge``, which is only available for :func:`seaborn.pointplot`,
      not for :func:`seaborn.lineplot`).
    * Further plot parameters (axis labels, ticks, etc.) are inferred from the dataframe.

    Equivalent to seaborn, the relationship between ``x`` and ``y`` can be shown for different subsets of the
    data using the ``hue`` and ``style`` parameters. If both parameters are assigned two different grouping variables
    can be represented.

    Error bars are displayed as standard error.

    See the seaborn documentation for further information.


    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        data to plot
    x : str
        column of x axis in ``data``. Missing x values are invalid.
    y : str
        numeric column of y axis in ``data``. For preaggregated data, ``mean`` and ``se`` must be numeric.
        Missing measurement values are allowed. Raw values of object dtype (e.g., finite :class:`~decimal.Decimal`
        or Python numbers) and categorical columns with real, non-boolean numeric categories are converted to float
        and aggregated by their numeric value (not by category code), so the result equals that of float64 input.
        Non-numeric values, complex values and boolean categories raise a ``TypeError``. Infinite or
        float-overflowing values raise a ``ValueError``.
    hue : str, optional
        column name of grouping variable that will produce lines with different colors.
        Can be either categorical or numeric, without missing values. If ``None`` then data will not be grouped.
    style : str, optional
        column name of grouping variable that will produce lines with different dashes and/or marker.
        If ``None`` then lines will not have different styles.
    **kwargs
        Additional parameters to configure the plot. Parameters include:

        * ``x_offset``: offset value to move different groups along the x axis for better visualization.
          Default: 0.05.
        * ``xlabel``: Label for x axis. If not specified it is inferred from the ``x`` column name.
        * ``ylabel``: Label for y axis. If not specified it is inferred from the ``y`` column name.
        * ``xticklabels``: List of labels for ticks of x axis. If not specified ``order`` is taken as tick labels.
          If ``order`` is not specified tick labels are inferred from x values.
        * ``ylim``: y-axis limits.
        * ``order``: list specifying the order of categorical values along the x axis. By default, string categories
          are sorted, categorical data follow their declared order, and numeric x values retain their input order.
          Floating-point categories are matched at the source precision, and tick labels use the requested values.
          Distinct requested levels that collapse at the source precision raise an error.
        * ``hue_order``: list specifying the order of processing and plotting for categorical levels
          of the ``hue`` semantic. Floating-point hue levels are matched at the source precision. Every requested
          level must have observations with a valid x value.
        * ``marker``: string or list of strings to specify marker style.
          If ``marker`` is a string, then marker of each line will have the same style.
          If ``marker`` is a list, then marker of each line will have a different style.
        * ``linestyle``: string or list of strings to specify line style.
          If ``linestyle`` is a string, then each line will have the same style.
          If ``linestyle`` is a list, then each line will have a different style.
        * ``legend_fontsize``: font size of legend.
        * ``legend_loc``: location of legend in Axes.
        * ``ax``: pre-existing axes for the plot. Otherwise, a new figure and axes object is created and returned.
        * ``err_kws``: additional parameters to control the aesthetics of the error bars.
          The ``err_kws`` are passed down to :meth:`matplotlib.axes.Axes.errorbar` or
          :meth:`matplotlib.axes.Axes.fill_between`, depending on ``err_style``. Parameters include:

          * ``capsize``: length of error bar caps in points


    Returns
    -------
    fig : :class:`~matplotlib.figure.Figure`
        figure object
    ax : :class:`~matplotlib.axes.Axes`
        axes object


    See Also
    --------
    :func:`seaborn.lineplot`
        line plot function of Seaborn

    """
    x_offset = kwargs.get("x_offset", 0.01)
    multi_x_offset = kwargs.get("multi_x_offset", 0)
    order = kwargs.pop("order", None)
    marker = kwargs.get("marker")
    linestyle = kwargs.get("linestyle")
    hue_order = kwargs.get("hue_order")
    palette = kwargs.get("palette")
    show_legend = kwargs.get("show_legend", True)
    if style is None:
        style = hue

    data = data.reset_index()
    _validate_lineplot_grouping_keys(data, x, hue)
    x_levels = _get_lineplot_levels(data, x, order)
    _validate_lineplot_measurements(data, y)
    data = _coerce_lineplot_measurements(data, y)

    grouped = dict(tuple(data.groupby(hue, observed=True))) if hue is not None else {y: data}
    if hue_order is not None:
        lookup_order = (
            _normalize_lineplot_order(hue_order, data[hue].dtype, "hue_order") if hue is not None else hue_order
        )
        hue_keys = dict(zip(hue_order, lookup_order, strict=True))
        unobserved = [key for key, lookup in hue_keys.items() if lookup not in grouped]
        if unobserved:
            raise ValueError(f"hue_order contains unobserved levels: {unobserved}.")
        grouped = {key: grouped[lookup] for key, lookup in hue_keys.items()}

    # Align the aggregated groups, including x-order validation, before allocating a figure.
    grouped = {key: _get_df_lineplot(df, x, y, x_levels) for key, df in grouped.items()}
    fig, ax = _plot_get_fig_ax(**kwargs)

    kwargs.setdefault("ax", ax)
    kwargs.setdefault("err_kws", {"capsize": 5})

    marker, linestyle = _get_styles(data, style, hue, marker, linestyle)

    # generate x axis
    x_vals = np.asarray(x_levels)
    if all(isinstance(value, str) for value in x_levels):
        x_vals = np.arange(len(x_levels))
    span = x_vals[-1] - x_vals[0]
    x_offset = span * x_offset

    # iterate through groups
    for i, (key, m_se) in enumerate(grouped.items()):
        err_kws = kwargs.get("err_kws", {})
        m = marker[i] if marker is not None else None
        ls = linestyle[i] if linestyle is not None else "-"
        c = palette[i] if palette is not None else None

        ax.errorbar(
            x=x_vals + multi_x_offset * span + x_offset * i,
            y=m_se["mean"].to_numpy(dtype=float, na_value=np.nan),
            yerr=m_se["se"].to_numpy(dtype=float, na_value=np.nan),
            marker=m,
            linestyle=ls,
            color=c,
            label=key,
            **err_kws,
        )

    _lineplot_style_axis(x, y, x_vals, x_levels, **kwargs)

    if show_legend:
        _set_legend_errorbar(**kwargs)

    if kwargs.pop("tight_layout", True):
        fig.tight_layout()
    return fig, ax


def _validate_lineplot_grouping_keys(data: pd.DataFrame, x: str, hue: str | None) -> None:
    for role, column in (("x", x), ("hue", hue)):
        if column is None:
            continue
        missing_count = data[column].isna().sum()
        if missing_count:
            rows = "row has" if missing_count == 1 else "rows have"
            raise ValueError(
                f"lineplot: {missing_count} {rows} a missing value in '{column}'; {role} values must not be missing."
            )


def _get_lineplot_levels(data: pd.DataFrame, x: str, order: Sequence | None) -> list:
    if order is not None:
        levels = pd.Index(order).dropna().tolist()
    elif (
        isinstance(data[x].dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(data[x].dtype)
        or pd.api.types.is_string_dtype(data[x].dtype)
    ):
        levels = data.groupby(x, observed=True).size().index.tolist()
    else:
        levels = list(data[x].unique())
    if data.empty or not levels:
        raise ValueError(f"No x categories to plot for '{x}'.")
    return levels


def _validate_lineplot_measurements(data: pd.DataFrame, y: str) -> None:
    columns = ["mean", "se"] if {"mean", "se"}.issubset(data.columns) else [y]
    for column in columns:
        dtype = data[column].dtype
        if isinstance(dtype, pd.CategoricalDtype):
            dtype = dtype.categories.dtype
        if (
            pd.api.types.is_datetime64_any_dtype(dtype)
            or pd.api.types.is_timedelta64_dtype(dtype)
            or isinstance(dtype, pd.PeriodDtype)
        ):
            raise TypeError(f"lineplot requires numeric measurement values; '{column}' has temporal dtype {dtype}.")


def _shorten_repr(value: Any, max_length: int = 24) -> str:
    text = str(value)
    return text if len(text) <= max_length else f"{text[:max_length]}... ({len(text)} characters)"


def _lineplot_value_to_float(value: Any, column: str, *, allow_bool: bool = True) -> float:
    """Convert one raw measurement of an object column to float; missing values become NaN."""
    if value is None or value is pd.NA or value is pd.NaT:
        return np.nan
    if isinstance(value, Decimal):
        if value.is_nan():
            return np.nan
        if value.is_infinite():
            raise ValueError(f"lineplot: '{column}' contains an infinite value ({value}); values must be finite.")
        result = float(value)
        if not np.isfinite(result):
            raise ValueError(
                f"lineplot: '{column}' contains the value {_shorten_repr(value)}, which is too large for a float."
            )
        return result
    is_bool = isinstance(value, (bool, np.bool_))
    if isinstance(value, (Real, np.bool_)) and not isinstance(value, (str, bytes)) and (allow_bool or not is_bool):
        try:
            return float(value)
        except OverflowError:
            raise ValueError(
                f"lineplot: '{column}' contains the value {_shorten_repr(value)}, which is too large for a float."
            ) from None
    raise TypeError(
        f"lineplot requires numeric measurement values; '{column}' contains a value of type "
        f"{type(value).__name__} ({value!r})."
    )


def _coerce_lineplot_measurements(data: pd.DataFrame, y: str) -> pd.DataFrame:
    """Convert raw object and categorical ``y`` values to float by value (never by category code).

    Preaggregated data and columns with a numeric dtype are returned unchanged. The input is never modified.
    """
    if {"mean", "se"}.issubset(data.columns):
        return data
    dtype = data[y].dtype
    is_categorical = isinstance(dtype, pd.CategoricalDtype)
    if not is_categorical and not pd.api.types.is_object_dtype(dtype):
        return data
    values = data[y]
    if is_categorical:
        # Categories are converted once; the codes are only used to look them up, never as measurement values.
        categories = pd.Series(dtype.categories)
        if pd.api.types.is_object_dtype(categories.dtype):
            converted = np.array(
                [_lineplot_value_to_float(value, y, allow_bool=False) for value in categories], dtype=float
            )
        elif pd.api.types.is_numeric_dtype(categories.dtype) and not (
            pd.api.types.is_complex_dtype(categories.dtype) or pd.api.types.is_bool_dtype(categories.dtype)
        ):
            converted = categories.to_numpy(dtype=float, na_value=np.nan)
        else:
            raise TypeError(
                f"lineplot requires numeric measurement values; '{y}' is categorical with "
                f"{categories.dtype} categories."
            )
        # Code -1 (missing value) selects the appended NaN.
        result = np.append(converted, np.nan)[values.cat.codes.to_numpy()]
    else:
        result = np.array([_lineplot_value_to_float(value, y) for value in values], dtype=float)
    data = data.copy()
    data[y] = pd.Series(result, index=data.index, dtype=float)
    return data


def _normalize_lineplot_order(order: Sequence | pd.Index, source_dtype: Any, order_name: str) -> Sequence | pd.Index:
    if isinstance(source_dtype, pd.CategoricalDtype):
        source_dtype = source_dtype.categories.dtype
    if pd.api.types.is_float_dtype(source_dtype):
        lookup_order = pd.Index(order)
        if pd.api.types.is_numeric_dtype(lookup_order.dtype):
            normalized = lookup_order.astype(source_dtype)
            if normalized.nunique(dropna=False) < lookup_order.nunique(dropna=False):
                raise ValueError(
                    f"{order_name} contains distinct levels that collapse at source precision {source_dtype}."
                )
            return normalized
    return order


def _lineplot_style_axis(x: str, y: str, x_vals: np.ndarray, order: Sequence, ax: plt.Axes, **kwargs):
    xlabel = kwargs.get("xlabel", x)
    ylabel = kwargs.get("ylabel", y)
    ylim = kwargs.get("ylim")

    xticklabels = kwargs.get("xticklabels", order)

    ax.set_xticks(x_vals)
    ax.set_xticklabels(xticklabels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim(ylim)


def stacked_barchart(data: pd.DataFrame, **kwargs) -> tuple[plt.Figure, plt.Axes]:
    """Draw a stacked bar chart.

    A stacked bar chart has multiple bar charts along a categorical axis (``x`` axis) where values are
    stacked along the value axis (``y`` axis). The categorical axis corresponds to the columns in the dataframe
    whereas the value axis corresponds to the rows.

    This is an extension to the already existing function provided by pandas
    (``pandas.DataFrame.plot(kind='bar', stacked=True)``).


    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        data to plot
    **kwargs
        Additional parameters to plotting function. For example, this can be:

        * ``order``: order of items along the categorical axis.
        * ``ylabel``: label of y axis.
        * ``ax``: pre-existing axes for the plot. Otherwise, a new figure and axes object is created and returned.


    Returns
    -------
    fig : :class:`~matplotlib.figure.Figure`
        figure object
    ax : :class:`~matplotlib.axes.Axes`
        axes object


    See Also
    --------
    :func:`~biopsykit.utils.dataframe_handling.stack_groups_percent`
        function to rearrange dataframe to be plotted as stacked bar chart

    """
    ax: plt.Axes = kwargs.get("ax")
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()

    ylabel = kwargs.get("ylabel")
    order = kwargs.get("order")
    if order:
        data = data.reindex(order)

    ax = data.plot(kind="bar", stacked=True, ax=ax, rot=0)
    ax.legend().set_title(None)
    if ylabel:
        ax.set_ylabel(ylabel)

    if kwargs.pop("tight_layout", True):
        fig.tight_layout()
    return fig, ax


def feature_boxplot(
    data: pd.DataFrame,
    x: str | None = None,
    y: str | None = None,
    order: Sequence[str] | None = None,
    hue: str | None = None,
    hue_order: Sequence[str] | None = None,
    stats_kwargs: dict[str, Any] | None = None,
    **kwargs,
) -> tuple[plt.Figure, plt.Axes]:
    """Draw boxplot with significance brackets.

    This is a wrapper of seaborn's boxplot function (:func:`~seaborn.boxplot`) that allows to add significance
    brackets that indicate statistical significance.


    Statistical annotations are plotted using ``statannot`` (https://github.com/webermarcolivier/statannot).
    The plot uses existing statistical results: statistical tests are not computed inside the plot.
    To plot significance brackets a list of box pairs where annotations should be added and the p values of these
    box pairs are required.
    If :class:`~biopsykit.stats.StatsPipeline` was used for statistical analysis the list of box pairs and p values
    can be generated using :func:`~biopsykit.stats.StatsPipeline.sig_brackets` and passed in the ``stats_kws``
    parameter. Otherwise, see the ``statannot`` documentation  for a tutorial on how to specify significance brackets.

    .. note::
        The input data is assumed to be in long-format.


    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        data to plot
    x : str
        column of x axis in ``data``
    y : str
        column of y axis in ``data``
    order : list str, optional
        order to plot the categorical levels along the x axis.
    hue : str, optional
        column name of grouping variable. Default: ``None``
    hue_order : list of str, optional
        order to plot the grouping variable specified by ``hue``
    stats_kwargs : dict, optional
        dictionary with arguments for significance brackets.

        If annotations should be added, the following parameters are required:

        * ``box_pairs``: list of box pairs that should be annotated
        * ``pvalues``: list of p values corresponding to ``box_pairs``. Each p value must be defined (a number
          between 0 and 1); NaN or ``None`` raises a ``ValueError`` because a hidden bracket could not be told apart
          from a non-significant result.

        Computing statistical tests inside the plot is not supported: passing ``test`` (or
        ``perform_stat_test=True``) together with ``box_pairs`` raises a ``ValueError``.

        The following parameters are optional:

        * ``pvalue_thresholds``: list of p value thresholds for statistical annotations. The default annotation is:
          '*': 0.01 <= p < 0.05, '**': 0.001 <= p < 0.01, `'***'`: p < 0.001
          (:math:`[[1e-3, "***"], [1e-2, "**"], [0.05, "*"]]`)

    **kwargs
        additional arguments that are passed down to :func:`~seaborn.boxplot`, for example:

        * ``ylabel``: label of y axis
        * ``ax``: pre-existing axes for the plot. Otherwise, a new figure and axes object is created and returned.


    Returns
    -------
    fig : :class:`~matplotlib.figure.Figure`
        figure object
    ax : :class:`~matplotlib.axes.Axes`
        axes object. A pre-existing axes passed via ``ax`` is returned by identity.

    Raises
    ------
    ValueError
        if the box pairs (e.g., unavailable categories) or p-values (missing, not matching the box pairs, or not
        between 0 and 1) in ``stats_kwargs`` are invalid, if a statistical test is requested, or if there are no
        non-missing values to plot. All settings are validated before a figure is created or a pre-existing axes is
        modified.


    See Also
    --------
    :func:`~seaborn.boxplot`
        seaborn function to create boxplots
    :class:`~biopsykit.stats.StatsPipeline`
        class to create statistical analysis pipelines

    """
    stats_kwargs = deepcopy(stats_kwargs) if stats_kwargs is not None else {}

    ylabel = kwargs.pop("ylabel", None)
    xticklabels = kwargs.pop("xticklabels", None)
    show_legend = kwargs.pop("show_legend", True)
    legend_fontsize = kwargs.pop("legend_fontsize", None)
    legend_loc = kwargs.pop("legend_loc", "upper right")
    legend_orientation = kwargs.pop("legend_orientation", "vertical")
    legend_title = kwargs.pop("legend_title", None)
    alpha = kwargs.pop("alpha", 1.0)
    kwargs.setdefault("saturation", 1.0)
    rect = kwargs.pop("rect", (0, 0, 0.825, 1.0) if legend_orientation == "vertical" else (0, 0, 1, 0.925))

    # validate everything that can fail before a figure is created or an existing axes is modified
    stats_kwargs = _feature_boxplot_validate_stats_kwargs(data, x, y, order, hue, hue_order, stats_kwargs)
    box_pairs = stats_kwargs.get("pairs", {})

    palette = _sanitize_palette(data, kwargs.pop("palette", None), hue)
    if palette is not None:
        kwargs["palette"] = palette

    fig_given = kwargs.get("ax") is not None
    fig, ax = _plot_get_fig_ax(**kwargs)
    kwargs.update({"ax": ax})
    with _close_new_figure_on_error(fig, given=fig_given):
        sns.boxplot(data=data.reset_index(), x=x, y=y, order=order, hue=hue, hue_order=hue_order, **kwargs)

        for patch in ax.patches:
            r, g, b, _ = patch.get_facecolor()
            patch.set_facecolor((r, g, b, alpha))

        if len(box_pairs) > 0:
            _boxplot_annotate(ax, data.reset_index(), x, y, order, hue, hue_order, stats_kwargs)

    if ylabel is not None:
        ax.set_ylabel(ylabel)

    if xticklabels is not None:
        ax.set_xticks(np.arange(len(xticklabels)))
        ax.set_xticklabels(xticklabels)

    if show_legend:
        if hue is not None and ax.legend_ is not None:
            ax.legend().remove()

        handles, labels = ax.get_legend_handles_labels()
        _feature_boxplot_add_legend(
            fig,
            hue,
            handles,
            labels,
            rect=rect,
            legend_loc=legend_loc,
            legend_fontsize=legend_fontsize,
            legend_orientation=legend_orientation,
            legend_title=legend_title,
        )
    elif kwargs.pop("tight_layout", True):
        fig.tight_layout()
    return fig, ax


def _feature_boxplot_sanitize_stats_kwargs(stats_kwargs: dict[str, Any]) -> dict[str, Any]:
    pairs = stats_kwargs.get("pairs", stats_kwargs.get("box_pairs"))
    stats_kwargs["pairs"] = pairs if pairs is not None else {}
    stats_kwargs.setdefault("pvalue_thresholds", _PVALUE_THRESHOLDS)
    return stats_kwargs


def _feature_boxplot_validate_stats_kwargs(
    data: pd.DataFrame,
    x: str | None,
    y: str | None,
    order: Sequence[str] | None,
    hue: str | None,
    hue_order: Sequence[str] | None,
    stats_kwargs: dict[str, Any],
) -> dict[str, Any]:
    stats_kwargs = _feature_boxplot_sanitize_stats_kwargs(stats_kwargs)
    box_pairs = stats_kwargs["pairs"]
    _boxplot_validate_stats(box_pairs, stats_kwargs, "stats_kwargs")
    if len(box_pairs) == 0:
        stats_kwargs = {}
    else:
        stats_kwargs["perform_stat_test"] = False
        stats_kwargs["comparisons_correction"] = stats_kwargs.get("comparisons_correction")
        stats_kwargs["test"] = None
    _boxplot_dry_run(data.reset_index(), x, y, order, hue, hue_order, stats_kwargs)
    return stats_kwargs


def multi_feature_boxplot(  # pylint:disable=too-many-branches
    data: pd.DataFrame,
    x: str,
    y: str,
    features: Sequence[str] | dict[str, str | Sequence[str]],
    group: str,
    order: Sequence[str] | None = None,
    hue: str | None = None,
    hue_order: Sequence[str] | None = None,
    stats_kwargs: dict | None = None,
    **kwargs,
) -> tuple[plt.Figure, list[plt.Axes]]:
    """Draw multiple features as boxplots with significance brackets.

    For each feature, a new subplot will be created. Similarly to `feature_boxplot` subplots can be annotated
    with statistical significance brackets (can be specified via ``stats_kwargs`` parameter). For further information,
    see the :func:`~biopsykit.plotting.feature_boxplot` documentation.

    .. note::
        The input data is assumed to be in *long*-format.


    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        data to plot
    x : str
        column of x-axis in ``data``
    y : str
        column of y-axis in ``data``
    features : list of str or dict of str
        features to plot. If ``features`` is a list, each entry must correspond to one feature category in the
        index level specified by ``group``. A separate subplot will be created for each feature.
        If similar features (i.e., different `slope` or `AUC` parameters) should be combined into one subplot,
        ``features`` can be provided as dictionary.
        Then, the dict keys specify the feature category (a separate subplot will be created for each category)
        and the dict values specify the feature (or list of features) that are combined into the subplots.
    group : str
        name of index level with feature names. Corresponds to the subplots that are created.
    order : list of str, optional
        order to plot the categorical levels along the x axis
    hue : str, optional
        column name of grouping variable. Default: ``None``
    hue_order : list of str, optional
        order to plot the grouping variable specified by ``hue``
    stats_kwargs : dict, optional
        nested dictionary with arguments for significance brackets. The behavior and expected parameters are similar
        to the ``stats_kwargs`` parameter in :func:`~biopsykit.plotting.feature_boxplot`. However, the ``box_pairs``
        and ``pvalues`` arguments are expected not to be lists, but dictionaries with keys corresponding to the list
        entries (or the dict keys) in ``features`` and box pair / p-value lists are the dict values. A string key
        refers to exactly the feature with that name (no substring matching) and box pairs and p values are aligned
        by the same key. A tuple (or other non-string) key refers to all features it contains. Keys of features that
        are not plotted are ignored.
    **kwargs
        additional arguments that are passed down to :func:`~seaborn.boxplot`. For example:

        * ``order``: specifies x-axis order for subplots. Can be a list if order is the same for all subplots or a
          dict if order should be individual for subplots
        * ``xticklabels``: dictionary to set tick labels of x-axis in subplots. Keys correspond to the list entries
          (or the dict keys) in ``features``. Default: ``None``
        * ``ylabels``: dictionary to set y-axis labels in subplots. Keys correspond to the list entries
          (or the dict keys) in ``features``. Default: ``None``
        * ``axs``: list of pre-existing axes for the plot (exactly one per feature, all in the same figure).
          Otherwise, a new figure and axes object is created and returned.


    Returns
    -------
    fig : :class:`~matplotlib.figure.Figure`
        figure object
    axs : list of :class:`~matplotlib.axes.Axes`
        list of subplot axes objects. Pre-existing axes passed via ``axs`` are returned by identity.

    Raises
    ------
    ValueError
        if the number of ``axs`` does not match the number of features, ``axs`` contains an axes more than once, axes
        of different figures or of a subfigure, a feature has no non-missing values to plot or lacks an entry in
        ``order``, or the box pairs or p-values (see :func:`~biopsykit.plotting.feature_boxplot`) of any feature
        are invalid. Everything is validated before a
        figure is created or a pre-existing axes is modified.


    See Also
    --------
    :func:`~seaborn.boxplot`
        seaborn function to create boxplots
    :class:`~biopsykit.plotting.feature_boxplot`
        plot single feature boxplot
    :class:`~biopsykit.stats.StatsPipeline`
        class to create statistical analysis pipelines and get parameter for plotting significance brackets

    """
    xlabels = kwargs.pop("xlabels", {})
    ylabels = kwargs.pop("ylabels", {})
    xticklabels = kwargs.pop("xticklabels", {})
    show_legend = kwargs.pop("show_legend", True)
    legend_fontsize = kwargs.pop("legend_fontsize", None)
    legend_title = kwargs.pop("legend_title", None)
    legend_loc = kwargs.pop("legend_loc", "upper right")
    legend_orientation = kwargs.pop("legend_orientation", "vertical")
    alpha = kwargs.pop("alpha", 1.0)
    kwargs.setdefault("saturation", 1.0)
    rect = kwargs.pop("rect", (0, 0, 0.825, 1.0) if legend_orientation == "vertical" else (0, 0, 1, 0.925))
    tight_layout = kwargs.pop("tight_layout", True)

    if isinstance(features, list):
        features = {f: [f] if isinstance(f, str) else f for f in features}
    if len(features) == 0:
        raise ValueError("'features' must contain at least one feature!")

    axs: list[plt.Axes] = kwargs.pop("axs", kwargs.pop("ax", None))
    _plot_validate_ax_list(features, axs)

    stats_kwargs = deepcopy(stats_kwargs) if stats_kwargs is not None else {}

    dict_box_pairs = stats_kwargs.pop("pairs", stats_kwargs.pop("box_pairs", None))
    dict_pvals = stats_kwargs.pop("pvalues", None)

    handles = None
    labels = None
    palette = kwargs.pop("palette", None)

    if hue is None:
        hue = x

    # validate all features, orders and statistics before a figure is created or an existing axes is modified
    plans = _multi_feature_boxplot_get_plans(
        data, x, y, features, group, order, hue, hue_order, stats_kwargs, dict_box_pairs, dict_pvals
    )

    ax_given = axs is not None
    fig, axs = _plot_get_fig_ax_list(features, axs, **kwargs)
    with _close_new_figure_on_error(fig, given=ax_given):
        for ax, key in zip(np.ravel(axs), features, strict=True):
            data_plot, order_list, feature_stats = plans[key]
            palette_hue = _sanitize_palette(data_plot, palette, hue)
            sns.boxplot(
                data=data_plot.reset_index(),
                x=x,
                y=y,
                order=order_list,
                hue=hue,
                legend=True,
                hue_order=hue_order,
                palette=palette_hue,
                ax=ax,
                **kwargs,
            )

            for patch in ax.patches:
                r, g, b, _ = patch.get_facecolor()
                patch.set_facecolor((r, g, b, alpha))

            if len(feature_stats.get("pairs", [])) > 0:
                _boxplot_annotate(ax, data_plot.reset_index(), x, y, order_list, hue, hue_order, feature_stats)

            ax.set_ylabel(ylabels.get(key, ax.get_ylabel()))
            _style_xaxis_multi_feature_boxplot(ax, xlabels, xticklabels, key)

            handles, labels = ax.get_legend_handles_labels()
            ax.legend().remove()

    if show_legend:
        _multi_feature_boxplot_add_legend(
            fig,
            hue,
            handles,
            labels,
            rect=rect,
            legend_loc=legend_loc,
            legend_fontsize=legend_fontsize,
            legend_orientation=legend_orientation,
            legend_title=legend_title,
        )
    if tight_layout:
        fig.tight_layout(rect=rect)
    return fig, axs


def _multi_feature_boxplot_get_plans(
    data: pd.DataFrame,
    x: str,
    y: str,
    features: dict[str, str | Sequence[str]],
    group: str,
    order: dict[str, Sequence[str]] | Sequence[str] | None,
    hue: str,
    hue_order: Sequence[str] | None,
    stats_kwargs: dict[str, Any],
    dict_box_pairs: dict[str, Sequence[str]] | None,
    dict_pvals: dict[str, Sequence[float]] | None,
) -> dict[str, tuple[pd.DataFrame, Sequence[str] | None, dict[str, Any]]]:
    plans = {}
    for key, reindex_keys in features.items():
        if isinstance(reindex_keys, str):
            reindex_keys = [reindex_keys]  # noqa: PLW2901
        data_plot = data.reindex(reindex_keys, level=group)
        if data_plot.empty:
            raise ValueError(f"Empty dataframe for '{key}'!")
        order_list = _multi_feature_boxplot_get_order(order, key)
        feature_stats = _multi_feature_boxplot_get_stats_kwargs(stats_kwargs, key, dict_box_pairs, dict_pvals)
        _boxplot_dry_run(
            data_plot.reset_index(), x, y, order_list, hue, hue_order, feature_stats, context=f" for '{key}'"
        )
        plans[key] = (data_plot, order_list, feature_stats)
    return plans


def _multi_feature_boxplot_get_order(order: dict[str, Sequence[str]] | Sequence[str], key: str):
    if isinstance(order, dict):
        if key not in order:
            raise ValueError(f"'order' does not contain an entry for feature '{key}'!")
        return order[key]
    return order


def feature_pairplot(
    data: pd.DataFrame, abbreviate_names: bool | None = True, **kwargs
) -> sns.PairGrid | tuple[sns.PairGrid, pd.DataFrame]:
    """Plot feature pairs of a dataset.

    This function provides a convenient interface to the :func:`~seaborn.pairplot` class, with several additional
    features, such as showing abbreviated feature names in the plot with a description below the plot.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        DataFrame with feature data to plot. Data is expected to be in wide format.
    abbreviate_names : bool, optional
        if ``True``, feature names are abbreviated in the plot and a description is shown below the plot.
    **kwargs
        additional keyword arguments are passed down to :func:`~seaborn.pairplot`

    Returns
    -------
    :class:`~seaborn.FacetGrid`
        :class:`~seaborn.FacetGrid` object with the pairplot in it.

    See Also
    --------
    :class:`~seaborn.pairplot`
        seaborn class to create pairplots

    """
    if abbreviate_names:
        data = data.copy()
        feature_names = list(data.columns)
        # assign numbers to column names
        data.columns = range(len(data.columns))
        data.columns = data.columns.astype(str)
        data = data.add_prefix("feature #")

        # dataframe with assignment of column names to numbers
        feature_names_df = pd.DataFrame(feature_names, columns=["feature_name"])
        feature_names_df.index.name = "feature_id"
        return sns.pairplot(data=data.reset_index(), **kwargs), feature_names_df

    return sns.pairplot(data=data.reset_index(), **kwargs)


def _sanitize_palette(data: pd.DataFrame, palette: str | Sequence[str] | None, hue: str) -> str | Sequence[str] | None:
    if isinstance(palette, str):
        return palette
    if palette is not None and hue is not None:
        palette = palette[: len(data.reset_index()[hue].unique())]
    return palette


def _get_df_lineplot(data: pd.DataFrame, x: str, y: str, order: Sequence) -> pd.DataFrame:
    if "mean" in data.columns and "se" in data.columns:
        m_se = data.set_index(x)[["mean", "se"]]
    else:
        # Each call already receives one hue group; reindexing one x index also inserts missing categories.
        m_se = data.groupby(x, observed=True)[y].agg(["mean", se])
    if order is not None:
        # Match the stored floating precision while leaving the display coordinates and labels intact.
        lookup_order = _normalize_lineplot_order(pd.Index(order), m_se.index.dtype, "order")
        m_se = m_se.reindex(lookup_order)
    return m_se


def _set_legend_errorbar(**kwargs):
    legend_fontsize = kwargs.get("legend_fontsize", "small")
    legend_loc = kwargs.get("legend_loc", "upper left")
    legend_title = kwargs.get("legend_title")
    ax = kwargs.get("ax")

    # get handles
    handles, labels = ax.get_legend_handles_labels()
    # remove the errorbars
    handles = [h[0] for h in handles]
    # use them in the legend
    ax.legend(handles, labels, numpoints=1, loc=legend_loc, title=legend_title, fontsize=legend_fontsize)


def _get_styles(
    data: pd.DataFrame,
    style: str,
    hue: str,
    marker: str | Sequence[str] | None = None,
    linestyle: str | Sequence[str] | None = None,
) -> tuple[Sequence[str], Sequence[str]]:
    num_cats = None
    if style is None:
        if all(v is not None for v in [hue, marker, linestyle]):
            num_cats = len(data[hue].unique())
            marker, linestyle = _get_marker_linestyle(marker, linestyle, num_cats)
        else:
            marker, linestyle = _get_marker_linestyle(marker, linestyle, 1)
    else:
        num_cats = len(data[style].unique())
        marker, linestyle = _get_marker_linestyle_style(marker, linestyle, num_cats)

    _get_styles_assert_styles(marker, linestyle, num_cats)

    return marker, linestyle


def _get_marker_linestyle(
    marker: str | Sequence[str], linestyle: str | Sequence[str], num_cats: int
) -> tuple[Sequence[str], Sequence[str]]:
    if isinstance(marker, str):
        marker = [marker] * num_cats
    if isinstance(linestyle, str):
        linestyle = [linestyle] * num_cats
    return marker, linestyle


def _get_marker_linestyle_style(
    marker: str | Sequence[str], linestyle: str | Sequence[str], num_cats: int
) -> tuple[Sequence[str], Sequence[str]]:
    if marker is None:
        marker = "o"
    if linestyle is None:
        linestyle = "-"
    return _get_marker_linestyle(marker, linestyle, num_cats)


def _get_styles_assert_styles(marker: Sequence[str], linestyle: Sequence[str], num_cats: int):
    if num_cats is not None:
        if len(marker) != num_cats:
            raise ValueError("If a list of 'marker' is provided it must match the number of 'style' categories!")
        if len(linestyle) != num_cats:
            raise ValueError("If a list of 'linestyle' is provided it must match the number of 'style' categories!")


def _multi_feature_key_matches(group_key: Any, key: str) -> bool:
    """Check if a key of the ``pairs``/``pvalues`` dicts refers to the plotted feature ``key``.

    A string refers to exactly one feature (no substring matching). A non-string key (e.g., a tuple) groups several
    features and refers to ``key`` if it contains it.
    """
    if isinstance(group_key, str):
        return group_key == key
    try:
        return key in group_key
    except TypeError:
        return group_key == key


def _is_empty_list(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == 0


def _multi_feature_boxplot_get_stats_kwargs(
    stats_kwargs: dict[str, Any],
    key: str,
    dict_box_pairs: dict[str, Sequence[str]] | None = None,
    dict_pvals: dict[str, Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Build the (validated) statistics arguments of one feature without modifying ``stats_kwargs``.

    Box pairs and p-values are aligned by the (identical) dict keys they are stored under, so the result does not
    depend on the order of the dicts. Keys that do not refer to ``key`` are ignored.
    """
    name = f"stats_kwargs for '{key}'"
    # StatsPipeline.sig_brackets() returns empty lists instead of dicts if there are no significance brackets
    dict_box_pairs = {} if _is_empty_list(dict_box_pairs) else dict_box_pairs
    dict_pvals = {} if _is_empty_list(dict_pvals) else dict_pvals
    for arg, value in [("pairs", dict_box_pairs), ("pvalues", dict_pvals)]:
        if value is not None and not isinstance(value, dict):
            raise ValueError(f"'{arg}' in stats_kwargs must be a dict with one entry per feature, got {value!r}!")
    feature_stats = dict(stats_kwargs)

    pairs: list = []
    pvals: list | None = None if dict_pvals is None else []
    pair_keys = [k for k in (dict_box_pairs or {}) if _multi_feature_key_matches(k, key)]
    for k in pair_keys:
        key_pairs = dict_box_pairs[k]
        _boxplot_validate_pairs(key_pairs, f"{name} (key {k!r})")
        if dict_pvals is not None:
            if k not in dict_pvals:
                raise ValueError(f"'pvalues' in {name} has no entry for the box pairs stored under key {k!r}!")
            _boxplot_validate_pvalues(key_pairs, dict_pvals[k], f"{name} (key {k!r})")
            pvals.extend(list(dict_pvals[k]))
        pairs.extend(list(key_pairs))
    for k in dict_pvals or {}:
        if k not in pair_keys and _multi_feature_key_matches(k, key):
            _boxplot_validate_pvalues([], dict_pvals[k], f"{name} (key {k!r})")

    feature_stats["pairs"] = pairs
    if pvals is not None:
        feature_stats["pvalues"] = pvals
    feature_stats["pvalue_thresholds"] = _PVALUE_THRESHOLDS
    _boxplot_validate_stats(pairs, feature_stats, name)
    if len(pairs) > 0:
        feature_stats["perform_stat_test"] = False
        feature_stats["comparisons_correction"] = feature_stats.get("comparisons_correction")
        feature_stats["test"] = None
    return feature_stats


@contextmanager
def _close_new_figure_on_error(fig: plt.Figure, given: bool) -> Iterator[None]:
    """Close a figure that was created by the plot function if drawing fails (caller figures are kept)."""
    try:
        yield
    except Exception:
        if not given:
            plt.close(fig)
        raise


def _boxplot_validate_stats(pairs: Any, stats: dict[str, Any], name: str) -> None:
    """Check box pairs and the supplied p-values (categories are checked by the dry run).

    Annotations require a defined p-value for each box pair. Computing statistical tests inside the plot is not
    supported.
    """
    _boxplot_validate_pairs(pairs, name)
    pvalues = stats.get("pvalues")
    if len(pairs) > 0:
        if stats.get("test") is not None or stats.get("perform_stat_test") is True:
            raise ValueError(
                f"Computing statistical tests inside the plot is not supported ('test' or 'perform_stat_test' in "
                f"{name}). Pass the p-values of each box pair via 'pvalues', e.g., from StatsPipeline.sig_brackets()!"
            )
        if pvalues is None:
            raise ValueError(f"'pvalues' are required in {name} to annotate the {len(pairs)} box pair(s)!")
    if pvalues is not None:
        _boxplot_validate_pvalues(pairs, pvalues, name)


def _boxplot_validate_pairs(pairs: Any, name: str) -> None:
    if isinstance(pairs, (str, bytes)) or not hasattr(pairs, "__len__"):
        raise ValueError(f"'pairs' in {name} must be a list of box pairs, got {pairs!r}!")
    for pair in pairs:
        if isinstance(pair, (str, bytes)) or not hasattr(pair, "__len__") or len(pair) != 2:
            raise ValueError(f"Each box pair in {name} must consist of exactly two boxes, got {pair!r}!")


def _boxplot_validate_pvalues(pairs: Any, pvalues: Any, name: str) -> None:
    pvals = _boxplot_pvalues_to_array(pvalues, name)
    if len(pvals) != len(pairs):
        raise ValueError(
            f"Number of 'pvalues' ({len(pvals)}) does not match the number of box pairs ({len(pairs)}) in {name}!"
        )
    missing = np.flatnonzero(np.isnan(pvals))
    if len(missing) > 0:
        raise ValueError(
            f"Missing (NaN or None) 'pvalues' in {name} for box pair(s) {[list(pairs)[i] for i in missing]}! "
            "Remove these pairs or provide their p-values."
        )
    if np.isinf(pvals).any() or ((pvals < 0) | (pvals > 1)).any():
        raise ValueError(f"'pvalues' in {name} must be between 0 and 1, got {pvals.tolist()}!")


def _boxplot_pvalues_to_array(pvalues: Any, name: str) -> np.ndarray:
    """Convert p-values to a float array, None and pd.NA become NaN, non-numbers raise."""
    try:
        values = np.asarray(pvalues, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'pvalues' in {name} must be a list of numbers, got {pvalues!r}!") from exc
    if values.ndim != 1:
        raise ValueError(f"'pvalues' in {name} must be a one-dimensional list of numbers, got {pvalues!r}!")
    result = np.empty(len(values), dtype=float)
    for i, val in enumerate(values):
        if val is None or val is pd.NA:
            result[i] = np.nan
        elif isinstance(val, (numbers.Real, np.number)) and not isinstance(val, (bool, np.bool_)):
            result[i] = float(val)
        else:
            raise ValueError(f"'pvalues' in {name} must be a list of numbers, got {pvalues!r}!")
    return result


def _boxplot_annotate(
    ax: plt.Axes,
    data: pd.DataFrame,
    x: str,
    y: str,
    order: Sequence[str],
    hue: str,
    hue_order: Sequence[str],
    stats_kwargs: dict[str, Any],
):
    annotator = Annotator(data=data, ax=ax, x=x, y=y, order=order, hue=hue, hue_order=hue_order, **stats_kwargs)
    annotator.configure(hide_non_significant=True, pvalue_thresholds=stats_kwargs.get("pvalue_thresholds"))
    annotator.set_pvalues(stats_kwargs.get("pvalues"))
    annotator.annotate()


def _boxplot_dry_run(
    data: pd.DataFrame,
    x: str,
    y: str,
    order: Sequence[str],
    hue: str,
    hue_order: Sequence[str],
    stats_kwargs: dict[str, Any],
    context: str = "",
):
    """Draw the boxplot and its annotations on a scratch figure to detect problems before drawing for real.

    The scratch figure is not registered in pyplot and does not touch any figure or axes of the caller.
    """
    if y is not None and data[y].notna().sum() == 0:
        raise ValueError(f"No non-missing '{y}' values{context}, nothing to plot!")
    fig = Figure()
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    sns.boxplot(data=data, x=x, y=y, order=order, hue=hue, hue_order=hue_order, ax=ax)
    if len(stats_kwargs.get("pairs", [])) == 0:
        return
    # statannotations calls plt.gcf(), which creates a pyplot figure if none exists: close it again
    open_figures = set(plt.get_fignums())
    try:
        _boxplot_annotate(ax, data, x, y, order, hue, hue_order, {**stats_kwargs, "verbose": 0})
    except Exception as exc:
        raise ValueError(f"Invalid statistical annotation settings{context}: {exc}") from exc
    finally:
        for num in set(plt.get_fignums()) - open_figures:
            plt.close(num)


def _feature_boxplot_add_legend(fig: plt.Figure, hue: str, handles: Sequence, labels: Sequence, **kwargs):
    legend_fontsize = kwargs.get("legend_fontsize")
    legend_loc = kwargs.get("legend_loc")
    legend_orientation = kwargs.get("legend_orientation")
    legend_title = kwargs.get("legend_title")
    rect = kwargs.get("rect")
    tight_layout = kwargs.get("tight_layout")

    if hue is not None:
        ncol = len(handles) if legend_orientation == "horizontal" else 1
        fig.legend(handles, labels, loc=legend_loc, fontsize=legend_fontsize, title=legend_title, ncol=ncol)
    if tight_layout:
        fig.tight_layout(pad=0.5, rect=rect)


def _multi_feature_boxplot_add_legend(fig: plt.Figure, hue: str, handles: Sequence, labels: Sequence, **kwargs):
    legend_fontsize = kwargs.get("legend_fontsize")
    legend_loc = kwargs.get("legend_loc")
    legend_orientation = kwargs.get("legend_orientation")
    legend_title = kwargs.get("legend_title")
    rect = kwargs.get("rect")

    if hue is not None:
        ncol = len(handles) if legend_orientation == "horizontal" else 1
        if handles is not None and len(handles) > 1:
            fig.legend(handles, labels, loc=legend_loc, ncol=ncol, fontsize=legend_fontsize, title=legend_title)
    if kwargs.pop("tight_layout", True):
        fig.tight_layout(pad=0.5, rect=rect)


def _style_xaxis_multi_feature_boxplot(
    ax: plt.Axes, xlabels: dict[str, str], xticklabels: dict[str, str | Sequence[str]], key: str
):
    if key in xticklabels:
        ax.set_xlabel(xlabels.get(key))
        xt = xticklabels[key]
        if isinstance(xt, str):
            xt = [xt]
        ax.set_xticks(np.arange(len(xt)))
        ax.set_xticklabels(xt)


def _plot_get_fig_ax(**kwargs):
    ax: plt.Axes = kwargs.get("ax")
    if ax is None:
        fig, ax = plt.subplots(figsize=kwargs.get("figsize"))
    else:
        fig = ax.get_figure()
    return fig, ax


def _plot_validate_ax_list(features: dict[str, str | Sequence[str]], axs: Sequence[plt.Axes] | None):
    if axs is None:
        return
    if isinstance(axs, plt.Axes) or not hasattr(axs, "__len__"):
        raise ValueError("'axs' must be a list of axes (one per feature)!")
    ax_list = np.ravel(axs).tolist() if isinstance(axs, np.ndarray) else list(axs)
    if not all(isinstance(ax, plt.Axes) for ax in ax_list):
        raise ValueError("'axs' must only contain matplotlib axes!")
    if len(ax_list) != len(features):
        raise ValueError(f"Number of axes ({len(ax_list)}) does not match the number of features ({len(features)})!")
    if len({id(ax) for ax in ax_list}) != len(ax_list):
        raise ValueError("'axs' must not contain the same axes more than once!")
    if any(isinstance(ax.get_figure(), SubFigure) for ax in ax_list):
        raise ValueError("Axes that belong to a subfigure are not supported, pass axes of a figure!")
    if len({id(ax.get_figure()) for ax in ax_list}) > 1:
        raise ValueError("All axes in 'axs' must belong to the same figure!")


def _plot_get_fig_ax_list(
    features: dict[str, str | Sequence[str]], axs: list[plt.Axes], **kwargs
) -> tuple[plt.Figure, list[plt.Axes]]:
    figsize = kwargs.get("figsize")
    if axs is None:
        fig, axs = plt.subplots(figsize=figsize, ncols=len(features), squeeze=False)
        axs = axs.ravel().tolist()
    else:
        fig = np.ravel(axs)[0].get_figure() if isinstance(axs, np.ndarray) else axs[0].get_figure()
    return fig, axs
