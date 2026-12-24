"""Module providing functions for plotting ECG data."""

from collections.abc import Sequence
from typing import Literal

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.gridspec as gs
import matplotlib.pyplot as plt
import matplotlib.ticker as mticks
import neurokit2 as nk
import numpy as np
import pandas as pd
import seaborn as sns
from fau_colors import cmaps, colors_all
from neurokit2.hrv.hrv_frequency import _hrv_frequency_show
from neurokit2.hrv.hrv_utils import _hrv_get_rri

from biopsykit.signals.ecg._hrv import correct_rpeaks_for_hrv, resolve_hrv_algos
from biopsykit.signals.ecg._rpeak_validation import _assert_min_rpeaks, _validate_sampling_rate_hz
from biopsykit.signals.ecg.outlier_correction import RPeakOutlierCorrectionHrvLipponen2019
from biopsykit.utils.dtypes import LEGACY_HEART_RATE_COLUMN, HeartRateDataFrame, RPeakResultDataFrame

__all__ = [
    "ecg_plot",
    "hr_distribution_plot",
    "hr_plot",
    "hrv_frequency_plot",
    "hrv_plot",
    "hrv_poincare_plot",
    "individual_beats_plot",
    "rr_distribution_plot",
]

# TODO add signal plot method for all phases


def ecg_plot(
    ecg_processed: pd.DataFrame | None = None,
    rpeaks: RPeakResultDataFrame | None = None,
    sampling_rate_hz: float | None = None,
    plot_ecg_signal: bool | None = True,
    plot_distribution: bool | None = True,
    plot_individual_beats: bool | None = True,
    **kwargs,
) -> tuple[plt.Figure, Sequence[plt.Axes]]:
    """Plot ECG processing results.

    By default, this plot consists of four subplots:

    * `top left`: course of ECG signal plot with signal quality indicator,
      detected R peaks and R peaks marked as outlier
    * `bottom left`: course of heart rate (tachogram)
    * `top right`: individual heart beats overlaid on top of each other
    * `bottom right`: heart rate distribution (histogram)

    The plot uses the outputs of :class:`~biopsykit.signals.ecg.EcgProcessingPipeline`: ``ecg_processed_`` and
    ``rpeaks_``.

    .. versionchanged:: 0.15.0
        The function takes ``ecg_processed`` and ``rpeaks`` of the new ECG pipeline and the required
        ``sampling_rate_hz``. The legacy arguments ``ecg_processor``, ``key``, ``ecg_signal``, ``heart_rate`` and
        ``sampling_rate`` were removed (``TypeError``).

    Parameters
    ----------
    ecg_processed : :class:`~pandas.DataFrame`
        Dataframe with the processed ECG signal, e.g., ``ecg_processed_`` of
        :class:`~biopsykit.signals.ecg.EcgProcessingPipeline`. Needs the column ``ecg`` (cleaned ECG signal) and,
        if ``plot_ecg_signal`` is ``True``, ``ecg_quality``.
    rpeaks : :class:`~biopsykit.utils.dtypes.RPeakResultDataFrame`
        Dataframe with the R-peaks, e.g., ``rpeaks_`` of :class:`~biopsykit.signals.ecg.EcgProcessingPipeline`.
        Needs the columns ``r_peak_sample`` (positions in ``ecg_processed``) and ``heart_rate_bpm``. R-peaks with
        ``r_peak_outlier == 1`` (optional column) are marked as outlier.
    sampling_rate_hz : float
        Sampling rate of the ECG signal in Hz
    plot_ecg_signal : bool, optional
        Whether to plot the cleaned ECG signal in a subplot or not. Default: ``True``
    plot_distribution : bool, optional
        Whether to plot the heart rate distribution in a subplot or not. Default: ``True``
    plot_individual_beats : bool, optional
        Whether to plot the individual heart beats in a subplot or not. Default: ``True``
    **kwargs
        Additional parameters to configure the plot. Parameters include:

        * ``figsize``: Figure size
        * ``title``: Optional name to add to plot title (after "Electrocardiogram (ECG)")
        * ``legend_loc``: Location of legend in plot. Passed as `loc` parameter to :meth:`matplotlib.axes.Axes.legend`.
        * ``legend_fontsize``: Fontsize of legend text. Passed as `fontsize` parameter to
          :meth:`matplotlib.axes.Axes.legend`.


    Returns
    -------
    fig : :class:`~matplotlib.figure.Figure`
        Figure object
    axs : list of :class:`~matplotlib.axes.Axes`
        list of subplot axes objects

    Raises
    ------
    TypeError
        if the legacy ``EcgProcessor``-based arguments (or legacy ``ECG_*`` columns) are used
    ValueError
        if required columns are missing, or the used values (ECG signal, signal quality, R-peak samples, heart rate)
        contain missing values. Plots need complete data: missing values are not dropped silently, so remove or
        impute them first.

    See Also
    --------
    :func:`~biopsykit.signals.ecg.plotting.hr_plot`
        plot heart rate only
    :func:`~biopsykit.signals.ecg.plotting.hr_distribution_plot`
        plot heart rate distribution only
    :func:`~biopsykit.signals.ecg.plotting.individual_beats_plot`
        plot individual beats only
    :func:`~biopsykit.signals.ecg.plotting.hrv_plot`
        plot heart rate variability

    """
    _reject_legacy_ecg_plot_usage("ecg_plot", ecg_processed, kwargs)
    ecg_processed, peak_samples, heart_rate, outlier_mask = _prepare_ecg_plot_data(
        "ecg_plot", ecg_processed, rpeaks, sampling_rate_hz, require_quality=bool(plot_ecg_signal)
    )
    sampling_rate_hz = _validate_sampling_rate_hz(sampling_rate_hz, "sampling_rate_hz")

    sns.set_palette(cmaps.faculties)

    title = kwargs.get("title")
    _set_plt_rcparams(ecg_processed)

    # Prepare figure and set axes
    fig = plt.figure(figsize=kwargs.get("figsize"), constrained_layout=False)
    axs = _get_ecg_plot_specs(fig, plot_ecg_signal, plot_individual_beats, plot_distribution)
    _ecg_plot_set_title(fig, title)

    plt.subplots_adjust(hspace=0.3, wspace=0.1)

    # corrected R-peaks (rpeaks_): used for the heart rate and the individual beats
    peaks = peak_samples[~outlier_mask]
    # ECG panel: the signal-level indicators mark the originally detected R-peaks and outliers (the corrected
    # R-peaks in rpeaks_ can have different, interpolated positions)
    ecg_peaks, ecg_outlier, has_outlier_info = _get_ecg_signal_markers(
        ecg_processed, peaks, peak_samples[outlier_mask], "r_peak_outlier" in rpeaks.columns
    )

    if plot_ecg_signal:
        _ecg_plot(axs, ecg_processed, ecg_peaks, ecg_outlier, has_outlier_info, **kwargs)

    # Plot heart rate: plot outlier only if no ECG signal is plotted
    hr_plot(heart_rate, plot_outlier=not plot_ecg_signal, outlier=heart_rate.index[outlier_mask], ax=axs["hr"])
    axs["hr"].set_xlabel("Time")

    # Plot individual heart beats
    if plot_individual_beats:
        individual_beats_plot(ecg_processed, peaks, sampling_rate_hz, ax=axs["beats"])

    # Plot heart rate distribution
    if plot_distribution:
        hr_distribution_plot(heart_rate, ax=axs["dist"])

    fig.tight_layout()
    return fig, list(axs.values())


def _get_ecg_signal_markers(
    ecg_processed: pd.DataFrame, peaks: np.ndarray, outlier: np.ndarray, rpeaks_have_outlier_info: bool
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return R-peak and outlier positions for the ECG panel and whether outlier information is available.

    ``ecg_processed_`` of the pipeline contains the originally detected R-peaks (``r_peak_indicator``) and outliers
    (``r_peak_outlier``) as signal-level indicators. Without these columns, the (corrected) R-peaks are used.
    """
    if "r_peak_outlier" not in ecg_processed.columns:
        return peaks, outlier, rpeaks_have_outlier_info
    ecg_outlier = np.flatnonzero(
        _to_float_array(ecg_processed["r_peak_outlier"], "ecg_processed['r_peak_outlier']", "ecg_plot") == 1
    )
    if "r_peak_indicator" in ecg_processed.columns:
        indicator = _to_float_array(ecg_processed["r_peak_indicator"], "ecg_processed['r_peak_indicator']", "ecg_plot")
        peaks = np.setdiff1d(np.flatnonzero(indicator == 1), ecg_outlier)
    return peaks, ecg_outlier, True


_REMOVED_ECG_PLOT_KWARGS = ("ecg_processor", "key", "ecg_signal", "heart_rate", "sampling_rate")
_LEGACY_ECG_COLUMNS = ("ECG_Raw", "ECG_Clean", "ECG_Quality", "ECG_R_Peaks", "R_Peak_Outlier")


def _reject_legacy_ecg_plot_usage(func_name: str, ecg_processed: object, kwargs: dict) -> None:
    """Raise a ``TypeError`` with a migration message for the removed ``EcgProcessor``-based call style."""
    from biopsykit.signals.ecg.ecg import EcgProcessor  # noqa: PLC0415

    removed = [name for name in _REMOVED_ECG_PLOT_KWARGS if name in kwargs]
    legacy_columns = isinstance(ecg_processed, pd.DataFrame) and any(
        col in ecg_processed.columns for col in _LEGACY_ECG_COLUMNS
    )
    if isinstance(ecg_processed, EcgProcessor) or removed or legacy_columns:
        raise TypeError(
            f"{func_name}() no longer accepts an EcgProcessor, the legacy ECG columns {list(_LEGACY_ECG_COLUMNS)} or "
            f"the arguments {list(_REMOVED_ECG_PLOT_KWARGS)}. Pass 'ecg_processed' (ecg_processed_ of "
            "EcgProcessingPipeline) as first, 'rpeaks' (rpeaks_) as second and 'sampling_rate_hz' as third argument "
            f"instead, e.g., {func_name}(pipeline.ecg_processed_, pipeline.rpeaks_, sampling_rate_hz)."
        )


def _to_float_array(values: pd.Series | np.ndarray, name: str, func_name: str) -> np.ndarray:
    """Convert (nullable) numeric values to a float array and raise a ``ValueError`` if values are missing."""
    arr = pd.Series(values).to_numpy(dtype=float, na_value=np.nan)
    if np.isnan(arr).any():
        raise ValueError(
            f"{func_name}() needs complete data, but '{name}' contains {int(np.isnan(arr).sum())} missing value(s). "
            "Missing values are not dropped silently, remove or impute them first."
        )
    return arr


def _prepare_ecg_plot_data(
    func_name: str,
    ecg_processed: pd.DataFrame,
    rpeaks: pd.DataFrame,
    sampling_rate_hz: float,
    *,
    require_quality: bool,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    """Validate the inputs of ``ecg_plot`` and return signal, R-peak samples, heart rate, and outlier mask."""
    if ecg_processed is None or rpeaks is None or sampling_rate_hz is None:
        raise TypeError(f"{func_name}() requires the arguments 'ecg_processed', 'rpeaks', and 'sampling_rate_hz'.")
    columns = ["ecg", "ecg_quality"] if require_quality else ["ecg"]
    _assert_columns(ecg_processed, columns, "ecg_processed", func_name)
    _assert_columns(rpeaks, ["r_peak_sample", "heart_rate_bpm"], "rpeaks", func_name)
    ecg_processed = ecg_processed.copy()
    for col in columns:
        ecg_processed[col] = _to_float_array(ecg_processed[col], f"ecg_processed['{col}']", func_name)
    samples = _to_sample_positions(rpeaks["r_peak_sample"], "rpeaks['r_peak_sample']", len(ecg_processed), func_name)
    hr = _to_float_array(rpeaks["heart_rate_bpm"], "rpeaks['heart_rate_bpm']", func_name)
    heart_rate = pd.DataFrame({"heart_rate_bpm": hr}, index=ecg_processed.index[samples].rename("time"))
    if "r_peak_outlier" in rpeaks.columns:
        outlier_mask = _to_float_array(rpeaks["r_peak_outlier"], "rpeaks['r_peak_outlier']", func_name) == 1
    else:
        outlier_mask = np.zeros(len(samples), dtype=bool)
    return ecg_processed, samples, heart_rate, outlier_mask


def _to_sample_positions(values: pd.Series | np.ndarray, name: str, n_samples: int, func_name: str) -> np.ndarray:
    """Validate R-peak sample positions (complete, integer-valued, within the signal) and return them as ``int``."""
    samples = _to_float_array(values, name, func_name)
    if (samples % 1 != 0).any() or (samples < 0).any() or (samples >= n_samples).any():
        raise ValueError(
            f"{func_name}(): '{name}' must contain integer positions within the ECG signal (0 to {n_samples - 1})."
        )
    return samples.astype(int)


def _assert_columns(data: object, columns: Sequence[str], name: str, func_name: str) -> None:
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"{func_name}(): '{name}' must be a dataframe, got {type(data).__name__}.")
    missing = [col for col in columns if col not in data.columns]
    if missing:
        raise ValueError(f"{func_name}(): '{name}' is missing the required column(s) {missing}.")


def _set_plt_rcparams(ecg_signal: pd.DataFrame):
    if isinstance(ecg_signal.index, pd.DatetimeIndex) and ecg_signal.index.tz is not None:
        plt.rcParams["timezone"] = str(ecg_signal.index.tz)
    plt.rcParams["mathtext.default"] = "regular"


def _ecg_plot_set_title(fig: plt.Figure, title: str):
    if title:
        fig.suptitle(f"Electrocardiogram (ECG) - {title}", fontweight="bold")
    else:
        fig.suptitle("Electrocardiogram (ECG)", fontweight="bold")


def _get_ecg_plot_specs(  # pylint:disable=too-many-branches
    fig: plt.Figure, plot_ecg_signal: bool, plot_individual_beats: bool, plot_distribution: bool
) -> dict[str, plt.Axes]:
    if plot_individual_beats or plot_distribution:
        spec = gs.GridSpec(2, 2, width_ratios=[3, 1])
        if plot_ecg_signal:
            axs = {
                "ecg": fig.add_subplot(spec[0, :-1]),
                "hr": fig.add_subplot(spec[1, :-1]),
            }
        else:
            axs = {"hr": fig.add_subplot(spec[:, :-1])}
        if plot_distribution and plot_individual_beats:
            axs["beats"] = fig.add_subplot(spec[0, -1])
            axs["dist"] = fig.add_subplot(spec[1, -1])
        elif plot_individual_beats:
            axs["beats"] = fig.add_subplot(spec[:, -1])
        elif plot_distribution:
            axs["dist"] = fig.add_subplot(spec[:, -1])
    elif plot_ecg_signal:
        axs = {"ecg": fig.add_subplot(2, 1, 1), "hr": fig.add_subplot(2, 1, 2)}
    else:
        axs = {"hr": fig.add_subplot(1, 1, 1)}
    return axs


def _ecg_plot(
    axs: dict[str, plt.Axes],
    ecg_signal: pd.DataFrame,
    peaks: np.ndarray,
    outlier: np.ndarray,
    has_outlier_info: bool,
    **kwargs,
):
    legend_loc = kwargs.get("legend_loc", "upper right")
    legend_fontsize = kwargs.get("legend_fontsize", "small")

    axs["ecg"].sharex(axs["hr"])

    # z-normalize the ecg signal for better visualization
    ecg_clean = nk.standardize(ecg_signal["ecg"])
    x_axis = ecg_signal.index
    ylim_ecg = [-5, 10]
    quality = ecg_signal["ecg_quality"] * ylim_ecg[1]
    minimum_line = np.full(len(x_axis), ylim_ecg[0])

    # Plot quality area first
    axs["ecg"].fill_between(
        x_axis,
        minimum_line,
        quality,
        alpha=0.2,
        zorder=2,
        interpolate=True,
        facecolor=colors_all.med,
        label="Quality",
    )
    # Plot signals
    axs["ecg"].plot(
        ecg_clean,
        color=colors_all.fau,
        label="ECG (z-norm.)",
        zorder=1,
        linewidth=1.5,
    )
    axs["ecg"].scatter(
        x_axis[peaks],
        ecg_clean.iloc[peaks],
        color=colors_all.nat,
        label="R Peaks",
        zorder=2,
    )
    if has_outlier_info:
        axs["ecg"].scatter(
            x_axis[outlier],
            ecg_clean.iloc[outlier],
            color=colors_all.phil,
            label="Outlier",
            zorder=2,
        )
    axs["ecg"].set_ylabel("ECG Signal (z-norm.)")
    axs["ecg"].set_ylim(ylim_ecg)

    # Optimize legend
    handles, labels = axs["ecg"].get_legend_handles_labels()
    # order = [2, 0, 1, 3]
    order = [0, 1, 2, 3] if has_outlier_info else [0, 1, 2]

    axs["ecg"].legend(
        [handles[idx] for idx in order], [labels[idx] for idx in order], loc=legend_loc, fontsize=legend_fontsize
    )

    axs["ecg"].tick_params(axis="x", which="both", bottom=True, labelbottom=True)
    axs["ecg"].tick_params(axis="y", which="major", left=True)

    if isinstance(ecg_signal.index, pd.DatetimeIndex):
        # TODO add axis style for non-Datetime axes
        axs["ecg"].xaxis.set_major_locator(mdates.MinuteLocator())
        axs["ecg"].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        axs["ecg"].xaxis.set_minor_locator(mticks.AutoMinorLocator(6))


def hr_plot(
    heart_rate: pd.DataFrame,
    plot_mean: bool | None = True,
    plot_outlier: bool | None = False,
    outlier: np.ndarray | None = None,
    **kwargs,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot course of heart rate over time (tachogram).

    This plot is also used as subplot in :func:`~biopsykit.signals.ecg.plotting.ecg_plot`.


    Parameters
    ----------
    heart_rate : :obj:`~biopsykit.utils.dtypes.HeartRateDataFrame`
        Dataframe with the column ``heart_rate_bpm`` (heart rate in beats per minute) and the time as index.
    plot_mean : bool, optional
        Whether to plot the mean heart rate as horizontal line or not. Default: ``True``
    plot_outlier : bool, optional
        Whether to plot ECG signal outlier as vertical outlier or not. Default: ``False``
    outlier : :class:`~numpy.ndarray`, optional
        Index values (times) of the heart rate samples that are marked as outlier. Only needed if ``plot_outlier``
        is ``True``. Default: ``None``
    **kwargs
        Additional parameters to configure the plot. Parameters include:

        * ``figsize``: Figure size
        * ``title``: Optional name to add to plot title (after "Electrocardiogram (ECG)")
        * ``legend_loc``: Location of legend in plot. Passed as `loc` parameter to :meth:`matplotlib.axes.Axes.legend`.
        * ``legend_fontsize``: Fontsize of legend text. Passed as `fontsize` parameter to
          :meth:`matplotlib.axes.Axes.legend`.
        * ``ax``: Pre-existing axes for the plot. Otherwise, a new figure and axes object are created and returned.


    Returns
    -------
    fig : :class:`~matplotlib.figure.Figure`
        figure object
    ax : :class:`~matplotlib.axes.Axes`
        axes object

    Raises
    ------
    ValueError
        if ``heart_rate`` has no column ``heart_rate_bpm`` (the legacy column ``Heart_Rate`` was renamed in 0.15.0,
        see :func:`~biopsykit.utils.legacy_helper.legacy_convert_hr_data`) or if all values are
        missing. Partially missing values are shown as gaps (``hr_plot``) or reported as ``n``
        (``hr_distribution_plot``); statistics are computed over the available values.

    See Also
    --------
    :func:`~biopsykit.signals.ecg.plotting.ecg_plot`
        plot ECG overview

    """
    n_missing = _assert_heart_rate_input("hr_plot", heart_rate)
    ax: plt.Axes = kwargs.pop("ax", None)
    title: str = kwargs.get("title")
    legend_loc = kwargs.get("legend_loc", "upper right")
    legend_fontsize = kwargs.get("legend_fontsize", "small")
    plt.rcParams["mathtext.default"] = "regular"

    color = kwargs.pop("color", colors_all.wiso)
    mean_color = kwargs.pop("mean_color", colors_all.wiso_dark)

    if ax is None:
        fig, ax = plt.subplots(figsize=kwargs.get("figsize"))
    else:
        fig = ax.get_figure()

    sns.set_palette(cmaps.faculties)

    if title:
        ax.set_title(f"Heart Rate - {title}")

    hr_label = "Heart Rate" if n_missing == 0 else f"Heart Rate ({n_missing} of {len(heart_rate)} missing)"
    # missing values are shown as gaps in the trace
    ax.plot(_hr_values(heart_rate), color=color, label=hr_label, linewidth=1.5, **kwargs)

    if plot_mean:
        _hr_plot_plot_mean(heart_rate, mean_color, ax)

    ax.set_ylim(auto=True)

    if plot_outlier:
        _hr_plot_plot_outlier(heart_rate, outlier, ax)

    _hr_plot_style_axis(heart_rate, ax)

    if plot_mean or plot_outlier or n_missing > 0:
        ax.legend(loc=legend_loc, fontsize=legend_fontsize)

    fig.tight_layout()
    fig.autofmt_xdate(rotation=0, ha="center")
    return fig, ax


def _hr_plot_plot_mean(heart_rate: pd.DataFrame, mean_color: str, ax: plt.Axes):
    rate_mean = _hr_values(heart_rate).mean()  # over the available values
    ax.axhline(
        y=rate_mean,
        label=f"Mean: {rate_mean:.1f} bpm",
        linestyle="--",
        color=mean_color,
        linewidth=2,
    )
    ax.margins(x=0)


def _hr_plot_plot_outlier(heart_rate: pd.DataFrame, outlier: np.ndarray, ax: plt.Axes):
    if outlier is not None:
        ax.scatter(
            x=outlier,
            y=heart_rate.loc[outlier, "heart_rate_bpm"],
            color=colors_all.phil,
            zorder=3,
            label="ECG Outlier",
        )
        ax.relim()


def _hr_plot_style_axis(heart_rate: pd.DataFrame, ax: plt.Axes):
    if isinstance(heart_rate.index, pd.DatetimeIndex):
        # TODO add axis style for non-Datetime axes
        ax.xaxis.set_major_locator(mdates.MinuteLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.xaxis.set_minor_locator(mticks.AutoMinorLocator(6))

    ax.tick_params(axis="x", which="both", bottom=True)
    ax.tick_params(axis="y", which="major", left=True)
    ax.yaxis.set_major_locator(mticks.MaxNLocator(5, steps=[5, 10]))
    ax.set_xlabel("Time")
    ax.set_ylabel("Heart Rate [bpm]")


def _hr_values(heart_rate: pd.DataFrame) -> pd.Series:
    """Return the heart rate as float series (same index); nullable or object-backed missing values become NaN."""
    return pd.Series(
        heart_rate["heart_rate_bpm"].to_numpy(dtype=float, na_value=np.nan),
        index=heart_rate.index,
        name="heart_rate_bpm",
    )


def _assert_heart_rate_input(func_name: str, heart_rate: HeartRateDataFrame) -> int:
    """Validate a heart rate dataframe for plotting and return the number of missing values.

    Partially missing heart rate values are allowed (gaps, statistics over the available values), but at least one
    value must be available.
    """
    if not isinstance(heart_rate, pd.DataFrame):
        raise TypeError(f"{func_name}(): 'heart_rate' must be a dataframe, got {type(heart_rate).__name__}.")
    if "heart_rate_bpm" in heart_rate.columns and LEGACY_HEART_RATE_COLUMN in heart_rate.columns:
        raise ValueError(
            f"{func_name}(): ambiguous heart rate columns, found both '{LEGACY_HEART_RATE_COLUMN}' and "
            "'heart_rate_bpm'. Remove one of them."
        )
    if "heart_rate_bpm" not in heart_rate.columns:
        if LEGACY_HEART_RATE_COLUMN in heart_rate.columns:
            raise ValueError(
                f"{func_name}(): found the legacy heart rate column '{LEGACY_HEART_RATE_COLUMN}'. The column was "
                "renamed to 'heart_rate_bpm'; convert the data with "
                "biopsykit.utils.legacy_helper.legacy_convert_hr_data()."
            )
        raise ValueError(f"{func_name}(): 'heart_rate' is missing the required column 'heart_rate_bpm'.")
    values = _hr_values(heart_rate).to_numpy()
    n_missing = int(np.isnan(values).sum())
    if n_missing == len(values):
        raise ValueError(
            f"{func_name}(): all values of heart_rate['heart_rate_bpm'] are missing (or the dataframe is empty), "
            "there is nothing to plot."
        )
    return n_missing


def hrv_plot(
    rpeaks: RPeakResultDataFrame,
    sampling_rate_hz: float,
    plot_psd: bool | None = True,
    hrv_r_peak_correction_algo: RPeakOutlierCorrectionHrvLipponen2019 | Literal["default"] | None = "default",
    **kwargs,
) -> tuple[plt.Figure, Sequence[plt.Axes]]:
    """Plot Heart Rate Variability results.

    By default, it consists of 3 plots:

    * `top left`: RR interval distribution (histogram) including boxplot to visualize distribution and median
    * `bottom left`: Power Spectral Density (PSD) plot of RR intervals
    * `right`: Poincaré plot of RR intervals

    The R-peaks are corrected with ``hrv_r_peak_correction_algo`` before plotting, in the same way as before HRV
    extraction in :class:`~biopsykit.signals.ecg.EcgProcessingPipeline`.

    .. versionchanged:: 0.15.0
        The legacy ``ecg_processor``, ``key``, and ``ecg_signal`` arguments were removed. R-peaks must be passed
        in the new R-peak format (``r_peak_sample``, ``rr_interval_ms``) and ``sampling_rate`` was renamed to
        ``sampling_rate_hz`` (required).


    Parameters
    ----------
    rpeaks : :class:`~biopsykit.utils.dtypes.RPeakResultDataFrame`
        Dataframe with detected R-peaks, e.g., ``rpeaks_`` of :class:`~biopsykit.signals.ecg.EcgProcessingPipeline`.
        Needs the columns ``r_peak_sample`` and ``rr_interval_ms`` (the latter only if the correction is enabled).
    sampling_rate_hz : float
        Sampling rate of the ECG signal in Hz
    plot_psd : bool, optional
        Whether to plot power spectral density (PDF) from frequency-based HRV analysis in a subplot or not.
        Default: ``True``
    hrv_r_peak_correction_algo : RPeakOutlierCorrectionHrvLipponen2019 or None or "default", optional
        algorithm to correct R-peaks before plotting. ``"default"`` uses ``RPeakOutlierCorrectionHrvLipponen2019()``,
        ``None`` plots the R-peaks as they are. The passed instance is not modified. Default: ``"default"``
    **kwargs
        Additional parameters to configure the plot. Parameters include:

        * ``figsize``: Figure size
        * ``title``: Optional name to add to plot title (after "Electrocardiogram (ECG)")
        * ``legend_loc``: Location of legend in plot. Passed as `loc` parameter to :meth:`matplotlib.axes.Axes.legend`.
        * ``legend_fontsize``: Fontsize of legend text. Passed as `fontsize` parameter to
          :meth:`matplotlib.axes.Axes.legend`.
        * ``ax``: Pre-existing axes for the plot. Otherwise, a new figure and axes object are created and returned.

    Returns
    -------
    fig : :class:`~matplotlib.figure.Figure`
        figure object
    ax : :class:`~matplotlib.axes.Axes`
        axes object

    Raises
    ------
    ValueError
        If the R-peak data are invalid, or contain missing values. Plots need complete R-peaks: missing R-peaks are
        not dropped silently, so remove or impute them first.
    :class:`~biopsykit.utils.exceptions.InsufficientRPeaksError`
        If there are too few R-peaks (4 or more are needed)

    See Also
    --------
    :func:`~biopsykit.signals.ecg.plotting.rr_distribution_plot`
        plot RR interval distribution
    :func:`~biopsykit.signals.ecg.plotting.hrv_poincare_plot`
        plot HRV using Poincaré plot
    :func:`~biopsykit.signals.ecg.plotting.hrv_frequency_plot`
        plot Power Spectral Density (PSD) of RR intervals

    """
    _reject_legacy_hrv_plot_usage("hrv_plot", rpeaks, kwargs)
    title = kwargs.get("title")
    plt.rcParams["mathtext.default"] = "regular"

    # perform R peak correction before computing HRV measures
    correction, _ = resolve_hrv_algos(hrv_r_peak_correction_algo, None)
    rpeaks = correct_rpeaks_for_hrv(rpeaks, sampling_rate_hz, correction)

    fig = plt.figure(constrained_layout=False, figsize=kwargs.get("figsize", (14, 7)))

    if plot_psd:
        spec = gs.GridSpec(ncols=2, nrows=2, height_ratios=[1, 1], width_ratios=[1, 1])
        axs = {
            "dist": fig.add_subplot(spec[0, :-1]),
            "freq": fig.add_subplot(spec[1, :-1]),
        }
    else:
        spec = gs.GridSpec(ncols=2, nrows=1, width_ratios=[1, 1])
        axs = {"dist": fig.add_subplot(spec[0, :-1])}

    spec_within = gs.GridSpecFromSubplotSpec(4, 4, subplot_spec=spec[:, -1], wspace=0.025, hspace=0.05)
    axs["poin"] = fig.add_subplot(spec_within[1:4, 0:3])
    axs["poin_x"] = fig.add_subplot(spec_within[0, 0:3])
    axs["poin_y"] = fig.add_subplot(spec_within[1:4, 3])
    axs["poin"].sharex(axs["poin_x"])
    axs["poin"].sharey(axs["poin_y"])

    if title:
        fig.suptitle(f"Heart Rate Variability (HRV) - {title}", fontweight="bold")
    else:
        fig.suptitle("Heart Rate Variability (HRV)", fontweight="bold")

    rr_distribution_plot(rpeaks, sampling_rate_hz, ax=axs["dist"])
    hrv_poincare_plot(rpeaks, sampling_rate_hz, axs=[axs["poin"], axs["poin_x"], axs["poin_y"]])
    if plot_psd:
        hrv_frequency_plot(rpeaks, sampling_rate_hz, ax=axs["freq"])

    fig.tight_layout()
    return fig, list(axs.values())


def hr_distribution_plot(heart_rate: pd.DataFrame, **kwargs) -> tuple[plt.Figure, plt.Axes]:
    """Plot heart rate distribution (histogram).

    This plot is also used as subplot in :func:`~biopsykit.signals.ecg.plotting.ecg_plot`.


    Parameters
    ----------
    heart_rate : :obj:`~biopsykit.utils.dtypes.HeartRateDataFrame`
        dataframe with the column ``heart_rate_bpm`` (heart rate in beats per minute)
    **kwargs
        Additional parameters to configure the plot. Parameters include:

        * ``figsize``: Figure size
        * ``ax``: Pre-existing axes for the plot. Otherwise, a new figure and axes object are created and returned.


    Returns
    -------
    fig : :class:`~matplotlib.figure.Figure`
        figure object
    ax : :class:`~matplotlib.axes.Axes`
        axes object

    Raises
    ------
    ValueError
        if ``heart_rate`` has no column ``heart_rate_bpm`` (the legacy column ``Heart_Rate`` was renamed in 0.15.0,
        see :func:`~biopsykit.utils.legacy_helper.legacy_convert_hr_data`) or if all values are
        missing. Partially missing values are shown as gaps (``hr_plot``) or reported as ``n``
        (``hr_distribution_plot``); statistics are computed over the available values.

    See Also
    --------
    :func:`~biopsykit.signals.ecg.plotting.ecg_plot`
        plot ECG overview

    """
    n_missing = _assert_heart_rate_input("hr_distribution_plot", heart_rate)
    ax: plt.Axes = kwargs.get("ax")
    plt.rcParams["mathtext.default"] = "regular"

    if ax is None:
        fig, ax = plt.subplots(figsize=kwargs.get("figsize"))
    else:
        fig = ax.get_figure()

    # statistics over the available observations; missing observations are reported in the plot
    hr = _hr_values(heart_rate).dropna()
    ax = sns.histplot(hr, color=colors_all.tech, ax=ax, kde=True, legend=False)

    ax.set_title("Heart Rate Distribution")
    ax.set_xlabel("Heart Rate [bpm]")
    ax.set_xlim(hr.min() - 1, hr.max() + 1)
    ax.tick_params(axis="x", which="major", bottom=True, labelbottom=True)

    ax.set_yticks([])
    ax.set_ylabel("")
    if n_missing > 0:
        ax.text(
            0.98,
            0.98,
            f"n = {len(hr)} of {len(hr) + n_missing}\n({n_missing} missing)",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize="small",
        )

    fig.tight_layout()
    return fig, ax


def rr_distribution_plot(
    rpeaks: RPeakResultDataFrame, sampling_rate_hz: float, **kwargs
) -> tuple[plt.Figure, plt.Axes]:
    """Plot distribution of RR intervals (histogram) with boxplot and rugplot.

    This plot is also used as subplot in :func:`~biopsykit.signals.ecg.plotting.hrv_plot`.


    Parameters
    ----------
    rpeaks : :class:`~biopsykit.utils.dtypes.RPeakResultDataFrame`
        dataframe with R-peaks (column ``r_peak_sample``), e.g., ``rpeaks_`` of
        :class:`~biopsykit.signals.ecg.EcgProcessingPipeline`. RR intervals are derived from the R-peak samples.
    sampling_rate_hz : float
        Sampling rate of the ECG signal in Hz
    **kwargs
        Additional parameters to configure the plot. Parameters include:

        * ``figsize``: Figure size
        * ``ax``: Pre-existing axes for the plot. Otherwise, a new figure and axes object are created and returned.

    Returns
    -------
    fig : :class:`~matplotlib.figure.Figure`
        figure object
    ax : :class:`~matplotlib.axes.Axes`
        axes object

    Raises
    ------
    ValueError
        If the R-peak data are invalid, or contain missing values. Plots need complete R-peaks: missing R-peaks are
        not dropped silently, so remove or impute them first.
    :class:`~biopsykit.utils.exceptions.InsufficientRPeaksError`
        If there are too few R-peaks (2 or more are needed)

    See Also
    --------
    :func:`~biopsykit.signals.ecg.plotting.hr_distribution_plot`
        plot heart rate distribution (without boxplot and rugplot)

    """
    _reject_legacy_hrv_plot_usage("rr_distribution_plot", rpeaks, kwargs)
    ax: plt.Axes = kwargs.get("ax")
    plt.rcParams["mathtext.default"] = "regular"

    rri = _get_rr_intervals(rpeaks, sampling_rate_hz, min_rpeaks=2)
    if ax is None:
        fig, ax = plt.subplots(figsize=kwargs.get("figsize"))
    else:
        fig = ax.get_figure()

    sns.set_palette(sns.light_palette(colors_all.fau, 3, reverse=True)[:-1])
    sns.histplot(rri, ax=ax, bins=10, kde=False, alpha=0.5, zorder=1)
    sns.rugplot(rri, ax=ax, lw=1.5, height=0.05, zorder=2)
    ax2 = ax.twinx()
    sns.kdeplot(rri, ax=ax2, lw=2.0, zorder=1)
    ax2.set_ylim(0)
    ax2.axis("off")

    ax.tick_params(axis="both", left=True, bottom=True)
    ax.set_title("Distribution of RR Intervals")
    ax.set_xlabel("RR Intervals [ms]")
    ax.set_ylabel("Count")

    tech_light = sns.light_palette(colors_all.tech, 3)[1]
    ax2.boxplot(
        rri,
        vert=False,
        positions=[ax2.get_ylim()[-1] / 10 + 0.05 * ax2.get_ylim()[-1]],
        widths=ax2.get_ylim()[-1] / 10,
        manage_ticks=False,
        patch_artist=True,
        boxprops={
            "linewidth": 2.0,
            "color": tech_light,
            "facecolor": colors_all.tech,
        },
        medianprops={"linewidth": 2.0, "color": tech_light},
        whiskerprops={"linewidth": 2.0, "color": tech_light},
        capprops={"linewidth": 2.0, "color": tech_light},
        zorder=4,
    )

    ax.set_xlim(0.95 * np.min(rri), 1.05 * np.max(rri))

    fig.tight_layout()
    return fig, ax


def individual_beats_plot(
    ecg_processed: pd.DataFrame | None = None,
    rpeaks: RPeakResultDataFrame | Sequence[int] | None = None,
    sampling_rate_hz: float | None = None,
    **kwargs,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot all segmented heart beats overlaid on top of each other.

    This plot is also used as subplot in :func:`~biopsykit.signals.ecg.plotting.ecg_plot`.

    .. versionchanged:: 0.15.0
        The function takes ``ecg_processed`` and ``rpeaks`` of the new ECG pipeline and the required
        ``sampling_rate_hz``. The legacy arguments ``ecg_signal`` (with the column ``ECG_Clean``) and
        ``sampling_rate`` were removed (``TypeError``).

    Parameters
    ----------
    ecg_processed : :class:`~pandas.DataFrame`
        Dataframe with the processed ECG signal, e.g., ``ecg_processed_`` of
        :class:`~biopsykit.signals.ecg.EcgProcessingPipeline`. Needs the column ``ecg`` (cleaned ECG signal).
    rpeaks : :class:`~biopsykit.utils.dtypes.RPeakResultDataFrame` or list of int
        Dataframe with the R-peaks (column ``r_peak_sample``), e.g., ``rpeaks_`` of
        :class:`~biopsykit.signals.ecg.EcgProcessingPipeline`, or the sample positions of the R-peaks in
        ``ecg_processed``.
    sampling_rate_hz : float
        Sampling rate of the ECG signal in Hz
    **kwargs
        Additional parameters to configure the plot. Parameters include:

        * ``figsize``: Figure size
        * ``ax``: Pre-existing axes for the plot. Otherwise, a new figure and axes object are created and returned.


    Returns
    -------
    fig : :class:`~matplotlib.figure.Figure`
        figure object
    ax : :class:`~matplotlib.axes.Axes`
        axes object

    Raises
    ------
    TypeError
        if the legacy arguments or the legacy ``ECG_Clean`` column are used
    ValueError
        if required columns are missing or the ECG signal or the R-peak samples contain missing values. Plots need
        complete data: missing values are not dropped silently, so remove or impute them first.

    See Also
    --------
    :func:`~biopsykit.signals.ecg.plotting.ecg_plot`
        plot ECG overview

    """
    _reject_legacy_ecg_plot_usage("individual_beats_plot", ecg_processed, kwargs)
    if ecg_processed is None or rpeaks is None or sampling_rate_hz is None:
        raise TypeError(
            "individual_beats_plot() requires the arguments 'ecg_processed', 'rpeaks', and 'sampling_rate_hz'."
        )
    _assert_columns(ecg_processed, ["ecg"], "ecg_processed", "individual_beats_plot")
    sampling_rate_hz = _validate_sampling_rate_hz(sampling_rate_hz, "sampling_rate_hz")
    rpeaks_name = "rpeaks"
    if isinstance(rpeaks, pd.DataFrame):
        _assert_columns(rpeaks, ["r_peak_sample"], "rpeaks", "individual_beats_plot")
        rpeaks = rpeaks["r_peak_sample"]
        rpeaks_name = "rpeaks['r_peak_sample']"
    samples = _to_sample_positions(rpeaks, rpeaks_name, len(ecg_processed), "individual_beats_plot")
    ecg_clean = pd.Series(
        _to_float_array(ecg_processed["ecg"], "ecg_processed['ecg']", "individual_beats_plot"),
        index=ecg_processed.index,
    )

    ax: plt.Axes = kwargs.get("ax")
    plt.rcParams["mathtext.default"] = "regular"

    if ax is None:
        fig, ax = plt.subplots(figsize=kwargs.get("figsize"))
    else:
        fig = ax.get_figure()

    heartbeats = nk.ecg_segment(ecg_clean, samples, sampling_rate_hz)
    heartbeats = nk.epochs_to_df(heartbeats)
    heartbeats_pivoted = heartbeats.pivot(index="Time", columns="Label", values="Signal")

    ax.set_title("Individual Heart Beats")
    ax.margins(x=0)

    # Aesthetics of heart beats
    cmap = iter(plt.cm.YlOrRd(np.linspace(0, 1, num=int(heartbeats["Label"].nunique()))))

    for x, color in zip(heartbeats_pivoted, cmap, strict=False):
        ax.plot(heartbeats_pivoted[x], color=color)

    ax.set_yticks([])
    ax.tick_params(axis="x", which="major", bottom=True, labelbottom=True)

    fig.tight_layout()
    return fig, ax


# def ecg_plot_artifacts(ecg_signals: pd.DataFrame, sampling_rate: Optional[int] = 256):
#     # TODO not implemented yet
#     # Plot artifacts
#     _, rpeaks = nk.ecg_peaks(ecg_signals["ECG_Clean"], sampling_rate=sampling_rate)
#     _, _ = nk.signal_fixpeaks(rpeaks, sampling_rate=sampling_rate, iterative=True, show=True)


def hrv_poincare_plot(
    rpeaks: RPeakResultDataFrame, sampling_rate_hz: float, **kwargs
) -> tuple[plt.Figure, Sequence[plt.Axes]]:
    """Plot Heart Rate Variability as Poincaré Plot.

    This plot is also used as subplot in :func:`~biopsykit.signals.ecg.plotting.hrv_plot`.


    Parameters
    ----------
    rpeaks : :class:`~biopsykit.utils.dtypes.RPeakResultDataFrame`
        Dataframe with detected R-peaks (column ``r_peak_sample``), e.g., ``rpeaks_`` of
        :class:`~biopsykit.signals.ecg.EcgProcessingPipeline`. RR intervals are derived from the R-peak samples.
    sampling_rate_hz : float
        Sampling rate of the ECG signal in Hz
    **kwargs
        Additional parameters to configure the plot. Parameters include:

        * ``figsize``: Figure size
        * ``ax``: List of pre-existing axes for the plot. Otherwise, a new figure and list of axes objects are
          created and returned.


    Returns
    -------
    fig : :class:`~matplotlib.figure.Figure`
        Figure object
    axs : list of :class:`~matplotlib.axes.Axes`
        list of subplot axes objects

    Raises
    ------
    ValueError
        If the R-peak data are invalid, or contain missing values. Plots need complete R-peaks: missing R-peaks are
        not dropped silently, so remove or impute them first.
    :class:`~biopsykit.utils.exceptions.InsufficientRPeaksError`
        If there are too few R-peaks (4 or more are needed)

    See Also
    --------
    :func:`~biopsykit.signals.ecg.plotting.hrv_plot`
        plot heart rate variability

    """
    _reject_legacy_hrv_plot_usage("hrv_poincare_plot", rpeaks, kwargs)
    axs: list[plt.Axes] = kwargs.get("axs")
    plt.rcParams["mathtext.default"] = "regular"
    rri = _get_rr_intervals(rpeaks, sampling_rate_hz, min_rpeaks=4)

    if axs is None:
        fig = plt.figure(figsize=kwargs.get("figsize", (8, 8)))
        axs = []
        # Prepare figure
        spec = gs.GridSpec(4, 4)
        axs.append(plt.subplot(spec[1:4, 0:3]))
        axs.append(plt.subplot(spec[0, 0:3]))
        axs.append(plt.subplot(spec[1:4, 3]))
        spec.update(wspace=0.025, hspace=0.05)  # Reduce spaces
    else:
        fig = axs[0].get_figure()

    mean_rri = float(np.mean(rri))
    sd = np.ediff1d(rri)
    sdsd = np.std(sd, ddof=1)
    sd1 = sdsd / np.sqrt(2)
    sd2 = np.sqrt(2 * np.std(rri, ddof=1) ** 2 - sd1**2)

    area = np.pi * sd1 * sd2

    sns.set_palette(sns.light_palette(colors_all.fau, 3, reverse=True)[:-1])
    sns.kdeplot(
        x=rri[:-1],
        y=rri[1:],
        ax=axs[0],
        n_levels=20,
        fill=True,
        thresh=0.05,
        alpha=0.8,
    )
    sns.scatterplot(x=rri[:-1], y=rri[1:], ax=axs[0], alpha=0.5, edgecolor=colors_all.fau)
    sns.histplot(x=rri[:-1], bins=int(len(rri) / 10), ax=axs[1], edgecolor="none")
    sns.histplot(y=rri[1:], bins=int(len(rri) / 10), ax=axs[2], edgecolor="none")

    ellipse = mpl.patches.Ellipse(
        (mean_rri, mean_rri),
        width=2 * sd2,
        height=2 * sd1,
        angle=45,
        ec=colors_all.fau,
        fc=colors_all.fau_dark,
        alpha=0.8,
    )
    axs[0].add_artist(ellipse)

    na = 4
    arr_sd1 = axs[0].arrow(
        mean_rri,
        mean_rri,
        -(sd1 - na) * np.cos(np.deg2rad(45)),
        (sd1 - na) * np.cos(np.deg2rad(45)),
        head_width=na,
        head_length=na,
        linewidth=2.0,
        ec=colors_all.phil,
        fc=colors_all.phil,
        zorder=4,
    )
    arr_sd2 = axs[0].arrow(
        mean_rri,
        mean_rri,
        (sd2 - na) * np.cos(np.deg2rad(45)),
        (sd2 - na) * np.sin(np.deg2rad(45)),
        head_width=na,
        head_length=na,
        linewidth=2.0,
        ec=colors_all.med,
        fc=colors_all.med,
        zorder=4,
    )
    axs[0].add_line(
        mpl.lines.Line2D(
            (np.min(rri), np.max(rri)),
            (np.min(rri), np.max(rri)),
            c=colors_all.med,
            ls=":",
            lw=2.0,
            alpha=0.8,
        )
    )
    axs[0].add_line(
        mpl.lines.Line2D(
            (
                mean_rri - sd1 * np.cos(np.deg2rad(45)) * na,
                mean_rri + sd1 * np.cos(np.deg2rad(45)) * na,
            ),
            (
                mean_rri + sd1 * np.sin(np.deg2rad(45)) * na,
                mean_rri - sd1 * np.sin(np.deg2rad(45)) * na,
            ),
            c=colors_all.phil,
            ls=":",
            lw=2.0,
            alpha=0.8,
        )
    )
    # for Area and SD1/SD2 in Legend
    a3 = mpl.patches.Patch(facecolor="white", alpha=0.0)
    a4 = mpl.patches.Patch(facecolor="white", alpha=0.0)

    axs[0].legend(
        [arr_sd1, arr_sd2, a3, a4],
        [
            f"SD1: ${sd1:.3f} ms$",
            f"SD2: ${sd2:.3f} ms$",
            f"S: ${area:.3f} ms^2$",
            f"SD1/SD2: {sd1 / sd2:.3f}",
        ],
        framealpha=1,
        fontsize="small",
    )

    axs[0].set_xlabel(r"$RR_{i}~[ms]$")
    axs[0].set_ylabel(r"$RR_{i+1}~[ms]$")
    axs[0].xaxis.set_major_locator(mticks.MultipleLocator(100))
    axs[0].xaxis.set_minor_locator(mticks.MultipleLocator(25))
    axs[0].yaxis.set_major_locator(mticks.MultipleLocator(100))
    axs[0].yaxis.set_minor_locator(mticks.MultipleLocator(25))
    axs[0].tick_params(axis="both", which="both", left=True, bottom=True)
    axs[0].tick_params(axis="x", labelrotation=30)
    axs[1].axis("off")
    axs[2].axis("off")

    fig.tight_layout()
    return fig, axs


def hrv_frequency_plot(rpeaks: RPeakResultDataFrame, sampling_rate_hz: float, **kwargs) -> tuple[plt.Figure, plt.Axes]:
    """Plot Power Spectral Density (PSD) of RR intervals.

    This plot is also used as subplot in :func:`~biopsykit.signals.ecg.plotting.hrv_plot`.


    Parameters
    ----------
    rpeaks : :class:`~biopsykit.utils.dtypes.RPeakResultDataFrame`
        Dataframe with detected R-peaks (column ``r_peak_sample``), e.g., ``rpeaks_`` of
        :class:`~biopsykit.signals.ecg.EcgProcessingPipeline`.
    sampling_rate_hz : float
        Sampling rate of the ECG signal in Hz
    **kwargs
        Additional parameters to configure the plot. Parameters include:

        * ``figsize``: Figure size
        * ``ax``: Pre-existing axes for the plot. Otherwise, a new figure and axes object are created and returned.


    Returns
    -------
    fig : :class:`~matplotlib.figure.Figure`
        figure object
    ax : :class:`~matplotlib.axes.Axes`
        axes object


    Raises
    ------
    ValueError
        If the R-peak data are invalid, or contain missing values. Plots need complete R-peaks: missing R-peaks are
        not dropped silently, so remove or impute them first.
    :class:`~biopsykit.utils.exceptions.InsufficientRPeaksError`
        If there are too few R-peaks (4 or more are needed)

    See Also
    --------
    :func:`~biopsykit.signals.ecg.plotting.hrv_plot`
        plot heart rate variability

    """
    _reject_legacy_hrv_plot_usage("hrv_frequency_plot", rpeaks, kwargs)
    ax: plt.Axes = kwargs.get("ax")
    plt.rcParams["mathtext.default"] = "regular"

    rpeaks = correct_rpeaks_for_hrv(rpeaks, sampling_rate_hz, None)
    _assert_min_rpeaks(rpeaks, 4, "hrv_frequency_plot")
    rpeaks = rpeaks["r_peak_sample"].to_numpy()

    if ax is None:
        fig, ax = plt.subplots(figsize=kwargs.get("figsize"))
    else:
        fig = ax.get_figure()

    rri, rri_time, _ = _hrv_get_rri(rpeaks, sampling_rate=sampling_rate_hz)
    rri, rri_time, fs = nk.intervals_process(
        rri, intervals_time=rri_time, interpolate=True, interpolation_rate=sampling_rate_hz
    )
    hrv = nk.hrv_frequency(rpeaks, sampling_rate_hz)
    out_bands = hrv[["HRV_ULF", "HRV_VLF", "HRV_LF", "HRV_HF", "HRV_VHF"]]
    out_bands.columns = [col.replace("HRV_", "") for col in out_bands.columns]
    _hrv_frequency_show(rri, out_bands, sampling_rate=fs, ax=ax)

    ax.set_title("Power Spectral Density (PSD)")
    ax.set_ylabel("Spectrum $[{ms}^2/Hz]$")
    ax.set_xlabel("Frequency [Hz]")

    ax.tick_params(axis="both", left=True, bottom=True)
    ax.margins(x=0)
    ax.set_ylim(0)

    fig.tight_layout()
    return fig, ax


_REMOVED_HRV_PLOT_KWARGS = ("ecg_processor", "key", "ecg_signal", "sampling_rate")


def _reject_legacy_hrv_plot_usage(func_name: str, rpeaks: object, kwargs: dict) -> None:
    """Raise a ``TypeError`` with a migration message for the removed ``EcgProcessor``-based call style."""
    from biopsykit.signals.ecg.ecg import EcgProcessor  # noqa: PLC0415

    removed = [name for name in _REMOVED_HRV_PLOT_KWARGS if name in kwargs]
    if isinstance(rpeaks, EcgProcessor) or removed:
        raise TypeError(
            f"{func_name}() no longer accepts an EcgProcessor or the arguments {list(_REMOVED_HRV_PLOT_KWARGS)}. "
            "Pass the R-peaks (r_peak_sample, rr_interval_ms) as first and 'sampling_rate_hz' as second argument "
            f"instead, e.g., {func_name}(rpeaks, sampling_rate_hz)."
        )


def _get_rr_intervals(rpeaks: pd.DataFrame, sampling_rate_hz: float, min_rpeaks: int) -> np.ndarray:
    """Return RR intervals in ms derived from the R-peak samples (validated, no missing values)."""
    rpeaks = correct_rpeaks_for_hrv(rpeaks, sampling_rate_hz, None)
    _assert_min_rpeaks(rpeaks, min_rpeaks, "HRV plot")
    return np.diff(rpeaks["r_peak_sample"].to_numpy(dtype=float)) / sampling_rate_hz * 1000
