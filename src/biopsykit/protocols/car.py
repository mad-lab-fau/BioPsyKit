"""Module representing the Cortisol Awakening Response (CAR) protocol."""

import matplotlib.pyplot as plt

from biopsykit.plotting import lineplot
from biopsykit.protocols import BaseProtocol
from biopsykit.protocols.plotting import _saliva_labels_without_unit
from biopsykit.saliva.utils import _prepare_sample_order
from biopsykit.utils.dtypes import is_saliva_raw_dataframe

_DEFAULT_CAR_YLABEL = r"Cortisol [nmol/l]"


class CAR(BaseProtocol):
    """Class representing psychological protocols for assessing the cortisol awakening response (CAR)."""

    def __init__(self, name: str | None = None, **kwargs):
        """Class representing psychological protocols for assessing the cortisol awakening response (CAR).

        Parameters
        ----------
        name : str, optional
            name of CAR study or ``None`` to use default name ("CAR"). Default: ``None``
        **kwargs
            additional parameters to be passed to ``CAR`` and its superclass, ``BaseProtocol``, such as:

            * ``car_saliva_plot_params``: parameters to style :meth:`~biopsykit.protocols.CAR.car_saliva_plot`

        """
        if name is None:
            name = "CAR"

        car_saliva_plot_params = {"xlabel": "Time after Awakening [min]", "ylabel": _DEFAULT_CAR_YLABEL}
        car_saliva_plot_params.update(kwargs.pop("car_saliva_plot_params", {}))
        self.car_plot_params = car_saliva_plot_params
        """Plot parameters to style :meth:`~biopsykit.protocols.CAR.car_saliva_plot`."""

        super().__init__(name, **kwargs)

    def car_saliva_plot(self, saliva_type: str | None = "cortisol", **kwargs) -> tuple[plt.Figure, plt.Axes]:
        """Plot CAR saliva data as lineplot.

        Parameters
        ----------
        saliva_type : str, optional
            type of saliva data to plot. Default: ``cortisol``
        **kwargs : optional arguments to be passed to :func:`~biopsykit.plotting.lineplot`


        Returns
        -------
        fig : :class:`~matplotlib.figure.Figure`
            figure object
        ax : :class:`~matplotlib.axes.Axes`
            axes object


        See Also
        --------
        :func:`~biopsykit.plotting.lineplot`
            draw line plot with error bars

        """
        data = self.saliva_data[saliva_type]
        is_saliva_raw_dataframe(data, saliva_type, participant_level=self.participant_level)

        stored_order = getattr(self, "_saliva_sample_order", {}).get(saliva_type)
        requested_order = kwargs.pop("order", stored_order)
        data, labels = _prepare_sample_order(data, requested_order)
        kwargs["order"] = list(labels)
        times = kwargs.pop("sample_times", None)
        if times is None:
            times = self.sample_times[saliva_type]
            if stored_order is not None:
                by_label = dict(zip(stored_order, times, strict=True))
                times = [by_label[label] for label in labels]
        kwargs.setdefault("x", "sample")
        kwargs.setdefault("y", saliva_type)
        kwargs.setdefault("xticklabels", times)
        if len(data.index.get_level_values(kwargs.get("x")).unique()) != len(kwargs.get("xticklabels")):
            raise ValueError(
                "If samples have individual sample times for each subject, sample times for plotting must "
                "explicitly be provided by the 'sample_times' argument!"
            )
        plot_params = dict(self.car_plot_params)
        if saliva_type in _saliva_labels_without_unit and plot_params.get("ylabel") == _DEFAULT_CAR_YLABEL:
            # the default label only fits cortisol
            plot_params["ylabel"] = kwargs.get("ylabel", _saliva_labels_without_unit[saliva_type])
        kwargs.update(plot_params)
        return lineplot(data, **kwargs)
