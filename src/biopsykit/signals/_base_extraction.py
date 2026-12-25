from typing import Literal, get_args

import pandas as pd
from tpcp import Algorithm

HANDLE_MISSING_EVENTS = Literal["raise", "warn", "ignore"]


def _check_handle_missing_events(value: object, name: str = "handle_missing_events") -> str:
    """Return ``value`` if it is a valid ``handle_missing_events`` policy, else raise ``ValueError``.

    Safe for any object (``None``, ``pd.NA``, lists, arrays): only the strings ``"raise"``, ``"warn"`` and
    ``"ignore"`` are valid, and no comparison with other objects is made.
    """
    valid = get_args(HANDLE_MISSING_EVENTS)
    if not isinstance(value, str) or value not in valid:
        raise ValueError(f"Invalid value {value!r} for '{name}'. Must be one of {valid}.")
    return value


class CanHandleMissingEventsMixin(Algorithm):
    def __init__(self, handle_missing_events: HANDLE_MISSING_EVENTS = "warn"):
        """Mixin class to handle missing events in the input dataframes.

        Parameters
        ----------
        handle_missing_events : one of {"warn", "raise", "ignore"}, optional
            How to handle missing data in the input dataframes. If "warn", a warning is raised if missing data is found.
            If "raise", an exception is raised if missing data is found. If "ignore", missing data is ignored.
            Default: "warn"

        """
        self.handle_missing_events = handle_missing_events

    def _check_valid_missing_handling(self):
        _check_handle_missing_events(self.handle_missing_events)


class BaseExtraction(Algorithm):
    """Base class which defines the interface for all fiducial point extraction algorithms.

    Results:
        points_ : saves positions of extracted points in pd.DataFrame
    """

    _action_methods = "extract"

    # results
    points_: pd.DataFrame
