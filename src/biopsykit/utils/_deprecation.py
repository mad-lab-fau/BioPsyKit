"""Internal helpers for deprecating public names."""

import sys
import warnings
from collections.abc import Callable, Mapping
from typing import Any


def _renamed_attribute_getter(module_name: str, renamed: Mapping[str, str]) -> Callable[[str], Any]:
    """Create a module-level ``__getattr__`` that keeps the former names of renamed attributes available.

    The former name resolves to the same object as the new name (so, e.g., ``isinstance`` checks and unpickling keep
    working) and emits a ``FutureWarning``.

    Parameters
    ----------
    module_name : str
        name of the module that contains the renamed attributes (``__name__``)
    renamed : dict
        mapping of former names to new names

    Returns
    -------
    callable
        function to be assigned to ``__getattr__`` of the module

    """

    def __getattr__(name: str) -> Any:  # noqa: N807
        if name not in renamed:
            raise AttributeError(f"module {module_name!r} has no attribute {name!r}")
        new_name = renamed[name]
        warnings.warn(
            f"`{name}` was renamed to `{new_name}`. The old name is deprecated and will be removed in a future "
            f"version, use `{module_name}.{new_name}` instead.",
            FutureWarning,
            stacklevel=2,
        )
        return getattr(sys.modules[module_name], new_name)

    return __getattr__
