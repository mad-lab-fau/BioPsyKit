"""Internal helpers to determine the name of the index level (or column) that contains the participant IDs."""

import os
import sys
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from biopsykit.utils._types_internal import _Hashable

DEFAULT_PARTICIPANT_LEVEL = "participant"
"""Default name of the index level with participant IDs."""

LEGACY_PARTICIPANT_LEVEL = "subject"
"""Former name of the index level with participant IDs, still recognized (deprecated)."""

# not resolved, because the file names of the stack frames also contain symbolic links
_PACKAGE_DIR = str(Path(__file__).parents[1]) + os.sep


def _resolve_participant_level(names: Iterable[_Hashable], participant_level: str | None = None) -> str:
    """Determine the name of the index level (or column) with participant IDs.

    Parameters
    ----------
    names : iterable of str
        available index level (or column) names
    participant_level : str, optional
        name specified by the user or ``None`` to use the default name ``participant``, or, if it is not available,
        the former default name ``subject`` (deprecated)

    Returns
    -------
    str
        ``participant_level`` if specified, otherwise the name found in ``names``. If neither ``participant`` nor
        ``subject`` are available, ``participant`` is returned, so that the validation of the caller fails with the
        expected name.

    """
    if participant_level is not None:
        return participant_level
    names = list(names)
    if DEFAULT_PARTICIPANT_LEVEL not in names and LEGACY_PARTICIPANT_LEVEL in names:
        warnings.warn(
            f"Using '{LEGACY_PARTICIPANT_LEVEL}' as default name for participant IDs is deprecated and will be removed "
            f"in a future version. Rename it to '{DEFAULT_PARTICIPANT_LEVEL}' or specify the name explicitly.",
            DeprecationWarning,
            stacklevel=_external_stacklevel(),
        )
        return LEGACY_PARTICIPANT_LEVEL
    return DEFAULT_PARTICIPANT_LEVEL


def _get_participant_level(data: Any, participant_level: str | None = None) -> str:
    """Determine the name of the index level with participant IDs of a dataframe.

    Other types do not raise an error, so that the validation of the caller can report the wrong type.
    """
    names = data.index.names if isinstance(data, pd.DataFrame) else []
    return _resolve_participant_level(names, participant_level)


def _external_stacklevel() -> int:
    """Return the ``stacklevel`` (for the calling function) of the first frame outside of BioPsyKit.

    ``DeprecationWarning`` is only shown by default if it is attributed to user code.
    """
    frame = sys._getframe(1)
    level = 1
    while frame.f_back is not None and frame.f_code.co_filename.startswith(_PACKAGE_DIR):
        frame = frame.f_back
        level += 1
    return level
