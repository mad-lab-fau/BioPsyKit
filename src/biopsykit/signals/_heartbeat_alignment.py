"""Shared validation of heartbeat identity for tables that are related by their ``heartbeat_id`` labels."""

import pandas as pd

from biopsykit.utils.exceptions import ValidationError

__all__ = ["_align_to_heartbeat_ids"]


def _format_ids(ids: pd.Index, max_ids: int = 10) -> str:
    shown = [str(i) for i in ids[:max_ids]]
    if len(ids) > max_ids:
        shown.append("...")
    return "[" + ", ".join(shown) + "]"


def _align_to_heartbeat_ids(
    reference: pd.DataFrame, other: pd.DataFrame, *, reference_name: str, other_name: str
) -> pd.DataFrame:
    """Validate that two tables describe the same heartbeats and return ``other`` in the row order of ``reference``.

    Rows are matched by their heartbeat IDs (the index labels), never by their position.

    Parameters
    ----------
    reference : :class:`~pandas.DataFrame`
        Table that defines the heartbeats and their order (e.g., the heartbeat segmentation)
    other : :class:`~pandas.DataFrame`
        Table with one row per heartbeat that is aligned to ``reference``
    reference_name, other_name : str
        Names of the tables used in error messages

    Returns
    -------
    :class:`~pandas.DataFrame`
        ``other`` reordered to the index of ``reference``

    Raises
    ------
    ValidationError
        If the heartbeat IDs of one of the tables are not unique, or if the tables do not contain exactly the same
        heartbeat IDs (missing or additional IDs)

    """
    for name, table in ((reference_name, reference), (other_name, other)):
        if not table.index.is_unique:
            duplicates = table.index[table.index.duplicated()].unique()
            raise ValidationError(
                f"{name} must have unique heartbeat IDs, but the following heartbeat IDs are duplicated: "
                f"{_format_ids(duplicates)}."
            )
    missing = reference.index[~reference.index.isin(other.index)]
    extra = other.index[~other.index.isin(reference.index)]
    if len(missing) > 0 or len(extra) > 0:
        raise ValidationError(
            f"{reference_name} and {other_name} must contain the same heartbeat IDs. "
            f"Missing in {other_name}: {_format_ids(missing)}; additional in {other_name}: {_format_ids(extra)}."
        )
    return other.reindex(reference.index)
