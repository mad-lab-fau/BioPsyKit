"""Shared validation of heartbeat identity for tables that are related by their ``heartbeat_id`` labels."""

import pandas as pd

from biopsykit.utils.exceptions import ValidationError

__all__ = ["_align_to_heartbeat_ids", "_format_heartbeat_ids"]


def _format_heartbeat_ids(index: pd.Index, max_ids: int = 10) -> str:
    """Format heartbeat ids for messages, showing at most ``max_ids`` ids."""
    ids = [str(heartbeat_id) for heartbeat_id in index[:max_ids]]
    if len(index) > max_ids:
        ids.append("...")
    return "[" + ", ".join(ids) + "]"


def _count_missing_ids(index: pd.Index) -> int:
    """Count heartbeat IDs that are missing (NaN, NA, NaT, None; in any level of a MultiIndex)."""
    return int(index.to_frame(index=False).isna().any(axis=1).sum())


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
        n_missing = _count_missing_ids(table.index)
        if n_missing > 0:
            raise ValidationError(
                f"{name} must not have missing heartbeat IDs, but {n_missing} heartbeat ID(s) are missing."
            )
    for name, table in ((reference_name, reference), (other_name, other)):
        if not table.index.is_unique:
            duplicates = table.index[table.index.duplicated()].unique()
            raise ValidationError(
                f"{name} must have unique heartbeat IDs, but the following heartbeat IDs are duplicated: "
                f"{_format_heartbeat_ids(duplicates)}."
            )
    missing = reference.index[~reference.index.isin(other.index)]
    extra = other.index[~other.index.isin(reference.index)]
    if len(missing) > 0 or len(extra) > 0:
        dtype_hint = ""
        if reference.index.dtype != other.index.dtype:
            dtype_hint = (
                f" The heartbeat ID dtypes differ ({reference_name}: {reference.index.dtype}, "
                f"{other_name}: {other.index.dtype}), so IDs that print alike (e.g., 0 and '0') do not match."
            )
        raise ValidationError(
            f"{reference_name} and {other_name} must contain the same heartbeat IDs. "
            f"Missing in {other_name}: {_format_heartbeat_ids(missing)}; "
            f"additional in {other_name}: {_format_heartbeat_ids(extra)}."
            f"{dtype_hint}"
        )
    return other.reindex(reference.index)
