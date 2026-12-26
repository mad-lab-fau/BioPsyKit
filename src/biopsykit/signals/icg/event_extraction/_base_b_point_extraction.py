from biopsykit.signals._base_extraction import BaseExtraction
from biopsykit.signals._heartbeat_alignment import _align_to_heartbeat_ids

__all__ = ["BaseBPointExtraction", "bpoint_algo_docfiller"]

from biopsykit.utils._docutils import make_filldoc
from biopsykit.utils.dtypes import (
    BPointDataFrame,
    CPointDataFrame,
    HeartbeatSegmentationDataFrame,
    IcgDerivativeDataFrame,
)

bpoint_algo_docfiller = make_filldoc(
    {
        "base_parameters": """
        handle_missing_events : one of {"warn", "raise", "ignore"}, optional
            How to handle failing event extraction. Must be one of:

            - ``"warn"``: issue a warning and set the event to NaN,
            - ``"raise"``: raise an ``EventExtractionError``, or
            - ``"ignore"``: continue silently.

            Default: ``"warn"``.
        """,
        "base_attributes": """
        Attributes
        ----------
        points_ : :class:`~biopsykit.utils.dtypes.BPointDataFrame`
            DataFrame containing the extracted B-points. Each row contains the B-point location
            (in samples from beginning of signal) for each heartbeat, index functions as id of heartbeat.
            B-point locations can be NaN if no B-points were detected for certain heartbeats.
        """,
    }
)


class BaseBPointExtraction(BaseExtraction):
    """Base class for B-point extraction algorithms."""

    points_: BPointDataFrame

    def extract(
        self,
        *,
        icg: IcgDerivativeDataFrame,
        heartbeats: HeartbeatSegmentationDataFrame,
        c_points: CPointDataFrame,
        sampling_rate_hz: float | None,
    ):
        raise NotImplementedError("This is an abstract method and needs to be implemented in a subclass.")

    @staticmethod
    def _align_c_points(heartbeats: HeartbeatSegmentationDataFrame, c_points: CPointDataFrame) -> CPointDataFrame:
        """Validate beat identity and align C-points to chronological heartbeat order.

        Raises
        ------
        ValidationError
            If heartbeat IDs are duplicated or the two event tables contain different heartbeat IDs.

        """
        return _align_to_heartbeat_ids(heartbeats, c_points, reference_name="heartbeats", other_name="c_points")
