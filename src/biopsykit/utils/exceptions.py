"""A set of custom exceptions."""

__all__ = [
    "DataFrameTransformationError",
    "EcgProcessingError",
    "EventExtractionError",
    "FeatureComputationError",
    "FileExtensionError",
    "InsufficientRPeaksError",
    "InsufficientSignalDurationError",
    "ValidationError",
    "ValueRangeError",
]


class ValidationError(ValueError):
    """An error indicating that data-object does not comply with the guidelines.

    Derives from :class:`ValueError`, so invalid input (wrong type, columns, dtypes, or index) can be caught with
    ``except ValueError``.
    """


class FileExtensionError(Exception):
    """An error indicating that the file name has the wrong file extension."""


class DataFrameTransformationError(Exception):
    """An error indicating that dataframe transformation failed."""


class ValueRangeError(Exception):
    """An error indicating that scores are not in the expected range."""


class FeatureComputationError(Exception):
    """An error indicating that feature computation failed."""


class EcgProcessingError(ValueError):
    """An error indicating that ECG processing failed or that the ECG input is invalid.

    Derives from :class:`ValueError`, so invalid ECG input (e.g., a missing, invalid, or conflicting sampling rate)
    can be caught with ``except ValueError``.
    """


class InsufficientRPeaksError(EcgProcessingError, ValueError):
    """An error indicating that too few R-peaks are available for an ECG processing step.

    Too few R-peaks are invalid input for steps that consume R-peaks (outlier detection and correction, HRV
    extraction, and the ECG processing pipeline). The error derives from :class:`EcgProcessingError` and
    :class:`ValueError`, so callers can handle it with either.
    """


class InsufficientSignalDurationError(ValueError):
    """An error indicating that a signal is too short for a processing step.

    Raised when a signal has fewer samples than the minimum duration a preprocessing or extraction step requires
    (e.g., filter padding). Signals that are long enough but contain missing values are not affected; missing data
    propagates as NaN. The error derives from :class:`ValueError`, so callers can handle it with ``except ValueError``.
    """


class EventExtractionError(Exception):
    """An error indicating that event extraction failed."""
