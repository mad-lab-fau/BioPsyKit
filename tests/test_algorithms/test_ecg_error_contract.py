"""Uniform error contract of the ECG processing steps.

Every invalid-input error is a ``ValueError``; the exact class depends on the cause (see the CHANGELOG).
"""

import pytest

from biopsykit.utils import exceptions
from biopsykit.utils.exceptions import (
    EcgProcessingError,
    InsufficientRPeaksError,
    InsufficientSignalDurationError,
    ValidationError,
)


def test_exception_hierarchy():
    assert issubclass(ValidationError, ValueError)
    assert issubclass(EcgProcessingError, ValueError)
    assert issubclass(InsufficientRPeaksError, EcgProcessingError)
    assert issubclass(InsufficientSignalDurationError, ValueError)
    assert not issubclass(InsufficientSignalDurationError, EcgProcessingError)
    assert not issubclass(ValidationError, EcgProcessingError)


@pytest.mark.parametrize("name", ["InsufficientRPeaksError", "InsufficientSignalDurationError", "ValidationError"])
def test_exceptions_exported(name):
    assert name in exceptions.__all__
