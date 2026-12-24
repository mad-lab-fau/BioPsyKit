import pytest

from biopsykit.utils.exceptions import EcgProcessingError, InsufficientSignalDurationError


class TestInsufficientSignalDurationError:
    def test_is_value_error_not_ecg_error(self):
        assert issubclass(InsufficientSignalDurationError, ValueError)
        assert not issubclass(InsufficientSignalDurationError, EcgProcessingError)

    def test_caught_as_value_error(self):
        with pytest.raises(ValueError, match="too short"):
            raise InsufficientSignalDurationError("Signal too short.")
