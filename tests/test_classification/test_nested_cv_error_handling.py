"""Tests for error propagation when fitting one nested-CV fold."""

import pytest

from biopsykit.classification.model_selection.nested_cv import _fit_cv_obj_one_fold
from biopsykit.utils.exceptions import EcgProcessingError


class _FailingCv:
    def __init__(self, error):
        self.error = error

    def fit(self, x, y, groups=None):
        raise self.error


def _fit(error):
    return _fit_cv_obj_one_fold(_FailingCv(error), [[0]], [0], None)


class _CustomValueError(ValueError):
    pass


@pytest.mark.parametrize("error", [_CustomValueError("custom message"), EcgProcessingError("bad ecg")])
def test_other_value_errors_propagate_unchanged(error):
    with pytest.raises(ValueError) as exc_info:
        _fit(error)
    assert exc_info.value is error
    assert type(exc_info.value) is type(error)
    assert str(exc_info.value) == str(error)


def test_value_error_without_args_propagates():
    error = ValueError()
    with pytest.raises(ValueError) as exc_info:
        _fit(error)
    assert exc_info.value is error


def test_groups_are_passed_through():
    class _Cv:
        def fit(self, x, y, groups=None):
            self.groups = groups

    cv_obj = _Cv()
    assert _fit_cv_obj_one_fold(cv_obj, [[0]], [0], [1]) is cv_obj
    assert cv_obj.groups == [1]


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        ("Classification metrics can't handle a mix of multiclass and continuous targets", "regression model"),
        ("An empty dict was passed.", "No scoring metric was specified for the estimator!"),
    ],
)
def test_translated_messages_are_kept(original, expected):
    error = ValueError(original)
    with pytest.raises(ValueError, match=expected) as exc_info:
        _fit(error)
    assert exc_info.value.__cause__ is error
