import warnings
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from biopsykit.metadata import bmi
from biopsykit.questionnaires import pss
from biopsykit.questionnaires.utils import compute_scores, invert
from biopsykit.utils._datatype_validation_helper import _assert_num_columns, _assert_value_range
from biopsykit.utils.exceptions import ValidationError, ValueRangeError

SCORE_RANGE = [0, 3]


def _pss_items(values) -> pd.DataFrame:
    return pd.DataFrame(values, columns=[f"PSS_{i:02d}" for i in range(1, 11)], dtype=float)


class TestAssertValueRangeMissingData:
    @pytest.mark.parametrize(
        "data",
        [
            pd.DataFrame([[np.nan]]),
            pd.DataFrame([[np.nan, np.nan], [np.nan, np.nan]]),
            pd.Series([np.nan, np.nan]),
            pd.DataFrame({"a": pd.array([pd.NA, pd.NA], dtype="Int64")}),
            pd.DataFrame({"a": pd.array([pd.NA, pd.NA], dtype="Float64")}),
            pd.DataFrame({"a": pd.Series([None, None], dtype=object)}),
            pd.DataFrame({"a": pd.Series([pd.NA, np.nan], dtype=object)}),
            pd.DataFrame(columns=["a", "b"], dtype=float),
        ],
        ids=["single-nan", "table-nan", "series-nan", "Int64-NA", "Float64-NA", "None", "object-NA", "empty"],
    )
    def test_entirely_missing_data_is_valid_without_warning(self, data):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert _assert_value_range(data, SCORE_RANGE) is True

    def test_missing_participant_row_and_subscale_column_are_valid(self):
        data = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.nan] * 3, "c": [0.0, np.nan, 2.0]})
        assert _assert_value_range(data, SCORE_RANGE) is True

    def test_nullable_integers_with_missing_values(self):
        data = pd.DataFrame({"a": pd.array([0, pd.NA, 3], dtype="Int64")})
        assert _assert_value_range(data, SCORE_RANGE) is True
        data = pd.DataFrame({"a": pd.array([0, pd.NA, 4], dtype="Int64")})
        with pytest.raises(ValueRangeError):
            _assert_value_range(data, SCORE_RANGE)

    @pytest.mark.parametrize("value", [0, 0.0, 3, 3.0])
    def test_zero_and_boundary_values_are_valid(self, value):
        assert _assert_value_range(pd.DataFrame([[value, np.nan]]), SCORE_RANGE) is True

    @pytest.mark.parametrize("value", [-1, 3.5, 4, -0.001])
    def test_observed_out_of_range_item_raises_despite_missing_values(self, value):
        data = pd.DataFrame([[1.0, np.nan], [np.nan, np.nan], [value, 2.0]])
        with pytest.raises(ValueRangeError, match="out of the expected range"):
            _assert_value_range(data, SCORE_RANGE)
        assert _assert_value_range(data, SCORE_RANGE, raise_exception=False) is False

    @pytest.mark.parametrize("value", [np.inf, -np.inf])
    def test_infinite_values_are_rejected(self, value):
        data = pd.DataFrame([[1.0, np.nan], [value, 2.0]])
        with pytest.raises(ValueRangeError, match="not finite"):
            _assert_value_range(data, SCORE_RANGE)
        assert _assert_value_range(data, SCORE_RANGE, raise_exception=False) is False

    @pytest.mark.parametrize(
        "data",
        [
            pd.DataFrame({"a": ["1", "2"]}),
            pd.DataFrame({"a": pd.Series(["1", np.nan], dtype=object), "b": [1.0, 2.0]}),
            pd.DataFrame({"a": pd.Series([1, "2"], dtype=object)}),
            pd.DataFrame({"a": pd.array(["1", pd.NA], dtype="string")}),
            pd.Series(["a", 1]),
        ],
        ids=["numeric-strings", "string-with-nan", "mixed-object", "string-dtype", "series"],
    )
    def test_non_numeric_values_are_rejected_not_converted(self, data):
        original = data.copy()
        with pytest.raises(ValueRangeError, match="numeric"):
            _assert_value_range(data, SCORE_RANGE)
        assert _assert_value_range(data, SCORE_RANGE, raise_exception=False) is False
        if isinstance(data, pd.Series):
            pd.testing.assert_series_equal(data, original)
        else:
            pd.testing.assert_frame_equal(data, original)

    def test_object_column_with_numbers_is_valid_and_untouched(self):
        data = pd.DataFrame({"a": pd.Series([1, 2.5, np.int64(3), None, pd.NA], dtype=object)})
        original = data.copy()
        assert _assert_value_range(data, SCORE_RANGE) is True
        pd.testing.assert_frame_equal(data, original)

    def test_decimal_values_are_supported_with_exact_boundaries(self):
        def frame(*values):
            return pd.DataFrame({"a": pd.Series(values, dtype=object)})

        assert _assert_value_range(frame(Decimal(0), Decimal("1.5"), Decimal(3), np.nan, None), SCORE_RANGE) is True
        assert _assert_value_range(frame(Decimal("NaN"), np.nan), SCORE_RANGE) is True
        assert _assert_value_range(frame(Decimal("3"), 2.5, 1), [0, Decimal("3")]) is True
        # float(Decimal("3.0000000000000000001")) == 3.0, an exact comparison must still reject it
        for outside in (Decimal("3.0000000000000000001"), Decimal("-0.0000000000000000001")):
            with pytest.raises(ValueRangeError, match="out of the expected range"):
                _assert_value_range(frame(Decimal(1), outside), SCORE_RANGE)
            assert _assert_value_range(frame(outside), SCORE_RANGE, raise_exception=False) is False
        with pytest.raises(ValueRangeError, match="not finite"):
            _assert_value_range(frame(Decimal("Infinity"), Decimal(1)), SCORE_RANGE)
        assert _assert_value_range(frame(Decimal("-Infinity")), SCORE_RANGE, raise_exception=False) is False
        assert _assert_value_range(frame(Decimal("1e999")), [0, Decimal("1e999")]) is True

    def test_decimal_input_is_untouched(self):
        data = pd.DataFrame({"a": pd.Series([Decimal("1.10"), np.nan], dtype=object)})
        original = data.copy()
        assert _assert_value_range(data, SCORE_RANGE) is True
        pd.testing.assert_frame_equal(data, original)
        assert isinstance(data.iloc[0, 0], Decimal)

    @pytest.mark.parametrize(
        "data",
        [
            pd.DataFrame({"a": [1 + 2j, 1 + 0j]}),
            pd.DataFrame({"a": [1 + 0j, np.nan]}),
            pd.DataFrame({"a": pd.Series([1 + 2j, 1.0], dtype=object)}),
            pd.Series([2j]),
        ],
        ids=["complex128", "complex128-real-part-valid", "complex-object", "series"],
    )
    def test_complex_values_are_rejected_without_truncation(self, data):
        original = data.copy()
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no ComplexWarning from silently discarding the imaginary part
            with pytest.raises(ValueRangeError, match="real numbers|numeric"):
                _assert_value_range(data, SCORE_RANGE)
            assert _assert_value_range(data, SCORE_RANGE, raise_exception=False) is False
        if isinstance(data, pd.Series):
            pd.testing.assert_series_equal(data, original)
        else:
            pd.testing.assert_frame_equal(data, original)

    def test_shape_validation_is_separate(self):
        data = pd.DataFrame([[np.nan, np.nan]])
        assert _assert_value_range(data, SCORE_RANGE) is True
        with pytest.raises(ValidationError, match="number of columns"):
            _assert_num_columns(data, 10)


class TestMissingDataInQuestionnaires:
    def test_pss_entirely_missing_table_is_nan(self):
        data = _pss_items(np.full((2, 10), np.nan))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = pss(data)
        assert result.shape == (2, 3)
        assert result.isna().all().all()

    def test_pss_missing_row_does_not_change_other_rows(self):
        valid = np.array([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4]], dtype=float)
        with_missing = _pss_items(np.vstack([valid, np.full((1, 10), np.nan)]))
        result = pss(with_missing)
        expected = pss(_pss_items(valid))
        pd.testing.assert_frame_equal(result.iloc[[0]], expected)
        assert result.iloc[1].isna().all()

    def test_pss_missing_subscale_is_nan_other_subscale_kept(self):
        values = np.array([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4]], dtype=float)
        data = _pss_items(values)
        data.loc[:, ["PSS_04", "PSS_05", "PSS_07", "PSS_08"]] = np.nan  # items of the self-efficacy subscale
        result = pss(data)
        expected = pd.DataFrame({"PSS_Helpless": [10.0], "PSS_SelfEff": [np.nan], "PSS_Total": [10.0]})
        pd.testing.assert_frame_equal(result, expected)

    def test_pss_zero_is_valid_and_out_of_range_item_is_rejected(self):
        data = _pss_items(np.zeros((1, 10)))
        result = pss(data)  # reverse-coded items of the self-efficacy subscale give 4 * 4 = 16
        assert result.iloc[0].tolist() == [0.0, 16.0, 16.0]
        data.iloc[0, 3] = np.nan
        data.iloc[0, 0] = 5
        with pytest.raises(ValueRangeError):
            pss(data)

    def test_pss_infinite_item_is_rejected(self):
        data = _pss_items(np.ones((1, 10)))
        data.iloc[0, 2] = np.inf
        with pytest.raises(ValueRangeError, match="not finite"):
            pss(data)

    def test_pss_wrong_number_of_columns_still_raises_validation_error(self):
        with pytest.raises(ValidationError):
            pss(pd.DataFrame(np.full((2, 9), np.nan)))

    def test_compute_scores_entirely_missing_table(self):
        data = _pss_items(np.full((2, 10), np.nan))
        result = compute_scores(data, {"PSS": list(data.columns)})
        assert result.isna().all().all()

    @pytest.mark.parametrize("data", [pd.Series([np.nan, np.nan]), pd.DataFrame({"a": [np.nan, np.nan]})])
    def test_invert_entirely_missing_data_stays_missing(self, data):
        result = invert(data, score_range=SCORE_RANGE)
        assert result.isna().all().all()

    def test_bmi_missing_weight_and_height_give_nan(self):
        data = pd.DataFrame({"weight": [70.0, np.nan, np.nan], "height": [175.0, 180.0, np.nan]})
        result = bmi(data)
        assert result["BMI"].round(2).tolist()[0] == 22.86
        assert result["BMI"].iloc[1:].isna().all()
        with pytest.raises(ValueRangeError):
            bmi(pd.DataFrame({"weight": [np.nan, 5.0], "height": [np.nan, 175.0]}))

    def test_pss_numeric_strings_are_rejected(self):
        data = _pss_items(np.ones((1, 10))).astype(str)
        original = data.copy()
        with pytest.raises(ValueRangeError, match="numeric"):
            pss(data)
        pd.testing.assert_frame_equal(data, original)
