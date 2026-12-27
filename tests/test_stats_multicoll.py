import numpy as np
import pandas as pd
import pytest

from biopsykit.stats.multicoll import remove_multicollinearity_correlation


@pytest.mark.parametrize("factor", [1.0, 2.0, -1.0])
def test_remove_multicollinearity_perfect_correlation(factor):
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    data = pd.DataFrame({"a": a, "b": factor * a, "c": [2.0, 1.0, 5.0, 3.0, 4.0]})

    result = remove_multicollinearity_correlation(data)

    # |corr(a, b)| = 1 and |corr(a, c)| = 0.6
    pd.testing.assert_frame_equal(result, data[["a", "c"]])
