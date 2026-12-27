import pandas as pd
import pytest

from biopsykit.utils.data_processing import exclude_subjects


@pytest.mark.parametrize(
    "index",
    [
        pd.Index(["Vp01", "Vp02", "Vp03"], name="participant"),
        pd.MultiIndex.from_product([["Vp01", "Vp02", "Vp03"], ["S1", "S2"]], names=["participant", "sample"]),
    ],
    ids=["index", "multiindex"],
)
def test_exclude_subjects_with_unknown_id(index):
    data = pd.DataFrame({"value": range(len(index))}, index=index)

    with pytest.warns(UserWarning, match="Not all subjects"):
        result = exclude_subjects(["Vp01", "Vp99"], data=data)

    assert result.index.get_level_values("participant").unique().tolist() == ["Vp02", "Vp03"]
