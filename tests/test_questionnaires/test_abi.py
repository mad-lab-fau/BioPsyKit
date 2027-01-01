import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from biopsykit.questionnaires import abi, abi_ms


def _binary_responses(n_items):
    # Row i endorses only item i. The two extra rows exercise both scoring limits.
    return pd.DataFrame(
        np.vstack((np.zeros(n_items), np.eye(n_items), np.ones(n_items))),
        index=pd.Index(range(n_items + 2), name="response"),
        columns=[f"item_{i}" for i in range(1, n_items + 1)],
    )


def test_abi_item_assignments_and_complete_response_counts():
    # BioPsyKit's 80-item order, expressed as absolute positions for each threat and strategy.
    # Spaderna et al. (2024), p. 5, use 0 = no and 1 = yes for physical threat.
    responses = _binary_responses(80)
    expected = pd.DataFrame(
        0.0,
        index=responses.index,
        columns=["ABI_KOV_T", "ABI_VIG_T", "ABI_KOV_P", "ABI_VIG_P", "ABI_KOV_E", "ABI_VIG_E"],
    )
    expected.loc[[12, 13, 17, 18, 19, 31, 34, 35, 38, 40, 52, 53, 55, 56, 57, 72, 74, 76, 78, 80], "ABI_KOV_P"] = 1
    expected.loc[[11, 14, 15, 16, 20, 32, 33, 36, 37, 39, 51, 54, 58, 59, 60, 71, 73, 75, 77, 79], "ABI_VIG_P"] = 1
    expected.loc[[2, 3, 6, 8, 10, 22, 24, 25, 27, 29, 43, 44, 45, 49, 50, 61, 65, 66, 67, 69], "ABI_KOV_E"] = 1
    expected.loc[[1, 4, 5, 7, 9, 21, 23, 26, 28, 30, 41, 42, 46, 47, 48, 62, 63, 64, 68, 70], "ABI_VIG_E"] = 1
    expected["ABI_KOV_T"] = expected["ABI_KOV_P"] + expected["ABI_KOV_E"]
    expected["ABI_VIG_T"] = expected["ABI_VIG_P"] + expected["ABI_VIG_E"]
    expected.loc[81] = [40, 40, 20, 20, 20, 20]

    scores = abi(responses + 1)
    assert_frame_equal(scores - [40, 40, 20, 20, 20, 20], expected)


def test_abi_ms_item_assignments_and_complete_response_counts():
    # Sturmbauer et al. (2019), p. 257 and Table 2, p. 260. Each strategy has four items per situation.
    responses = _binary_responses(32)
    expected = pd.DataFrame(
        0.0,
        index=responses.index,
        columns=[
            "ABI_MS_KOV1",
            "ABI_MS_KOV2",
            "ABI_MS_KOV3",
            "ABI_MS_KOV4",
            "ABI_MS_VIG1",
            "ABI_MS_VIG2",
            "ABI_MS_VIG3",
            "ABI_MS_VIG4",
            "ABI_MS_KOV",
            "ABI_MS_VIG",
        ],
    )
    expected.loc[[1, 4, 5, 7], ["ABI_MS_KOV1", "ABI_MS_KOV"]] = 1
    expected.loc[[9, 11, 14, 16], ["ABI_MS_KOV2", "ABI_MS_KOV"]] = 1
    expected.loc[[17, 19, 21, 23], ["ABI_MS_KOV3", "ABI_MS_KOV"]] = 1
    expected.loc[[25, 27, 28, 31], ["ABI_MS_KOV4", "ABI_MS_KOV"]] = 1
    expected.loc[[2, 3, 6, 8], ["ABI_MS_VIG1", "ABI_MS_VIG"]] = 1
    expected.loc[[10, 12, 13, 15], ["ABI_MS_VIG2", "ABI_MS_VIG"]] = 1
    expected.loc[[18, 20, 22, 24], ["ABI_MS_VIG3", "ABI_MS_VIG"]] = 1
    expected.loc[[26, 29, 30, 32], ["ABI_MS_VIG4", "ABI_MS_VIG"]] = 1
    expected.loc[33] = [4, 4, 4, 4, 4, 4, 4, 4, 16, 16]

    scores = abi_ms(responses + 1)
    assert_frame_equal(scores - [4, 4, 4, 4, 4, 4, 4, 4, 16, 16], expected)
