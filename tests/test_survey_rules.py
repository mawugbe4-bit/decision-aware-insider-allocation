"""Consent first, then the agreement measures."""
import numpy as np
import pandas as pd
import pytest

from common import load_config
from survey_rules import apply_consent, item_cvi, kendall_w, weighted_kappa


def answers():
    df = pd.DataFrame({"expert": ["a", "b", "c"], "value": [1, 2, 3], "share6": [1, 0, np.nan]})
    for i in range(1, 6):
        df[f"consent{i}"] = 1
    return df


def test_a_row_without_all_five_boxes_is_dropped():
    df = answers()
    df.loc[1, "consent4"] = 0
    kept, dropped = apply_consent(df, load_config())
    assert dropped == 1 and list(kept["expert"]) == ["a", "c"]


def test_an_empty_consent_box_counts_as_not_ticked():
    df = answers()
    df["consent2"] = df["consent2"].astype(float)
    df.loc[0, "consent2"] = np.nan
    kept, dropped = apply_consent(df, load_config())
    assert dropped == 1 and "a" not in set(kept["expert"])


def test_the_sharing_box_never_removes_a_row():
    kept, dropped = apply_consent(answers(), load_config())
    assert dropped == 0 and list(kept["share6"]) == [1, 0, 0]


def test_a_file_without_consent_columns_is_refused():
    with pytest.raises(SystemExit):
        apply_consent(answers().drop(columns="consent5"), load_config())


def test_content_validity_by_hand():
    df = pd.DataFrame({"item": ["q1"] * 4 + ["q2"] * 4, "relevance": [4, 3, 4, 2, 1, 2, 3, 4]})
    items, s_cvi = item_cvi(df)
    assert list(items["i_cvi"]) == [0.75, 0.5]
    assert s_cvi == 0.625


def test_kendall_w_limits():
    same = np.array([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]])
    assert kendall_w(same) == pytest.approx(1.0)
    opposite = np.array([[1, 2, 3, 4], [4, 3, 2, 1]])
    assert kendall_w(opposite) == pytest.approx(0.0)


def test_weighted_kappa_limits():
    a = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
    assert weighted_kappa(a, a, [1, 2, 3, 4, 5]) == pytest.approx(1.0)
    assert weighted_kappa(a, a[::-1], [1, 2, 3, 4, 5]) < 0
