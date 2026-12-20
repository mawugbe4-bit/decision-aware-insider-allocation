"""The import step copies values, changes only what the codebook lists, and refuses bad files."""
import pandas as pd
import pytest

from conftest import load_script

imp = load_script("import_form_export")


def consent(n, share="No"):
    return {**{f"consent{i}": ["Yes"] * n for i in range(1, 6)}, "share6": [share] * n}


def test_cvi_wide_to_long(tmp_path, monkeypatch):
    monkeypatch.setattr(imp, "ROOT", tmp_path)
    src = tmp_path / "cvi.csv"
    pd.DataFrame({"panel_code": ["E01", "E02"], "C01": [4, 3], "C02": [2, 4], "C01_clear": ["Yes", "No"],
                  "attention1": [2, 2], **consent(2)}).to_csv(src, index=False)
    out, people, rows = imp.cvi(src)
    d = pd.read_csv(out)
    assert people == 2 and rows == 4
    assert set(d["item"]) == {"C01", "C02"} and d["consent1"].eq(1).all()
    assert d.loc[(d.expert == "E02") & (d.item == "C02"), "relevance"].item() == 4


def test_panel_rounds_and_effect_shares(tmp_path, monkeypatch):
    monkeypatch.setattr(imp, "ROOT", tmp_path)
    src = tmp_path / "r1.csv"
    pd.DataFrame({"panel_code": ["P01"], "access_review__cost": [90], "access_review__effect_s1": [25],
                  "all__review_capacity": [12], "access_review__comment": ["fine"], **consent(1)}).to_csv(src, index=False)
    imp.panel(src, 1)
    out, _, _ = imp.panel(src, 2)
    imp.panel(src, 2)                                   # importing round 2 again replaces it, never doubles it
    d = pd.read_csv(out)
    assert sorted(d["round"].unique()) == [1, 2] and len(d) == 6
    assert d.loc[d.parameter == "effect_s1", "value"].eq(0.25).all()
    assert d.loc[d.parameter == "cost", "value"].eq(90).all()
    assert "comment" not in set(d["parameter"])


def test_panel_refuses_effect_above_100(tmp_path, monkeypatch):
    monkeypatch.setattr(imp, "ROOT", tmp_path)
    src = tmp_path / "r1.csv"
    pd.DataFrame({"panel_code": ["P01"], "dlp__effect_s2": [150], **consent(1)}).to_csv(src, index=False)
    with pytest.raises(SystemExit):
        imp.panel(src, 1)


def test_duplicate_codes_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(imp, "ROOT", tmp_path)
    src = tmp_path / "cvi.csv"
    pd.DataFrame({"panel_code": ["E01", "E01"], "C01": [4, 3], **consent(2)}).to_csv(src, index=False)
    with pytest.raises(SystemExit):
        imp.cvi(src)


def test_ratings_join_the_key_and_keep_blanks(tmp_path, monkeypatch):
    monkeypatch.setattr(imp, "ROOT", tmp_path)
    key = tmp_path / "key.csv"
    pd.DataFrame({"entry": ["L001", "L002"], "arm": ["count_reach", "risk_count"]}).to_csv(key, index=False)
    sheet = tmp_path / "s.csv"
    pd.DataFrame({"rater_code": ["R01", "R01"], "entry": ["L001", "L002"], "priority_1_to_5": [4, None],
                  **consent(2)}).to_csv(sheet, index=False)
    out, people, rows = imp.ratings(key, [sheet])
    d = pd.read_csv(out)
    assert people == 1 and rows == 2
    assert d.set_index("entry").loc["L001", "arm"] == "count_reach"
    assert d["priority"].isna().sum() == 1             # a blank stays blank


def test_consent_value_not_understood_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(imp, "ROOT", tmp_path)
    src = tmp_path / "cvi.csv"
    c = consent(1)
    c["consent3"] = ["Maybe"]
    pd.DataFrame({"panel_code": ["E01"], "C01": [4], **c}).to_csv(src, index=False)
    with pytest.raises(SystemExit):
        imp.cvi(src)
