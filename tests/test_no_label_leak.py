"""The most important test in the repository.
At decision time nobody knows who is malicious. So no model input may depend on a label."""
import numpy as np
import pandas as pd

from common import load_config, model_columns
from conftest import load_script

build = load_script("02_build_person_weeks").build


def user_days(seed, labels):
    rng = np.random.default_rng(seed)
    cfg = load_config()
    rows = []
    for person in range(12):
        for day in range(70):
            row = {"user": f"u{person:02d}", "date": pd.Timestamp("2026-01-05") + pd.Timedelta(days=day)}
            for f in cfg["columns"]["features"]:
                row[f] = float(rng.poisson(3))
            rows.append(row)
    ud = pd.DataFrame(rows)
    lab = np.random.default_rng(labels).random(len(ud)) < 0.05
    ud["label"] = lab.astype(int)
    ud["scenario"] = np.where(lab, 1 + np.arange(len(ud)) % 3, 0)
    return ud, cfg


def test_inputs_do_not_change_when_labels_change(tmp_path):
    a, cfg = user_days(seed=1, labels=10)
    b, _ = user_days(seed=1, labels=99)              # same behaviour, different labels
    a.to_csv(tmp_path / "a.csv", index=False)
    b.to_csv(tmp_path / "b.csv", index=False)
    wa, wb = build(tmp_path / "a.csv", cfg), build(tmp_path / "b.csv", cfg)
    cols = model_columns(wa)
    assert cols, "no model columns were built"
    assert not wa["y"].equals(wb["y"]), "the two label sets should differ"
    pd.testing.assert_frame_equal(wa[cols], wb[cols])


def test_inputs_use_earlier_weeks_only(tmp_path):
    ud, cfg = user_days(seed=2, labels=3)
    assert cfg["time"]["horizon"] == 1, "this test is written for horizon 1"
    ud.to_csv(tmp_path / "a.csv", index=False)
    before = build(tmp_path / "a.csv", cfg)
    last = before["period"].max()
    late = (pd.to_datetime(ud["date"]) - pd.to_datetime(ud["date"]).min()).dt.days // 7 == last
    for f in cfg["columns"]["features"]:
        ud.loc[late, f] = 999.0                       # change behaviour in the final week only
    ud.to_csv(tmp_path / "b.csv", index=False)
    after = build(tmp_path / "b.csv", cfg)
    cols = model_columns(before)
    pd.testing.assert_frame_equal(before[cols], after[cols])   # the final week's inputs must not move


def test_no_label_named_column_is_a_model_input(tmp_path):
    ud, cfg = user_days(seed=3, labels=4)
    ud.to_csv(tmp_path / "a.csv", index=False)
    cols = model_columns(build(tmp_path / "a.csv", cfg))
    assert not [c for c in cols if c == "y" or c.startswith("y_") or "label" in c]
