"""The split is fixed before fitting, and nothing crosses it."""
import numpy as np
import pandas as pd

from common import load_config
from conftest import load_script

make_roles = load_script("03_split").make_roles


def frame():
    rng = np.random.default_rng(0)
    df = pd.DataFrame([(f"u{i:03d}", t) for i in range(200) for t in range(3, 40)], columns=["person", "period"])
    df["y"] = (rng.random(len(df)) < 0.01).astype(float)
    return df


def test_no_person_and_no_week_crosses_the_split():
    df, cfg = frame(), load_config()
    df["role"] = make_roles(df, cfg, seed=0)
    fit, test = df[df["role"].isin(["train", "valid"])], df[df["role"] == "test"]
    assert len(fit) and len(test)
    assert not set(fit["person"]) & set(test["person"])
    assert fit["period"].max() < test["period"].min()
    train, valid = df[df["role"] == "train"], df[df["role"] == "valid"]
    assert train["period"].max() < valid["period"].min()


def test_split_is_repeatable_and_changes_with_the_seed():
    df, cfg = frame(), load_config()
    assert (make_roles(df, cfg, 1) == make_roles(df, cfg, 1)).all()
    assert (make_roles(df, cfg, 1) != make_roles(df, cfg, 2)).any()
