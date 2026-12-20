"""Fix the split BEFORE any model is fitted.
Command:  python 04_src/03_split.py
Outputs:  02_data/processed/split_dev.csv   (one role column per seed)
          06_results/tables/split_summary.csv
Rule:     the test set is later in time AND holds persons never used for fitting.
          The held-out dataset stays closed until script 08."""
import numpy as np
import pandas as pd

from common import done, load_config, need, p, parse_args, save_table, say


def make_roles(df, cfg, seed):
    sp = cfg["split"]
    periods = np.sort(df["period"].unique())
    n_test = max(1, int(round(len(periods) * sp["test_period_share"])))
    early, test_p = periods[:-n_test], set(periods[-n_test:])
    n_valid = max(1, int(round(len(early) * sp["valid_period_share"])))
    valid_p = set(early[-n_valid:])
    rng = np.random.default_rng(seed)
    ever = df.groupby("person")["y"].max().gt(0)
    held = set()
    for flag in (True, False):                      # keep the share of insiders equal on both sides
        ids = ever.index[ever == flag].to_numpy()
        held |= set(rng.choice(ids, int(round(len(ids) * sp["test_person_share"])), replace=False))
    in_test_p, in_valid_p = df["period"].isin(test_p), df["period"].isin(valid_p)
    is_held = df["person"].isin(held)
    role = np.full(len(df), "unused", dtype=object)
    role[(~is_held & ~in_test_p & ~in_valid_p).to_numpy()] = "train"
    role[(~is_held & in_valid_p).to_numpy()] = "valid"
    role[(is_held & in_test_p).to_numpy()] = "test"
    return role


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config)
    df = pd.read_csv(need(p(cfg, "processed") / "person_weeks_dev.csv", "python 04_src/02_build_person_weeks.py"))
    split = df[["person", "period", "y"]].copy()
    rows = []
    for seed in cfg["seeds"]:
        split[f"role_s{seed}"] = make_roles(df, cfg, seed)
        for role, g in split.groupby(f"role_s{seed}"):
            per_week = g[g["y"] > 0].groupby("period")["person"].nunique()
            rows.append({"seed": seed, "role": role, "persons": g["person"].nunique(),
                         "weeks": g["period"].nunique(), "rows": len(g),
                         "person_weeks_with_event": int((g["y"] > 0).sum()),
                         "insiders": int(g[g["y"] > 0]["person"].nunique()),
                         "median_insiders_per_week": float(per_week.reindex(g["period"].unique(), fill_value=0).median())})
        tr = set(split.loc[split[f"role_s{seed}"].isin(["train", "valid"]), "person"])
        te = set(split.loc[split[f"role_s{seed}"] == "test", "person"])
        assert not (tr & te), "a person sits on both sides of the split"
        assert split.loc[split[f"role_s{seed}"] == "test", "period"].min() > \
            split.loc[split[f"role_s{seed}"] == "train", "period"].max(), "test weeks are not later"
    split.drop(columns="y").to_csv(p(cfg, "processed") / "split_dev.csv", index=False)
    summary = pd.DataFrame(rows)
    save_table(summary, cfg, "split_summary.csv")
    say(summary[summary["seed"] == cfg["seeds"][0]].to_string(index=False))
    low = summary[(summary["role"] == "test") & (summary["insiders"] < 5)]
    if len(low):
        say("\n  WARNING: fewer than 5 insiders in the test set for some seeds. Results there will be coarse.\n"
            "  Tell your supervisor. The held-out dataset is then your main test.")
    done("split fixed and checked: no person on both sides, test weeks are later.",
         "python 04_src/04_simple_scores.py")


if __name__ == "__main__":
    main()
