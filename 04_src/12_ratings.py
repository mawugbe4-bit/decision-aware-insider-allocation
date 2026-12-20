"""Analyst ratings of the ranked lists: agreement first, mean ratings second.
Command:  python 04_src/12_ratings.py
Output:   06_results/tables/table7_ratings.csv
Ratings are made by people only. This script never fills, changes or checks a rating."""
from itertools import combinations

import numpy as np
import pandas as pd

from common import ROOT, done, load_config, need, parse_args, save_table, say
from survey_rules import apply_consent, weighted_kappa

LEVELS = [1, 2, 3, 4, 5]


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config)
    r = pd.read_csv(need(ROOT / cfg["survey"]["ratings_file"],
                         "python 04_src/make_demo_data.py (demo), or import your rating sheets (real)"))
    r, dropped = apply_consent(r, cfg)
    blank = int(r["priority"].isna().sum())               # a blank means "cannot judge". It is kept out, never filled.
    r = r[r["priority"].notna()].copy()
    bad = r[~r["priority"].isin(LEVELS)]
    if len(bad):
        raise SystemExit(f"{len(bad)} ratings are outside 1 to 5.\nFix: correct the import. Never edit a rating by hand.")
    per_entry = r.groupby("entry")["rater"].nunique()
    wide = r.pivot_table(index="entry", columns="rater", values="priority")
    kappas = []
    for a, b in combinations(wide.columns, 2):
        both = wide[[a, b]].dropna()
        if len(both) >= 10:
            kappas.append(weighted_kappa(both[a].astype(int), both[b].astype(int), LEVELS))
    kappa = float(np.nanmean(kappas)) if kappas else np.nan
    say(f"  {r['rater'].nunique()} raters, {r['entry'].nunique()} entries, {dropped} rows dropped for consent, "
        f"{blank} left blank as cannot judge")
    say(f"  entries with at least two ratings: {(per_entry >= 2).mean():.0%}")
    say(f"  mean pairwise weighted kappa: {kappa:.2f} over {len(kappas)} rater pairs")
    if not kappa >= 0.6:
        say("  WARNING: agreement is below 0.6 (the usual floor, CHECK). Calibrate the raters again "
            "before you read the means.")
    entry = r.groupby(["arm", "entry"], as_index=False)["priority"].mean()
    rng = np.random.default_rng(0)
    rows = []
    for arm, g in entry.groupby("arm"):
        v = g["priority"].to_numpy()
        boot = v[rng.integers(0, len(v), (2000, len(v)))].mean(axis=1)
        rows.append({"arm": arm, "entries": len(v), "mean_priority": v.mean(),
                     "low": np.percentile(boot, 2.5), "high": np.percentile(boot, 97.5)})
    table = pd.DataFrame(rows).round(3)
    table["mean_pairwise_weighted_kappa"] = round(kappa, 3)
    table["rater_pairs"] = len(kappas)
    save_table(table, cfg, "table7_ratings.csv")
    say(table.to_string(index=False))
    done("ratings table written.", "python 04_src/13_integrity_report.py")


if __name__ == "__main__":
    main()
