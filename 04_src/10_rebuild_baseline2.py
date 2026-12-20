"""Rebuild the transfer baseline (Alriyami and Mohamad, 2026) at user-day level, and add reach.
Command:  python 04_src/10_rebuild_baseline2.py
Output:   06_results/tables/table2_baseline2_rebuild.csv
What it does, for the two user-day files named in the settings:
  - in-distribution test with held-out users (70:30, stratified, one run per seed);
  - zero-shot transfer in both directions, with scaling and class weights from the source only;
  - PR-AUC and lift, as the paper reports, plus reach at the daily capacity, which the paper does not.
In the real study the two files are your CERT r4.2 and r5.2 user-day files. Check their row counts
against the baseline's manifest before you trust any number here."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from common import ROOT, done, is_demo, k_for, load_config, need, parse_args, reach_at_k, save_table, say


def load(path, cfg):
    col = cfg["columns"]
    ud = pd.read_csv(need(ROOT / path, "python 04_src/make_demo_data.py (demo) or your data build (real)"))
    ud = ud.rename(columns={col["user"]: "person", col["date"]: "date", col["label"]: "label"})
    ud = ud.sort_values(["person", "date"]).reset_index(drop=True)
    feats = list(col["features"])
    g = ud.groupby("person", sort=False)
    for f in col["features"]:                              # deviation from the user's own EARLIER days
        past = g[f].shift(1)
        mean = past.groupby(ud["person"]).expanding().mean().reset_index(level=0, drop=True)
        std = past.groupby(ud["person"]).expanding().std().reset_index(level=0, drop=True)
        ud[f"dev_{f}"] = ((ud[f] - mean) / (std.fillna(0.0) + 1.0)).fillna(0.0)
        feats.append(f"dev_{f}")
    return ud, feats


def daily_reach(df, score, k_share):
    df = df.assign(score=score)
    vals = [reach_at_k(g["score"].to_numpy(), g["label"].to_numpy(), k_for(len(g), k_share))
            for _, g in df.groupby("date")]
    return float(np.nanmean(vals)), int(np.sum(~np.isnan(vals)))


def run(train, test, feats, cfg, seed):
    rf = RandomForestClassifier(n_estimators=cfg["baseline2"]["n_estimators"], min_samples_leaf=5,
                                class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    rf.fit(train[feats], train["label"])
    s = rf.predict_proba(test[feats])[:, 1]
    base = test["label"].mean()
    pr = average_precision_score(test["label"], s)
    reach, days = daily_reach(test, s, cfg["capacity"]["K_share"])
    return {"pr_auc": pr, "base_rate": base, "lift": pr / base if base > 0 else np.nan,
            "reach_at_K": reach, "days_with_event": days}


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config)
    b2 = cfg["baseline2"]
    data = {name: load(cfg["paths"][f"{name}_user_days"], cfg) for name in ("dev", "heldout")}
    rows = []
    for seed in b2["seeds"]:
        rng = np.random.default_rng(seed)
        for name, (ud, feats) in data.items():
            ever = ud.groupby("person")["label"].max().gt(0)
            held = set()
            for flag in (True, False):
                ids = ever.index[ever == flag].to_numpy()
                held |= set(rng.choice(ids, int(round(0.3 * len(ids))), replace=False))
            is_held = ud["person"].isin(held)
            rows.append({"cell": f"{name} in-distribution (held-out users)", "seed": seed,
                         **run(ud[~is_held], ud[is_held], feats, cfg, seed)})
        for src, dst in (("dev", "heldout"), ("heldout", "dev")):
            (a, feats), (b, _) = data[src], data[dst]
            rows.append({"cell": f"{src} to {dst} (zero-shot)", "seed": seed, **run(a, b, feats, cfg, seed)})
        say(f"  seed {seed} done")
    per_seed = pd.DataFrame(rows)
    table = per_seed.groupby("cell", as_index=False).agg(
        seeds=("seed", "count"), pr_auc=("pr_auc", "mean"), pr_auc_sd=("pr_auc", "std"),
        base_rate=("base_rate", "mean"), lift=("lift", "mean"), reach_at_K=("reach_at_K", "mean"),
        days_with_event=("days_with_event", "mean")).round(4)
    reported = {"dev in-distribution (held-out users)": b2["reported"]["cert42_user_disjoint"],
                "heldout in-distribution (held-out users)": b2["reported"]["cert52_user_disjoint"],
                "dev to heldout (zero-shot)": b2["reported"]["cert42_to_cert52"],
                "heldout to dev (zero-shot)": b2["reported"]["cert52_to_cert42"]}
    # Reported values belong beside real CERT runs only. Demo numbers are never set beside them.
    table["reported_pr_auc"] = np.nan if is_demo(cfg) else table["cell"].map(reported)
    save_table(table, cfg, "table2_baseline2_rebuild.csv")
    say(table.to_string(index=False))
    done("baseline 2 table written.", "python 04_src/11_expert_panel.py")


if __name__ == "__main__":
    main()
