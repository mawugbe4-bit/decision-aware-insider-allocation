"""Turn user-day files into person-week files, one row per person and week.
Command:  python 04_src/02_build_person_weeks.py
Outputs:  02_data/processed/person_weeks_dev.csv and person_weeks_heldout.csv
Rule:     every model input comes from behaviour seen BEFORE the decision. No label is ever an input."""
import numpy as np
import pandas as pd

from common import ROOT, done, load_config, need, p, parse_args, say


def build(path, cfg):
    col, tm = cfg["columns"], cfg["time"]
    ud = pd.read_csv(need(ROOT / path, "python 04_src/make_demo_data.py"))
    missing = [c for c in [col["user"], col["date"], col["label"], col["scenario"], *col["features"]]
               if c not in ud.columns]
    if missing:
        raise SystemExit(f"Columns missing in {path}: {missing}\n"
                         "Fix: set the column names under 'columns' in 03_configs/config.yaml.")
    ud = ud.rename(columns={col["user"]: "person", col["date"]: "date", col["label"]: "label",
                            col["scenario"]: "scenario"})
    ud["date"] = pd.to_datetime(ud["date"])
    ud["period"] = (ud["date"] - ud["date"].min()).dt.days // tm["period_days"]
    feats = col["features"]
    how = {f: ("mean" if f in col.get("mean_features", []) else "sum") for f in feats}
    how["label"] = "sum"
    wk = ud.groupby(["person", "period"]).agg(how).rename(columns={"label": "y"})
    for k in cfg["allocation"]["scenarios"]:
        wk[f"y_s{k}"] = ud[ud["scenario"] == k].groupby(["person", "period"])["label"].sum()
    grid = pd.MultiIndex.from_product([sorted(ud["person"].unique()), range(ud["period"].max() + 1)],
                                      names=["person", "period"])
    wk = wk.reindex(grid).fillna(0.0).reset_index().sort_values(["person", "period"])

    h = tm["horizon"]                                  # 1: decide for next week. 0: review this week.
    g = wk.groupby("person", sort=False)
    out = wk[["person", "period", "y"] + [f"y_s{k}" for k in cfg["allocation"]["scenarios"]]].copy()
    for f in feats:
        seen = g[f].shift(h)                           # the latest week known at decision time
        past = g[f].shift(h + 1)                       # the weeks before that one
        mean = past.groupby(wk["person"]).expanding().mean().reset_index(level=0, drop=True)
        std = past.groupby(wk["person"]).expanding().std().reset_index(level=0, drop=True)
        out[f"x_{f}"] = seen
        out[f"mean_{f}"] = mean
        out[f"dev_{f}"] = (seen - mean) / (std.fillna(0.0) + 1.0)
    out["x_risk_count"] = out[[f"x_{f}" for f in col["risk_features"]]].sum(axis=1)
    out = out[out["period"] >= tm["warmup_periods"]].fillna(0.0)
    return out


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config)
    for name in ("dev", "heldout"):
        df = build(cfg["paths"][f"{name}_user_days"], cfg)
        out = p(cfg, "processed") / f"person_weeks_{name}.csv"
        df.to_csv(out, index=False)
        pos = int((df["y"] > 0).sum())
        say(f"  {name:<8} {df['person'].nunique():,} persons, {df['period'].nunique()} weeks, "
            f"{len(df):,} rows, {pos:,} person-weeks with an event ({pos / len(df):.2%})")
    say(f"  horizon = {cfg['time']['horizon']}: inputs come from the week(s) before the week being ranked."
        if cfg["time"]["horizon"] else "  horizon = 0: inputs come from the same week (review only).")
    done("person-week files built.", "python 04_src/03_split.py")


if __name__ == "__main__":
    main()
