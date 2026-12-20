"""Score every arm at the capacity, with intervals.
Command:  python 04_src/08_evaluate.py
Outputs:  06_results/tables/table3_ladder.csv            (development test set)
          06_results/tables/table4_heldout.csv           (held-out dataset, opened here only)
          06_results/tables/reach_by_capacity.csv        (data for Figure 1)
          06_results/tables/likelihood_reach.csv         (data for Figure 2)
Each value is the mean over seeds with a 95% interval. The last columns compare each arm with the
simple risk-count score by a paired bootstrap over weeks."""
import glob

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score

from common import done, load_config, p, parse_args, period_metrics, save_table, say, summarise

REFERENCE = "risk_count"
ORDER = ["chance", "volume", "risk_count", "own_deviation", "utility_equal", "utility_practitioner",
         "random_forest", "count_likelihood", "count_constrained", "count_reach", "count_alloc"]


def interval(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - half, x.mean() + half


def paired_bootstrap(a, b, n=2000, seed=0):
    """a, b: reach per week for two arms (same weeks). Interval for the mean difference a - b."""
    d = (a - b).dropna().to_numpy()
    if len(d) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config)
    files = sorted(glob.glob(str(p(cfg, "runs") / "scores" / "*.csv")))
    if not files:
        raise SystemExit("No score files found.\nFix: run scripts 04, 05 and 06 first.")
    scores = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    cap, tie = cfg["capacity"], cfg["capacity"]["tie_rule"]
    rows, weekly, grid, frontier = [], {}, [], []
    for (dataset, arm, seed), g in scores.groupby(["dataset", "arm", "seed"]):
        pm = period_metrics(g, cap["K_share"], tie, seed)
        weekly[(dataset, arm, seed)] = pm.set_index("period")["reach"]
        row = {"dataset": dataset, "arm": arm, "seed": seed, **summarise(pm),
               "pr_auc": average_precision_score((g["y"] > 0).astype(int), g["score"]) if (g["y"] > 0).any() else np.nan}
        if "mu" in g and g["mu"].notna().any():
            mu = g["mu"].clip(lower=1e-8)
            row["poisson_loss"] = float(np.mean(mu - g["y"] * np.log(mu)))
            top = g[g.groupby("period")["score"].rank(ascending=False, method="first") <= pm["K"].iloc[0]]
            row["top_K_predicted_per_observed"] = float(top["mu"].sum() / max(top["y"].sum(), 1e-8))
            frontier.append({k: row[k] for k in ("dataset", "arm", "seed", "poisson_loss", "reach_at_K")})
        rows.append(row)
        for share in cap["K_share_grid"]:
            grid.append({"dataset": dataset, "arm": arm, "seed": seed, "K_share": share,
                         "reach_at_K": summarise(period_metrics(g, share, tie, seed))["reach_at_K"]})
    per_seed = pd.DataFrame(rows)

    for dataset, name in (("dev_test", "table3_ladder.csv"), ("heldout", "table4_heldout.csv")):
        d = per_seed[per_seed["dataset"] == dataset]
        out = []
        for arm, g in d.groupby("arm"):
            lo, hi = interval(g["reach_at_K"])
            lo, hi = max(lo, 0.0), min(hi, 1.0)             # reach lives between 0 and 1
            line = {"arm": arm, "seeds": len(g), "reach_at_K": g["reach_at_K"].mean(), "reach_low": lo,
                    "reach_high": hi, "share_of_event_weeks_reached": g["share_reached"].mean(),
                    "precision_at_K": g["precision_at_K"].mean(), "pr_auc": g["pr_auc"].mean()}
            for extra in ("poisson_loss", "top_K_predicted_per_observed"):
                if extra in g:
                    line[extra] = g[extra].mean()
            seeds = sorted(g["seed"])
            a = pd.concat([weekly[(dataset, arm, s)] for s in seeds], axis=1).mean(axis=1)
            ref = [weekly[(dataset, REFERENCE, s)] for s in seeds if (dataset, REFERENCE, s) in weekly]
            if ref and arm != REFERENCE:
                b = pd.concat(ref, axis=1).mean(axis=1)
                line["diff_vs_risk_count"] = float((a - b).mean())
                line["diff_low"], line["diff_high"] = paired_bootstrap(a, b)
            out.append(line)
        table = pd.DataFrame(out)
        table["rank"] = table["arm"].map(lambda s: next((i for i, k in enumerate(ORDER) if s.startswith(k)), 99))
        table = table.sort_values(["rank", "arm"]).drop(columns="rank").round(4)
        save_table(table, cfg, name)
        say(f"\n{dataset}: capacity = {cap['K_share']:.0%} of persons per week\n" +
            table[["arm", "reach_at_K", "reach_low", "reach_high", "precision_at_K", "pr_auc"]].to_string(index=False))
    save_table(pd.DataFrame(grid).groupby(["dataset", "arm", "K_share"], as_index=False)["reach_at_K"].mean().round(4),
               cfg, "reach_by_capacity.csv")
    if frontier:
        save_table(pd.DataFrame(frontier).round(5), cfg, "likelihood_reach.csv")
    done("Tables 3 and 4 written. The held-out dataset has now been opened: do not tune after this.",
         "python 04_src/14_figures.py")


if __name__ == "__main__":
    main()
