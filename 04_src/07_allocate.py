"""Allocate controls under budget and capacity, and test when the result is just a top-N list.
Command:  python 04_src/07_allocate.py                    (uses the count_likelihood risk scores)
          python 04_src/07_allocate.py --risk-arm count_constrained_80
Outputs:  06_results/tables/table5_allocation.csv
          06_results/tables/who_is_covered.csv              (data for Figure 3)
What it shows, for each mix of control effects from "same in every scenario" (0) to "as in the
catalogue" (1): the value of the fast allocator ("greedy"), the exact optimum, the gap between them, the gap of the
simplest ratio rule, and how much of the covered set is the top-N by risk. At 0 the covered set must be the top-N (Proposition 1)."""
import numpy as np
import pandas as pd

import allocation as al
from common import ROOT, done, load_config, load_dev, need, p, parse_args, save_table, say


def main():
    def extra(ps):
        ps.add_argument("--risk-arm", default="count_likelihood")
        ps.add_argument("--seeds", type=int, nargs="*")
    args = parse_args(__doc__, extra)
    cfg = load_config(args.config)
    a = cfg["allocation"]
    cat = pd.read_csv(need(ROOT / a["catalogue"], "python 04_src/make_demo_data.py (demo) or script 11 (real)"))
    cost = cat["cost"].to_numpy(dtype=float)
    effect_full = cat[[f"effect_s{k}" for k in a["scenarios"]]].to_numpy(dtype=float)
    rows = []
    for seed in (args.seeds or cfg["seeds"]):
        f = need(p(cfg, "runs") / "scores" / f"{args.risk_arm}__s{seed}.csv", "python 04_src/06_decision_aware.py")
        sc = pd.read_csv(f)
        sc = sc[sc["dataset"] == "dev_test"]
        if "mu" not in sc or sc["mu"].isna().all():
            raise SystemExit(f"The arm {args.risk_arm} has no expected counts.\nFix: choose a count_ arm.")
        dev = load_dev(cfg, seed)
        test = dev[dev["role"] == "test"].merge(sc[["person", "period", "mu"]], on=["person", "period"])
        scale = test["person"].nunique() / dev["person"].nunique()
        cap = np.maximum(1, np.round(cat["capacity"].to_numpy() * scale)).astype(int)
        budget = a["budget"] * scale
        for period, g in test.groupby("period", sort=True):
            risk = g["mu"].to_numpy(dtype=float)
            shares = al.scenario_shares(g, cfg)
            truth = g[[f"y_s{k}" for k in a["scenarios"]]].to_numpy(dtype=float)
            for h in a["heterogeneity_grid"]:
                effect = al.blend_effect(effect_full, h)
                value = al.value_matrix(risk, shares, effect)
                gr, ex = al.greedy(value, cost, cap, budget), al.exact(value, cost, cap, budget)
                ra = al.ratio_greedy(value, cost, cap, budget)
                assert all(al.check(x, cost, cap, budget) for x in (gr, ex, ra)), "a limit was broken"
                payoff = truth @ effect.T
                oracle = al.total(al.exact(payoff, cost, cap, budget), payoff)
                line = {"seed": seed, "period": period, "effect_mix": h, "persons": len(g),
                        "greedy_value": al.total(gr, value), "exact_value": al.total(ex, value),
                        "ratio_rule_value": al.total(ra, value),
                        "harm_removed_share": al.total(ex, payoff) / oracle if oracle > 0 else np.nan}
                for name, assign in (("greedy", gr), ("exact", ex)):
                    n = int((assign >= 0).sum())
                    top = set(np.argsort(-risk, kind="stable")[:n])
                    line[f"{name}_covered"] = n
                    line[f"{name}_top_n_overlap"] = len(top & set(np.flatnonzero(assign >= 0))) / n if n else np.nan
                rows.append(line)
    df = pd.DataFrame(rows)
    df["gap_percent"] = 100 * (1 - df["greedy_value"] / df["exact_value"])
    df["ratio_rule_gap_percent"] = 100 * (1 - df["ratio_rule_value"] / df["exact_value"])
    table = df.groupby("effect_mix", as_index=False).agg(
        greedy_value=("greedy_value", "mean"), exact_value=("exact_value", "mean"),
        gap_percent=("gap_percent", "mean"), worst_gap_percent=("gap_percent", "max"),
        ratio_rule_gap_percent=("ratio_rule_gap_percent", "mean"),
        covered=("exact_covered", "mean"), greedy_top_n_overlap=("greedy_top_n_overlap", "mean"),
        exact_top_n_overlap=("exact_top_n_overlap", "mean"),
        harm_removed_share=("harm_removed_share", "mean")).round(4)
    save_table(table, cfg, "table5_allocation.csv")
    save_table(df.round(5), cfg, "who_is_covered.csv")
    say(table.to_string(index=False))
    flat = df[df["effect_mix"] == 0.0]
    same = bool((flat["exact_top_n_overlap"].dropna() > 0.999).all() and (flat["greedy_top_n_overlap"].dropna() > 0.999).all())
    say(f"\n  Proposition 1 check (same effect in every scenario -> covered set is the top-N by risk): "
        f"{'HOLDS in every week and seed' if same else 'FAILED - tell your supervisor before going on'}")
    done("allocation table written.", "python 04_src/08_evaluate.py")


if __name__ == "__main__":
    main()
