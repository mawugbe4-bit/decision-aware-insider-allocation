"""Make synthetic demo data with the same columns as the real data.
Command:  python 04_src/make_demo_data.py
Outputs:  02_data/synthetic/demo_*.csv  (user-days for two datasets, a control catalogue,
          expert content-validity answers, panel rounds and analyst ratings)
The numbers are invented for rehearsal. They are never a result."""
import numpy as np
import pandas as pd

from common import ROOT, done, load_config, parse_args, say

OUT = ROOT / "02_data" / "synthetic"


def user_days(n_users, n_days, seed, shift=1.0, prefix="U"):
    """One row per user and day. About 7% of users are insiders with one episode each."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-01-05")
    base_events = rng.gamma(4.0, 12.0 * shift, n_users)
    offhours = rng.beta(2, 12, n_users)
    heavy = rng.random(n_users) < 0.15          # benign heavy users: they look risky and are not
    insider = rng.random(n_users) < 0.07
    scenario = rng.integers(1, 4, n_users)
    ep_start = rng.integers(40, n_days - 30, n_users)
    ep_len = rng.integers(14, 50, n_users)
    rows = []
    for u in range(n_users):
        day = np.arange(n_days)
        in_ep = insider[u] & (day >= ep_start[u]) & (day < ep_start[u] + ep_len[u])
        lead = insider[u] & (day >= ep_start[u] - 10) & (day < ep_start[u])   # warning days before
        lift = 1.0 + 0.5 * in_ep + 0.25 * lead + 1.6 * heavy[u]
        removable = rng.poisson(0.15 * lift * (1 + 1.2 * (scenario[u] == 1) * (in_ep | lead)))
        web_up = rng.poisson(0.20 * lift * (1 + 1.2 * (scenario[u] == 2) * (in_ep | lead)))
        email = rng.poisson(0.30 * lift * (1 + 1.2 * (scenario[u] == 3) * (in_ep | lead)))
        label = (in_ep & (rng.random(n_days) < 0.35)).astype(int)
        rows.append(pd.DataFrame({
            "user": f"{prefix}{u:04d}",
            "date": start + pd.to_timedelta(day, unit="D"),
            "n_events": rng.poisson(base_events[u], n_days),
            "n_hosts": 1 + rng.poisson(0.3 + 0.2 * in_ep),
            "frac_offhours": np.clip(offhours[u] + 0.06 * in_ep + rng.normal(0, 0.05, n_days), 0, 1),
            "n_removable": removable, "n_email_ext": email, "n_web_upload": web_up,
            "label": label, "scenario": np.where(label == 1, scenario[u], 0),
        }))
    return pd.concat(rows, ignore_index=True)


def catalogue():
    """Five controls. Costs, capacities and effects are invented placeholders."""
    return pd.DataFrame({
        "control": ["awareness_training", "enhanced_monitoring", "access_review",
                    "data_loss_prevention", "case_handling"],
        "cost": [40, 160, 90, 220, 400],
        "capacity": [60, 15, 20, 10, 4],
        "effect_s1": [0.10, 0.45, 0.20, 0.70, 0.60],
        "effect_s2": [0.15, 0.40, 0.25, 0.65, 0.60],
        "effect_s3": [0.20, 0.50, 0.55, 0.15, 0.60],
    })


def consent_block(n, rng):
    d = {f"consent{i}": np.ones(n, dtype=int) for i in range(1, 6)}
    d["share6"] = (rng.random(n) < 0.5).astype(int)
    return d


def cvi(rng, n_experts=8, n_items=24):
    rows = []
    for e in range(n_experts):
        block = consent_block(1, rng)
        for i in range(1, n_items + 1):
            hard = i in (7, 19)                           # two weak items, so the report has work to do
            rating = rng.choice([1, 2, 3, 4], p=[.25, .35, .25, .15] if hard else [.02, .08, .35, .55])
            rows.append({"expert": f"E{e + 1:02d}", "item": f"C{i:02d}", "relevance": int(rating),
                         **{k: int(v[0]) for k, v in block.items()}})
    return pd.DataFrame(rows)


def panel(rng, n_experts=12):
    cat = catalogue()
    rows = []
    for rnd, spread in ((1, 0.35), (2, 0.15)):
        for e in range(n_experts):
            block = {k: int(v[0]) for k, v in consent_block(1, rng).items()}
            stamp = pd.Timestamp("2027-03-01") + pd.Timedelta(days=int(rnd * 20 + rng.integers(0, 14)),
                                                               hours=int(rng.integers(8, 18)))
            for _, c in cat.iterrows():
                for par, true in (("cost", c.cost), ("capacity", c.capacity), ("effect_s1", c.effect_s1),
                                  ("effect_s2", c.effect_s2), ("effect_s3", c.effect_s3)):
                    val = true * np.exp(rng.normal(0, spread))
                    rows.append({"round": rnd, "expert": f"P{e + 1:02d}", "control": c.control,
                                 "parameter": par, "value": round(float(min(val, 1.0) if "effect" in par else val), 3),
                                 "submitted": stamp, "seconds": int(rng.integers(600, 1800)),
                                 "attention1": 2, **block})
    return pd.DataFrame(rows)


def ratings(rng, n_raters=6, n_entries=120):
    truth = rng.integers(1, 6, n_entries)
    arm = rng.choice(["decision_aware", "likelihood", "simple_score"], n_entries)
    rows = []
    for r in range(n_raters):
        block = {k: int(v[0]) for k, v in consent_block(1, rng).items()}
        chosen = rng.choice(n_entries, size=n_entries // 2, replace=False)   # each rater sees half
        for j in chosen:
            rows.append({"rater": f"R{r + 1:02d}", "entry": f"L{j:03d}", "arm": arm[j],
                         "priority": int(np.clip(truth[j] + rng.integers(-1, 2), 1, 5)), **block})
    return pd.DataFrame(rows)


def main():
    args = parse_args(__doc__)
    load_config(args.config)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    files = {
        "demo_dev_user_days.csv": user_days(1000, 280, seed=11),
        "demo_heldout_user_days.csv": user_days(800, 280, seed=23, shift=1.3, prefix="H"),
        "demo_catalogue.csv": catalogue(),
        "demo_cvi_responses.csv": cvi(rng),
        "demo_panel_rounds.csv": panel(rng),
        "demo_ratings.csv": ratings(rng),
    }
    for name, df in files.items():
        df.to_csv(OUT / name, index=False)
        say(f"  wrote 02_data/synthetic/{name}  ({len(df):,} rows)")
    done("synthetic demo data made. It is invented and is never a result.",
         "python 04_src/02_build_person_weeks.py")


if __name__ == "__main__":
    main()
