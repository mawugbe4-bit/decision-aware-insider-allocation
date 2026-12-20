"""Shared helpers: settings, folders, metrics and the demo stamp.
Every script imports from here, so one rule lives in one place."""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
STAMP = "SYNTHETIC DEMO DATA - not a result"


# ---------- settings and folders ----------
def parse_args(description, extra=None):
    """Standard command line: every script accepts --config."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default="03_configs/config.yaml", help="settings file")
    if extra:
        extra(p)
    return p.parse_args()


def load_config(path="03_configs/config.yaml"):
    f = ROOT / path
    if not f.exists():
        sys.exit(f"Settings file not found: {f}\nRun the script from the repository folder.")
    with open(f, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    for key in ("interim", "processed", "runs", "tables", "figures"):
        (ROOT / cfg["paths"][key]).mkdir(parents=True, exist_ok=True)
    return cfg


def p(cfg, key):
    """Full path of a folder or file named in the settings."""
    return ROOT / cfg["paths"][key]


def need(path, made_by):
    """Stop with a clear message when an input file is missing."""
    if not pathlib.Path(path).exists():
        sys.exit(f"Missing file: {path}\nFix: run {made_by} first.")
    return path


def say(text):
    print(text, flush=True)


def done(what, nxt):
    say(f"\nDONE: {what}")
    say(f"NEXT: {nxt}\n")


def is_demo(cfg):
    return cfg.get("mode", "demo") == "demo"


def save_table(df, cfg, name):
    """Write a result table. Demo tables carry the stamp in their last column."""
    df = df.copy()
    if is_demo(cfg):
        df["note"] = STAMP
    out = p(cfg, "tables") / name
    df.to_csv(out, index=False)
    say(f"  wrote {out.relative_to(ROOT)}")
    return out


# ---------- the capacity decision ----------
def k_for(n_persons, k_share):
    """Capacity as a number of persons, at least 1."""
    return max(1, int(round(k_share * n_persons)))


def topk_index(score, k, tie_rule="person_order", rng=None):
    """Positions of the k highest scores. Ties follow the rule in the settings."""
    score = np.asarray(score, dtype=float)
    if tie_rule == "random":
        rng = rng or np.random.default_rng(0)
        order = np.lexsort((rng.random(len(score)), -score))
    else:
        order = np.argsort(-score, kind="stable")
    return order[:k]


def reach_at_k(score, y, k, tie_rule="person_order", rng=None):
    """Best possible reach: events held by the chosen k, over events held by the best k.
    Returns nan when the period holds no event, so that period is skipped."""
    y = np.asarray(y, dtype=float)
    best = np.sort(y)[::-1][:k].sum()
    if best <= 0:
        return np.nan
    return float(y[topk_index(score, k, tie_rule, rng)].sum() / best)


def period_metrics(df, k_share, tie_rule="person_order", seed=0):
    """One row per period: reach, precision and positives reached at capacity."""
    rng = np.random.default_rng(seed)
    rows = []
    for period, g in df.groupby("period", sort=True):
        y = g["y"].to_numpy(dtype=float)
        k = k_for(len(g), k_share)
        idx = topk_index(g["score"].to_numpy(), k, tie_rule, rng)
        rows.append({
            "period": period, "persons": len(g), "K": k,
            "reach": reach_at_k(g["score"].to_numpy(), y, k, tie_rule, rng),
            "positives": int((y > 0).sum()),
            "positives_reached": int((y[idx] > 0).sum()),
            "precision": float((y[idx] > 0).mean()),
        })
    return pd.DataFrame(rows)


def summarise(per_period):
    """Collapse period rows to one line of headline numbers."""
    pos = per_period["positives"].sum()
    return {
        "reach_at_K": float(per_period["reach"].mean(skipna=True)),
        "periods_scored": int(per_period["reach"].notna().sum()),
        "positives_reached": int(per_period["positives_reached"].sum()),
        "positives_total": int(pos),
        "share_reached": float(per_period["positives_reached"].sum() / pos) if pos else np.nan,
        "precision_at_K": float(per_period["precision"].mean()),
    }


# ---------- features ----------
def model_columns(df):
    """Columns the models may use: behaviour known before the decision, never a label."""
    return [c for c in df.columns if c.startswith(("x_", "dev_", "mean_"))]


def stamp_figure(fig, cfg):
    if is_demo(cfg):
        fig.text(0.5, 0.5, STAMP, ha="center", va="center", rotation=25, fontsize=16,
                 color="#BFBFBF", alpha=0.55, zorder=0)


# ---------- data access shared by the model scripts ----------
def load_dev(cfg, seed):
    """Development person-weeks with the role of each row for this seed."""
    proc = p(cfg, "processed")
    df = pd.read_csv(need(proc / "person_weeks_dev.csv", "python 04_src/02_build_person_weeks.py"))
    sp = pd.read_csv(need(proc / "split_dev.csv", "python 04_src/03_split.py"))
    df["role"] = sp[f"role_s{seed}"].to_numpy()
    return df


def load_heldout(cfg):
    return pd.read_csv(need(p(cfg, "processed") / "person_weeks_heldout.csv",
                            "python 04_src/02_build_person_weeks.py"))


def write_scores(cfg, arm, seed, parts):
    """Save the scores of one arm and seed. parts = {dataset name: frame with person, period, y, score}."""
    folder = p(cfg, "runs") / "scores"
    folder.mkdir(parents=True, exist_ok=True)
    frames = []
    for name, df in parts.items():
        keep = [c for c in ("person", "period", "y", "score", "mu") if c in df.columns]
        frames.append(df[keep].assign(dataset=name, arm=arm, seed=seed))
    out = folder / f"{arm}__s{seed}.csv"
    pd.concat(frames, ignore_index=True).to_csv(out, index=False)
    return out


def standardise(train, others, cols):
    """Scale with the mean and spread of the training rows only."""
    mu, sd = train[cols].mean(), train[cols].std().replace(0, 1.0).fillna(1.0)
    return [(d[cols] - mu) / sd for d in (train, *others)]
