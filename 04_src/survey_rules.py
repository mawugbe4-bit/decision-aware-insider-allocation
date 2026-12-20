"""Rules for expert and rater data. Shared by scripts 11, 12 and 13.
Rule 0 comes first, always: a row without all five consent boxes ticked is not data."""
import numpy as np
import pandas as pd


def apply_consent(df, cfg):
    """Keep only rows with all five required consent boxes ticked. Report what was dropped.
    The optional sixth box is a sharing flag. It never removes a row."""
    need = cfg["survey"]["consent_columns"]
    have = [c for c in need if c in df.columns]
    if len(have) != len(need):
        raise SystemExit(f"Consent columns missing: {sorted(set(need) - set(have))}\n"
                         "Fix: export all five consent boxes. A partial set is refused.")
    ok = (df[need].fillna(0).astype(int) == 1).all(axis=1)
    kept = df[ok].copy()
    share = cfg["survey"]["share_column"]
    if share not in kept.columns:
        kept[share] = 0
    kept[share] = kept[share].fillna(0).astype(int)
    return kept, int((~ok).sum())


def item_cvi(df, relevant_from=3):
    """I-CVI: the share of experts who rate an item relevant. S-CVI/Ave: the mean of the I-CVIs."""
    t = df.groupby("item")["relevance"].agg(experts="count", relevant=lambda s: int((s >= relevant_from).sum()))
    t["i_cvi"] = t["relevant"] / t["experts"]
    return t.reset_index(), float(t["i_cvi"].mean())


def kendall_w(matrix):
    """Agreement among raters who each rank the same items. matrix: raters x items. 1 = full agreement."""
    m = np.asarray(matrix, dtype=float)
    if m.ndim != 2 or m.shape[0] < 2 or m.shape[1] < 2:
        return np.nan
    ranks = pd.DataFrame(m).rank(axis=1).to_numpy()
    raters, items = ranks.shape
    s = ((ranks.sum(axis=0) - raters * (items + 1) / 2) ** 2).sum()
    return float(12 * s / (raters ** 2 * (items ** 3 - items)))


def weighted_kappa(a, b, levels):
    """Quadratic weighted kappa for two raters on an ordered scale. 1 = full agreement, 0 = chance."""
    a, b = np.asarray(a), np.asarray(b)
    idx = {v: i for i, v in enumerate(levels)}
    n = len(levels)
    obs = np.zeros((n, n))
    for x, y in zip(a, b):
        obs[idx[x], idx[y]] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(axis=1), obs.sum(axis=0))
    w = np.array([[(i - j) ** 2 for j in range(n)] for i in range(n)]) / (n - 1) ** 2
    denom = (w * exp).sum()
    return float(1 - (w * obs).sum() / denom) if denom > 0 else np.nan
