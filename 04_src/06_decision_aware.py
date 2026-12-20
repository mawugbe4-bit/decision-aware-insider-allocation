"""Rung 3 of the ladder: a person-level count model trained for the capacity decision.
Commands:
  python 04_src/06_decision_aware.py                       three objectives, top-K decision, all seeds
  python 04_src/06_decision_aware.py --decision allocation --seeds 0     train for the allocation (slow)
Outputs:  05_experiments/scores/<arm>__s<seed>.csv and 05_experiments/training_log.csv
Arms:     count_likelihood (fit the counts), count_reach (fit the decision only),
          count_constrained_<target> (fit the counts, and keep reach above the target)

How the decision enters training: the top-K choice has no slope, so we add small random noise
to the scores many times, take the choice each time, and average. The average does have a slope.
This is the perturbed-optimiser method of the decision baseline."""
import numpy as np
import pandas as pd

import allocation as al
from common import (ROOT, done, k_for, load_config, load_dev, load_heldout, model_columns, parse_args, reach_at_k,
                    say, standardise, write_scores)


def softplus(z):
    return np.logaddexp(0.0, z)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def nll_and_grad(eta, y):
    """Poisson fit of the counts with a softplus link. Returns the loss and its slope in eta."""
    mu = softplus(eta) + 1e-8
    return float(np.mean(mu - y * np.log(mu))), (1.0 - y / mu) * sigmoid(eta) / y.size


def perturbed_value(eta, decide_value, rng, n_draws, sigma):
    """Average decision value under noisy scores, and its slope in eta.
    decide_value(scores) returns the value in [0, 1] of the decision taken from those scores."""
    z = rng.standard_normal((n_draws, eta.size))
    vals = np.array([decide_value(eta + sigma * zj) for zj in z])
    grad = ((vals - vals.mean())[:, None] * z).mean(axis=0) / sigma     # baseline keeps the noise low
    return float(vals.mean()), grad


class TopK:
    """Value of covering the k highest-scored persons in one period."""
    def __init__(self, y, k):
        self.y, self.k = y, k
        self.best = np.sort(y)[::-1][:k].sum()

    def usable(self):
        return self.best > 0

    def __call__(self, scores):
        idx = np.argpartition(-scores, self.k - 1)[:self.k]
        return self.y[idx].sum() / self.best


class Allocate:
    """Value of the greedy allocation in one period, against the allocation that knows the truth."""
    def __init__(self, y_by_scenario, shares, effect, cost, cap, budget):
        self.shares, self.effect, self.cost, self.cap, self.budget = shares, effect, cost, cap, budget
        self.payoff = y_by_scenario @ effect.T                           # harm each pair really removes
        self.best = al.total(al.exact(self.payoff, cost, cap, budget), self.payoff)   # the true optimum, once

    def usable(self):
        return self.best > 0

    def __call__(self, scores):
        value = al.value_matrix(softplus(scores), self.shares, self.effect)
        return al.total(al.greedy(value, self.cost, self.cap, self.budget), self.payoff) / self.best


def build_decisions(df, cfg, decision, n_all):
    """One decision object per period of this frame."""
    out = {}
    if decision == "allocation":
        cat = pd.read_csv(ROOT / cfg["allocation"]["catalogue"])
        ks = cfg["allocation"]["scenarios"]
        effect = cat[[f"effect_s{k}" for k in ks]].to_numpy()
        scale = df["person"].nunique() / n_all                           # limits shrink with the group
        cap = np.maximum(1, np.round(cat["capacity"].to_numpy() * scale)).astype(int)
        for t, g in df.groupby("period", sort=True):
            out[t] = Allocate(g[[f"y_s{k}" for k in ks]].to_numpy(dtype=float), al.scenario_shares(g, cfg),
                              effect, cat["cost"].to_numpy(dtype=float), cap, cfg["allocation"]["budget"] * scale)
    else:
        for t, g in df.groupby("period", sort=True):
            out[t] = TopK(g["y"].to_numpy(dtype=float), k_for(len(g), cfg["capacity"]["K_share"]))
    return out


def fit(train, valid, cols, cfg, objective, epsilon, decision, seed, n_all, log):
    m = cfg["model"]
    epochs = cfg["allocation"]["train_epochs"] if decision == "allocation" else m["epochs"]
    draws = cfg["allocation"]["train_perturb_samples"] if decision == "allocation" else m["perturb_samples"]
    rng = np.random.default_rng(seed)
    xt, xv = np.c_[np.ones(len(train)), train[cols]], np.c_[np.ones(len(valid)), valid[cols]]
    yt, yv = train["y"].to_numpy(dtype=float), valid["y"].to_numpy(dtype=float)
    rows_t = {t: np.flatnonzero(train["period"].to_numpy() == t) for t in np.sort(train["period"].unique())}
    rows_v = {t: np.flatnonzero(valid["period"].to_numpy() == t) for t in np.sort(valid["period"].unique())}
    dec_t = build_decisions(train, cfg, decision, n_all)
    dec_v = build_decisions(valid, cfg, decision, n_all)
    beta = rng.normal(0, 0.01, xt.shape[1])
    beta[0] = np.log(np.expm1(max(yt.mean(), 1e-3)))                     # start at the mean count
    m1, m2 = np.zeros_like(beta), np.zeros_like(beta)
    best = None
    for epoch in range(1, epochs + 1):
        eta = xt @ beta
        nll, g_nll = nll_and_grad(eta, yt)
        grad_eta, reach = g_nll.copy(), np.nan
        if objective != "likelihood":
            g_reach, vals = np.zeros_like(eta), []
            for t, idx in rows_t.items():
                if dec_t[t].usable():
                    v, g = perturbed_value(eta[idx], dec_t[t], rng, draws, m["perturb_sigma"])
                    vals.append(v)
                    g_reach[idx] = g
            reach = float(np.mean(vals)) if vals else np.nan
            g_reach /= max(len(vals), 1)
            if objective == "reach":
                grad_eta = -g_reach
            elif reach < epsilon:                                        # constrained: push only while below target
                grad_eta = g_nll - m["reach_weight"] * g_reach
        grad = xt.T @ grad_eta + m["l2"] * np.r_[0.0, beta[1:]]
        m1 = 0.9 * m1 + 0.1 * grad
        m2 = 0.999 * m2 + 0.001 * grad ** 2
        beta -= m["learning_rate"] * (m1 / (1 - 0.9 ** epoch)) / (np.sqrt(m2 / (1 - 0.999 ** epoch)) + 1e-8)
        if epoch % m["check_every"] == 0 or epoch == epochs:
            eta_v = xv @ beta
            v_nll = nll_and_grad(eta_v, yv)[0]
            v_reach = float(np.nanmean([dec_v[t](eta_v[idx]) if dec_v[t].usable() else np.nan
                                        for t, idx in rows_v.items()]))
            log.append({"objective": objective, "epsilon": epsilon, "decision": decision, "seed": seed,
                        "epoch": epoch, "train_nll": nll, "train_reach": reach, "valid_nll": v_nll,
                        "valid_reach": v_reach})
            # The selection rule, fixed before any test data is opened:
            #   likelihood  -> lowest validation loss
            #   reach       -> highest validation reach
            #   constrained -> lowest validation loss among checkpoints at or above the target,
            #                  and the highest validation reach when none gets there
            if objective == "likelihood":
                key = (0, -v_nll)
            elif objective == "reach":
                key = (0, v_reach)
            else:
                key = (1, -v_nll) if v_reach >= epsilon else (0, v_reach)
            if best is None or key > best[0]:
                best = (key, beta.copy(), epoch)
    return best[1], best[2]


def main():
    def extra(p):
        p.add_argument("--decision", choices=["topk", "allocation"], default="topk")
        p.add_argument("--seeds", type=int, nargs="*", help="run only these seeds")
        p.add_argument("--objectives", nargs="*", choices=["likelihood", "reach", "constrained"],
                       help="run only these objectives")
    args = parse_args(__doc__, extra)
    cfg = load_config(args.config)
    held = load_heldout(cfg)
    cols = model_columns(held)
    tag = "" if args.decision == "topk" else "alloc_"
    arms = [("likelihood", None)] if args.decision == "topk" else []
    arms += [("reach", None)] + [("constrained", e) for e in cfg["model"]["epsilons"]]
    if args.objectives:
        arms = [a for a in arms if a[0] in args.objectives]
    log = []
    for seed in (args.seeds or cfg["seeds"]):
        dev = load_dev(cfg, seed)
        n_all = dev["person"].nunique()
        train, valid, test = (dev[dev["role"] == r].copy() for r in ("train", "valid", "test"))
        held_s = held.copy()                               # a fresh copy: scale once per seed, never twice
        frames = standardise(train, [valid, test, held_s], cols)
        for d, z in zip((train, valid, test, held_s), frames):
            d[cols] = z
        for objective, eps in arms:
            beta, epoch = fit(train, valid, cols, cfg, objective, eps, args.decision, seed, n_all, log)
            arm = f"count_{tag}{objective}" + (f"_{int(round(eps * 100))}" if eps else "")
            parts = {}
            for name, d in (("dev_test", test), ("heldout", held_s)):
                eta = np.c_[np.ones(len(d)), d[cols]] @ beta
                parts[name] = d[["person", "period", "y"]].assign(score=eta, mu=softplus(eta))
            write_scores(cfg, arm, seed, parts)
            say(f"  seed {seed}  {arm:<28} kept the checkpoint at epoch {epoch}")
    out = ROOT / cfg["paths"]["runs"] / f"training_log_{args.decision}.csv"
    pd.DataFrame(log).to_csv(out, index=False)
    say(f"  wrote {out.relative_to(ROOT)}")
    done("count-model arms saved.", "python 04_src/07_allocate.py")


if __name__ == "__main__":
    main()
