"""Allocation of controls to persons under a budget and control capacities.
Shared by scripts 06 and 07.

Each person gets at most one control. Control r costs cost[r] per person and covers at most
cap[r] persons. The total cost stays within the budget. value[i, r] is the expected harm
that control r removes when it covers person i."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def scenario_shares(df, cfg):
    """Share of each person's risk that falls in each threat scenario.
    STARTER ASSUMPTION (CHECK): the share follows the person's matching risk events, smoothed.
    Replace this with a count model per scenario when you reach the allocation chapter."""
    al = cfg["allocation"]
    raw = np.column_stack([df[f"x_{al['scenario_features'][k]}"].to_numpy(dtype=float) + 1.0
                           for k in al["scenarios"]])
    return raw / raw.sum(axis=1, keepdims=True)


def value_matrix(risk, shares, effect):
    """risk[i] = expected events, shares[i, k] = scenario mix, effect[r, k] = control effect."""
    return (risk[:, None] * shares) @ effect.T


def blend_effect(effect, h):
    """h = 0: every control has one effect in all scenarios. h = 1: the catalogue as given."""
    flat = np.repeat(effect.mean(axis=1, keepdims=True), effect.shape[1], axis=1)
    return (1 - h) * flat + h * effect


def ratio_greedy(value, cost, cap, budget):
    """The simplest rule: take person-control pairs by value per unit cost while the limits allow.
    Returns one entry per person: the control index, or -1 for no control.
    It is fast, but it can spend the highest-risk persons on a cheap, weak control."""
    n, r = value.shape
    assign = np.full(n, -1)
    left, money = np.array(cap, dtype=int).copy(), float(budget)
    cheapest = float(np.min(cost))
    for flat in np.argsort(-(value / np.asarray(cost)[None, :]), axis=None, kind="stable"):
        if money < cheapest or left.sum() == 0:
            break
        i, j = divmod(int(flat), r)
        if assign[i] == -1 and left[j] > 0 and cost[j] <= money and value[i, j] > 0:
            assign[i], left[j], money = j, left[j] - 1, money - cost[j]
    return assign


def greedy(value, cost, cap, budget, scan=3, steps=12):
    """The allocator used inside training: a price on money, found by bisection.
    For a price, persons are visited from highest to lowest value, and each takes the free control
    with the best value minus price times cost. A higher price spends less. The search stops at the
    lowest price that keeps the plan within the budget. Spare money then goes to pairs by ratio."""
    n, r = value.shape
    cost_l, cap_l = [float(c) for c in cost], [int(c) for c in cap]
    order = np.argsort(-value.max(axis=1), kind="stable")[:min(n, scan * max(1, sum(cap_l)))]
    rows = value[order].tolist()

    def plan(price):
        left, picks, spent = cap_l.copy(), [-1] * len(rows), 0.0
        for a, row in enumerate(rows):
            best_j, best_v = -1, 0.0
            for j in range(r):
                gain = row[j] - price * cost_l[j]
                if left[j] > 0 and gain > best_v:
                    best_j, best_v = j, gain
            if best_j >= 0:
                picks[a], left[best_j], spent = best_j, left[best_j] - 1, spent + cost_l[best_j]
        return picks, spent

    picks, spent = plan(0.0)
    if spent > budget:
        lo, hi = 0.0, float((value[order] / np.asarray(cost)[None, :]).max())
        picks, spent = plan(hi)
        for _ in range(steps):
            mid = 0.5 * (lo + hi)
            trial, cost_mid = plan(mid)
            if cost_mid <= budget:
                picks, spent, hi = trial, cost_mid, mid
            else:
                lo = mid
    assign = np.full(n, -1)
    assign[order] = picks
    used = np.bincount(assign[assign >= 0], minlength=r)
    spare_cap, spare = np.asarray(cap_l) - used, budget - spent
    if spare >= min(cost_l) and spare_cap.sum() > 0:                  # spend what is left, by ratio
        free = np.flatnonzero(assign == -1)
        extra = ratio_greedy(value[free], cost, spare_cap, spare)
        assign[free] = extra
    return assign


def exact(value, cost, cap, budget, time_limit=60):
    """The best possible allocation, from an integer programme (HiGHS inside SciPy)."""
    n, r = value.shape
    one_each = np.kron(np.eye(n), np.ones((1, r)))                 # each person: at most one control
    per_control = np.kron(np.ones((1, n)), np.eye(r))              # each control: within capacity
    money = np.tile(np.asarray(cost, dtype=float), n)[None, :]     # all: within budget
    cons = [LinearConstraint(one_each, -np.inf, 1), LinearConstraint(per_control, -np.inf, np.asarray(cap)),
            LinearConstraint(money, -np.inf, budget)]
    res = milp(c=-value.ravel(), constraints=cons, integrality=np.ones(n * r), bounds=Bounds(0, 1),
               options={"time_limit": time_limit})
    if res.x is None:
        raise RuntimeError("The solver returned no allocation. Raise time_limit or check the catalogue.")
    x = np.round(res.x).reshape(n, r)
    return np.where(x.sum(axis=1) > 0, x.argmax(axis=1), -1)


def total(assign, payoff):
    """Sum of payoff[i, r] over the chosen pairs."""
    covered = assign >= 0
    return float(payoff[np.where(covered)[0], assign[covered]].sum())


def check(assign, cost, cap, budget):
    """True when the allocation respects every limit."""
    cost = np.asarray(cost, dtype=float)
    used = np.bincount(assign[assign >= 0], minlength=len(cost))
    return bool((used <= np.asarray(cap)).all() and cost[assign[assign >= 0]].sum() <= budget + 1e-9)
