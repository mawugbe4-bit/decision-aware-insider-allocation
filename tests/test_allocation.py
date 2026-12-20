"""The allocators respect every limit, and Proposition 1 holds on random cases."""
import numpy as np
import pytest

import allocation as al


def case(seed, n=40, uniform=False):
    rng = np.random.default_rng(seed)
    risk = rng.gamma(1.0, 1.0, n)
    shares = rng.dirichlet(np.ones(3), n)
    effect = rng.uniform(0.2, 0.9, (4, 3))
    if uniform:
        effect = al.blend_effect(effect, 0.0)
    cost = np.array([20.0, 60.0, 150.0, 400.0])
    cap = np.array([6, 5, 4, 2])
    return risk, al.value_matrix(risk, shares, effect), cost, cap, 900.0


@pytest.mark.parametrize("seed", range(8))
def test_every_allocator_respects_the_limits(seed):
    _, value, cost, cap, budget = case(seed)
    for rule in (al.ratio_greedy, al.greedy, al.exact):
        assign = rule(value, cost, cap, budget)
        assert al.check(assign, cost, cap, budget)
        assert assign.shape == (value.shape[0],)


@pytest.mark.parametrize("seed", range(8))
def test_exact_is_never_beaten(seed):
    _, value, cost, cap, budget = case(seed)
    best = al.total(al.exact(value, cost, cap, budget), value)
    for rule in (al.ratio_greedy, al.greedy):
        assert al.total(rule(value, cost, cap, budget), value) <= best + 1e-6


@pytest.mark.parametrize("seed", range(8))
def test_fast_allocator_is_close_to_exact(seed):
    _, value, cost, cap, budget = case(seed)
    best = al.total(al.exact(value, cost, cap, budget), value)
    assert al.total(al.greedy(value, cost, cap, budget), value) >= 0.85 * best


@pytest.mark.parametrize("seed", range(12))
def test_proposition_1_uniform_effect_gives_a_top_n_set(seed):
    """When every control has one effect across scenarios, an optimal plan covers the top-N by risk."""
    risk, value, cost, cap, budget = case(seed, uniform=True)
    assign = al.exact(value, cost, cap, budget)
    n_covered = int((assign >= 0).sum())
    top_value = np.sort(risk)[::-1][:n_covered].sum()
    assert risk[assign >= 0].sum() == pytest.approx(top_value, rel=1e-6)


def test_blend_keeps_the_catalogue_at_one_and_flattens_at_zero():
    effect = np.array([[0.2, 0.8], [0.5, 0.1]])
    assert np.allclose(al.blend_effect(effect, 1.0), effect)
    assert np.allclose(al.blend_effect(effect, 0.0), [[0.5, 0.5], [0.3, 0.3]])
