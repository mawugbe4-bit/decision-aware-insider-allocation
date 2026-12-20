"""The count model's loss has the right slope, and the decision-aware step points the right way."""
import numpy as np

from conftest import load_script

m = load_script("06_decision_aware")


def test_likelihood_slope_matches_a_numerical_check():
    rng = np.random.default_rng(0)
    eta, y = rng.normal(0, 1, 30), rng.poisson(1.0, 30).astype(float)
    _, grad = m.nll_and_grad(eta, y)
    step = 1e-6
    for i in (0, 7, 19):
        up, down = eta.copy(), eta.copy()
        up[i] += step
        down[i] -= step
        numeric = (m.nll_and_grad(up, y)[0] - m.nll_and_grad(down, y)[0]) / (2 * step)
        assert abs(numeric - grad[i]) < 1e-6


def test_top_k_value_is_one_for_the_true_ranking():
    y = np.array([0.0, 4.0, 0.0, 1.0, 2.0])
    assert m.TopK(y, 2)(y) == 1.0
    assert m.TopK(y, 2)(-y) == 0.0


def test_perturbed_slope_points_towards_the_events():
    """Raising the scores of persons with events should raise the decision value."""
    rng = np.random.default_rng(1)
    y = np.zeros(60)
    y[:6] = 3.0
    value, grad = m.perturbed_value(np.zeros(60), m.TopK(y, 6), rng, n_draws=4000, sigma=0.5)
    assert 0.0 <= value <= 1.0
    assert grad[:6].mean() > grad[6:].mean()
