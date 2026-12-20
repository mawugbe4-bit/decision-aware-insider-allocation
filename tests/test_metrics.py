"""The reach measure and the capacity rule."""
import numpy as np

from common import k_for, reach_at_k, topk_index


def test_perfect_ranking_reaches_one():
    y = np.array([0, 3, 0, 1, 0, 2])
    assert reach_at_k(y.astype(float), y, 2) == 1.0


def test_worst_ranking_reaches_zero():
    y = np.array([0, 3, 0, 1, 0, 2])
    assert reach_at_k(-y.astype(float), y, 2) == 0.0


def test_hand_worked_value():
    y = np.array([5, 0, 3, 2])
    score = np.array([0.1, 0.9, 0.8, 0.2])          # picks persons 1 and 2, who hold 0 + 3 events
    assert reach_at_k(score, y, 2) == 3 / 8          # the best two hold 5 + 3 events


def test_period_without_events_is_skipped():
    assert np.isnan(reach_at_k(np.array([0.3, 0.2]), np.array([0, 0]), 1))


def test_ties_keep_person_order():
    assert list(topk_index(np.array([1.0, 1.0, 1.0, 1.0]), 2)) == [0, 1]


def test_capacity_is_at_least_one_person():
    assert k_for(10, 0.01) == 1
    assert k_for(1000, 0.05) == 50
