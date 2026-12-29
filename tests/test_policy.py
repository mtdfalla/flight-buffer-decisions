"""Tests of the buffer rule and the cost accounting. Run with: python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from policy import ACCOUNTINGS, recommended_buffer, saving_pct, service_level, total_cost


@pytest.mark.parametrize("accounting", ACCOUNTINGS)
@pytest.mark.parametrize("n_r", [0, 1, 3, 6])
def test_rule_minimises_its_own_cost(accounting, n_r):
    """On simulated exposures the closed-form buffer is as cheap as the best buffer found by search."""
    rng = np.random.default_rng(1)
    z = rng.normal(40, 6.4, 400_000)          # far from zero, so the floor at zero plays no part
    c_late = 100 + 80 * n_r
    b = float(recommended_buffer(np.array(40.0), np.array(6.4), 50, c_late, accounting))
    grid = np.arange(b - 6, b + 6, 0.1)
    best = grid[np.argmin([total_cost(g, z, 50, c_late, accounting) for g in grid])]
    assert abs(best - b) < 0.25


def test_service_levels():
    assert service_level(50, 340, "every_minute") == pytest.approx(1 - 50 / 340)
    assert service_level(50, 340, "unused_minutes") == pytest.approx(340 / 390)


def test_early_arrival_is_not_a_credit():
    a = total_cost(np.array([10.0]), np.array([-30.0]), 50, 100, "unused_minutes")
    assert a == total_cost(np.array([10.0]), np.array([0.0]), 50, 100, "unused_minutes") == 500


@pytest.mark.parametrize("accounting", ACCOUNTINGS)
def test_keeping_the_schedule_saves_nothing(accounting):
    o, z = np.array([5.0, 9.0]), np.array([0.0, 30.0])
    assert saving_pct(o, o, z, 50, 100, accounting) == 0


def test_published_results():
    import check_results
    assert check_results.main() == 0
