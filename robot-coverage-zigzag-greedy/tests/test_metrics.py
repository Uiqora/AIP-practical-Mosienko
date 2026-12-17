import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest
from coverage_planning.maps import MAP_CODES, make_map
from coverage_planning.grid_utils import revisit_count
from coverage_planning.zigzag import zigzag_route
from coverage_planning.greedy import greedy_route
from coverage_planning.metrics import (
    METRIC_KEYS, path_length, turn_counts, overlap_ratio, coverage_percent,
    time_cost, energy_cost, route_metrics)


def test_square_zigzag_analytic():
    g = make_map("M1", 40)
    m = route_metrics(g, zigzag_route(g, "rows"))
    assert m["N"] == 1600 and m["L"] == 1599          # L = N - 1
    assert m["K"] == 2 * (40 - 1) and m["K180"] == 0  # K = 2(H - 1)
    assert m["rho"] == 0 and m["C"] == 100
    assert m["T"] == 1599 * 1 + 78 * 2
    assert m["E"] == 1599 * 1 + 78 * 3


def test_square_greedy_matches_snake():
    g = make_map("M1", 40)
    m = route_metrics(g, greedy_route(g))
    assert (m["L"], m["K"], m["K180"], m["rho"], m["C"]) == (1599, 78, 0, 0, 100)


def test_rectangle_turns_depend_on_orientation():
    g = make_map("M2", 40)  # 20 x 80
    assert route_metrics(g, zigzag_route(g, "rows"))["K"] == 2 * (20 - 1)
    assert route_metrics(g, zigzag_route(g, "cols"))["K"] == 2 * (80 - 1)


def test_dead_end_route_by_hand():
    g = np.ones((1, 3), dtype=np.uint8)
    r = [(0, 1), (0, 0), (0, 1), (0, 2)]     # шаги: влево, вправо, вправо
    m = route_metrics(g, r)
    assert (m["L"], m["K"], m["K180"]) == (3, 1, 1)
    assert m["rho"] == pytest.approx(1 / 3)
    assert (m["T"], m["E"]) == (3 + 2, 3 + 3)


def test_cross_route_by_hand():
    r = [(1, 1), (0, 1), (1, 1), (1, 0), (1, 1), (1, 2), (1, 1), (2, 1)]
    assert turn_counts(r) == (5, 3)
    assert overlap_ratio(r, 5) == pytest.approx(3 / 5)


def test_short_routes_have_no_turns():
    assert turn_counts([(0, 0)]) == (0, 0)
    assert turn_counts([(0, 0), (0, 1)]) == (0, 0)
    assert path_length([(0, 0)]) == 0


@pytest.mark.parametrize("code", MAP_CODES)
@pytest.mark.parametrize("make_route", [
    lambda g: zigzag_route(g, "rows"), lambda g: zigzag_route(g, "cols"), greedy_route])
def test_basic_properties(code, make_route):
    g = make_map(code, 20)
    r = make_route(g)
    m = route_metrics(g, r)
    assert set(m) == set(METRIC_KEYS)
    assert m["C"] == 100
    assert 0 <= m["K180"] <= m["K"] <= max(m["L"] - 1, 0)
    assert m["rho"] >= 0
    assert m["rho"] == pytest.approx(revisit_count(r) / m["N"])  # полный маршрут
    assert m["L"] == len(r) - 1


def test_incomplete_coverage_percent():
    g = np.ones((2, 2), dtype=np.uint8)
    assert coverage_percent([(0, 0)], g) == 25
    assert route_metrics(g, [(0, 0), (0, 1)])["C"] == 50


def test_custom_parameters_and_monotonicity():
    assert time_cost(10, 3, t_step=2, t_turn=5) == 35
    assert energy_cost(10, 3, alpha=2, beta=1) == 23
    g = make_map("M5", 20)
    r = zigzag_route(g, "rows")
    ts = [route_metrics(g, r, t_turn=t)["T"] for t in (1, 2, 3, 4, 5)]
    assert ts == sorted(ts) and len(set(ts)) == 5


def test_empty_route_and_empty_map_raise():
    with pytest.raises(ValueError):
        path_length([])
    with pytest.raises(ValueError):
        route_metrics(np.zeros((2, 2), dtype=np.uint8), [(0, 0)])
