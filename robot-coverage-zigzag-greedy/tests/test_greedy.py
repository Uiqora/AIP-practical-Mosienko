import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import itertools
import numpy as np
import pytest
from coverage_planning.maps import MAP_CODES, make_map
from coverage_planning.grid_utils import validate_route, revisit_count
from coverage_planning.greedy import greedy_route, DEFAULT_ORDER

SCALES = [20, 40, 80]


@pytest.mark.parametrize("code", MAP_CODES)
@pytest.mark.parametrize("n", SCALES)
def test_full_valid_coverage(code, n):
    g = make_map(code, n)
    r = greedy_route(g)
    assert validate_route(g, r)
    assert r[0] == tuple(int(x) for x in np.argwhere(g == 1)[0])  # старт по умолчанию


@pytest.mark.parametrize("code", ["M1", "M5", "M7", "M8"])
@pytest.mark.parametrize("order", list(itertools.permutations(DEFAULT_ORDER))[::6])
def test_other_direction_orders_cover(code, order):
    g = make_map(code, 20)
    assert validate_route(g, greedy_route(g, direction_order=order))


def test_square_analytic():
    # при порядке (вверх, вниз, влево, вправо) из (0, 0) получается змейка по столбцам
    g = make_map("M1", 40)
    r = greedy_route(g)
    assert r[0] == (0, 0)
    assert len(r) - 1 == 1600 - 1      # L = N - 1
    assert revisit_count(r) == 0
    assert r[39] == (39, 0) and r[40] == (39, 1)


def test_deterministic():
    g = make_map("M8", 40)
    assert greedy_route(g) == greedy_route(g)


def test_direction_order_changes_route():
    g = make_map("M1", 20)
    right_first = ((0, 1), (1, 0), (0, -1), (-1, 0))
    assert greedy_route(g) != greedy_route(g, direction_order=right_first)


def test_dead_end_uses_bfs():
    g = np.ones((1, 3), dtype=np.uint8)
    assert greedy_route(g, start=(0, 1)) == [(0, 1), (0, 0), (0, 1), (0, 2)]


def test_tie_break_min_cell():
    # крест: после тупика три цели на одном расстоянии, берётся минимальная (i, j)
    g = np.zeros((3, 3), dtype=np.uint8)
    for c in [(0, 1), (1, 0), (1, 1), (1, 2), (2, 1)]:
        g[c] = 1
    r = greedy_route(g, start=(1, 1))
    assert r == [(1, 1), (0, 1), (1, 1), (1, 0), (1, 1), (1, 2), (1, 1), (2, 1)]


def test_custom_start_and_single_cell():
    g = make_map("M6", 20)
    assert validate_route(g, greedy_route(g, start=(10, 10)))
    one = np.ones((1, 1), dtype=np.uint8)
    assert greedy_route(one) == [(0, 0)]


def test_g2_default_off_and_deterministic():
    g = make_map("M5", 20)
    assert greedy_route(g) == greedy_route(g, keep_heading=False)
    assert greedy_route(g, keep_heading=True) == greedy_route(g, keep_heading=True)


@pytest.mark.parametrize("code", MAP_CODES)
@pytest.mark.parametrize("n", SCALES)
def test_g2_full_valid_coverage(code, n):
    g = make_map(code, n)
    assert validate_route(g, greedy_route(g, keep_heading=True))


def test_g2_square_is_spiral():
    # G2 держит курс: вниз по левому краю, затем вдоль нижнего края (G1 пошёл бы вверх по столбцу 1)
    g = make_map("M1", 20)
    r = greedy_route(g, keep_heading=True)
    assert r[19] == (19, 0) and r[20] == (19, 1) and r[21] == (19, 2)
    assert len(r) - 1 == 400 - 1 and revisit_count(r) == 0
    assert r != greedy_route(g)


def test_errors():
    g = make_map("M5", 20)
    with pytest.raises(ValueError):
        greedy_route(g, start=(0, 10))                    # клетка вне поля
    with pytest.raises(ValueError):
        greedy_route(g, direction_order=((0, 1), (0, -1)))
    with pytest.raises(ValueError):
        greedy_route(np.zeros((3, 3), dtype=np.uint8))
    g2 = np.zeros((3, 3), dtype=np.uint8)
    g2[0, 0] = g2[2, 2] = 1
    with pytest.raises(ValueError):                       # несвязное поле
        greedy_route(g2)
