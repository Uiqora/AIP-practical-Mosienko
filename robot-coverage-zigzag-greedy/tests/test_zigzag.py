import numpy as np
import pytest
from coverage_planning.maps import MAP_CODES, make_map
from coverage_planning.grid_utils import validate_route, revisit_count, bfs_path
from coverage_planning.zigzag import zigzag_route, zigzag_best

SCALES = [20, 40, 80]


def turns(route):
    steps = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(route, route[1:])]
    return sum(1 for s, t in zip(steps, steps[1:]) if s != t)


@pytest.mark.parametrize("code", MAP_CODES)
@pytest.mark.parametrize("n", SCALES)
@pytest.mark.parametrize("orient", ["rows", "cols"])
def test_full_valid_coverage(code, n, orient):
    g = make_map(code, n)
    assert validate_route(g, zigzag_route(g, orient))


@pytest.mark.parametrize("code", MAP_CODES)
def test_best_not_longer_than_either(code):
    g = make_map(code, 40)
    route, orient = zigzag_best(g)
    assert orient in ("rows", "cols")
    assert len(route) <= min(len(zigzag_route(g, "rows")), len(zigzag_route(g, "cols")))


def test_square_analytic():
    g = make_map("M1", 40)
    r = zigzag_route(g, "rows")
    assert r[0] == (0, 0)
    assert len(r) - 1 == 1600 - 1       # L = N - 1
    assert revisit_count(r) == 0
    assert turns(r) == 2 * (40 - 1)     # 2(H - 1)


def test_rectangle_orientation():
    g = make_map("M2", 40)  # 20 x 80
    rows, cols = zigzag_route(g, "rows"), zigzag_route(g, "cols")
    assert turns(rows) == 2 * (20 - 1)
    assert turns(cols) == 2 * (80 - 1)
    assert revisit_count(rows) == revisit_count(cols) == 0
    assert zigzag_best(g)[1] == "rows"


def test_u_shape_rows_have_revisits_cols_do_not():
    g = make_map("M5", 40)
    assert revisit_count(zigzag_route(g, "rows")) > 0
    route, orient = zigzag_best(g)
    assert orient == "cols"
    assert len(route) == int(g.sum()) and revisit_count(route) == 0


def test_comb_cols_better_than_rows():
    # у гребёнки проходы по столбцам тоже дают перекрытия (переход с края зубца
    # в следующий зубец идёт по нему же), но их заметно меньше, чем по строкам
    g = make_map("M7", 40)
    rows, cols = zigzag_route(g, "rows"), zigzag_route(g, "cols")
    assert 0 < revisit_count(cols) < revisit_count(rows)
    assert zigzag_best(g)[1] == "cols"


def test_bfs_path_stays_in_field_and_detects_unreachable():
    g = make_map("M5", 40)
    path = bfs_path(g, (0, 0), (0, 39))
    assert path[-1] == (0, 39) and all(g[c] == 1 for c in path)
    g2 = np.zeros((3, 3), dtype=np.uint8)
    g2[0, 0] = g2[2, 2] = 1
    with pytest.raises(ValueError):
        bfs_path(g2, (0, 0), (2, 2))


def test_empty_map_raises():
    with pytest.raises(ValueError):
        zigzag_route(np.zeros((3, 3), dtype=np.uint8))


@pytest.mark.parametrize("orient", ["rows", "cols"])
def test_corner_starts_are_optimal_on_square(orient):
    n = 20
    g = make_map("M1", n)
    for s in [(0, 0), (0, n - 1), (n - 1, 0), (n - 1, n - 1)]:
        r = zigzag_route(g, orient, start=s)
        assert r[0] == s
        assert validate_route(g, r)
        assert len(r) - 1 == n * n - 1
        assert turns(r) == 2 * (n - 1)
        assert revisit_count(r) == 0


@pytest.mark.parametrize("code", MAP_CODES)
def test_inner_start_valid_and_begins_at_start(code):
    g = make_map(code, 20)
    cells = np.argwhere(g)
    s = tuple(int(x) for x in cells[len(cells) // 2])
    for orient in ("rows", "cols"):
        r = zigzag_route(g, orient, start=s)
        assert r[0] == s
        assert validate_route(g, r)
