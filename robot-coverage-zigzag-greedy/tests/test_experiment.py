import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
from coverage_planning.maps import MAP_CODES, make_map
from coverage_planning.grid_utils import validate_route
from coverage_planning import experiment as ex


@pytest.mark.parametrize("code", MAP_CODES)
def test_starts_are_free_unique_and_reproducible(code):
    g = make_map(code, 20)
    s1 = ex.pick_starts(g, code, 20, seed=1)
    s2 = ex.pick_starts(g, code, 20, seed=1)
    s3 = ex.pick_starts(g, code, 20, seed=2)
    cells = [c for c, _ in s1]
    assert s1 == s2 and s1 != s3
    assert len(set(cells)) == len(cells)
    assert all(g[c] == 1 for c in cells)
    assert 1 <= sum(k == "corner" for _, k in s1) <= 4
    assert sum(k == "random" for _, k in s1) == 20


def test_square_corners():
    g = make_map("M1", 20)
    assert ex.corner_starts(g) == [(0, 0), (0, 19), (19, 0), (19, 19)]


@pytest.mark.parametrize("algorithm", ex.ALGORITHMS)
@pytest.mark.parametrize("code", ["M1", "M5", "M7", "M8"])
def test_every_algorithm_starts_at_start_and_covers(algorithm, code):
    g = make_map(code, 20)
    for cell, _ in ex.pick_starts(g, code, 20, n_random=3):
        r = ex.build_route(algorithm, g, cell)
        assert r[0] == cell and validate_route(g, r)


def test_run_experiment_rows_and_csv(tmp_path):
    rows = ex.run_experiment(map_codes=["M1", "M5"], scales=[20], n_random=2)
    assert len(rows) == 2 * len(ex.ALGORITHMS) * (4 + 2)
    assert all(set(r) == set(ex.COLUMNS) and r["C"] == 100 for r in rows)
    path = tmp_path / "r.csv"
    ex.save_csv(rows, path)
    back = ex.load_csv(path)
    assert len(back) == len(rows) and back[0]["L"] == rows[0]["L"]
    ex.save_protocol(tmp_path / "p.json", {"seed": 1}, len(rows), 0.5)
    assert (tmp_path / "p.json").exists()


def test_same_starts_for_all_algorithms():
    rows = ex.run_experiment(map_codes=["M3"], scales=[20], n_random=3)
    by_alg = {a: [r["start"] for r in rows if r["algorithm"] == a] for a in ex.ALGORITHMS}
    assert len({tuple(v) for v in by_alg.values()}) == 1


def test_square_corner_start_matches_analytic():
    rows = ex.run_experiment(map_codes=["M1"], scales=[20], algorithms=["zigzag_rows"], n_random=0)
    r = next(r for r in rows if r["start"] == "0_0")
    assert (r["L"], r["K"], r["rho"]) == (399, 2 * 19, 0)
