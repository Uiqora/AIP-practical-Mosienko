import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import math
import numpy as np
import pytest
from coverage_planning import analysis as an
from coverage_planning import experiment as ex


@pytest.fixture(scope="module")
def rows():
    return ex.run_experiment(map_codes=["M1", "M3", "M5"], scales=[20], n_random=4)


def test_holm_known_values():
    assert an.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    out = an.holm([0.5, float("nan"), 0.01])
    assert math.isnan(out[1]) and out[2] == pytest.approx(0.02) and out[0] == pytest.approx(0.5)


def test_delta_pct_and_zero_denominator():
    assert an.delta_pct(90, 100) == pytest.approx(-10.0)
    assert math.isnan(an.delta_pct(1, 0))


def test_wilcoxon_safe_identical_and_different():
    assert an.wilcoxon_safe([1, 2, 3], [1, 2, 3]) == (0.0, 1.0)
    w, p = an.wilcoxon_safe(list(range(1, 11)), [x + 1 + 0.1 * x for x in range(1, 11)])
    assert p < 0.01


def test_spearman_safe_constant_and_monotone():
    assert math.isnan(an.spearman_safe([1, 1, 1, 1], [1, 2, 3, 4])[0])
    assert an.spearman_safe([1, 2, 3, 4], [10, 20, 30, 40])[0] == pytest.approx(1.0)


def test_turn_verdict():
    # d_l = +10, d_k = -5: жадный дольше, но реже поворачивает, выигрывает при t > 2
    t, v = an.turn_verdict(10, -5)
    assert t == pytest.approx(2.0) and v == "first_if_t_above"
    assert an.turn_verdict(-4, -1)[1] == "first_always"
    assert an.turn_verdict(5, 0)[1] == "second_always"
    assert an.turn_verdict(-10, 5)[1] == "first_if_t_below"


def test_index_and_check(rows):
    idx = an.build_index(rows)
    assert set(idx) == {("M1", 20), ("M3", 20), ("M5", 20)}
    an.check_rows(rows)
    broken = [dict(r) for r in rows]
    broken[0]["C"] = 99.0
    with pytest.raises(ValueError):
        an.check_rows(broken)
    with pytest.raises(ValueError):
        an.check_rows([r for r in rows if not (r["algorithm"] == "greedy_g2" and r["start"] == rows[0]["start"])])


def test_delta_matches_manual_recomputation(rows):
    idx = an.build_index(rows)
    d = {(r["pair"], r["map"]): r for r in an.delta_table(idx)}
    r = d[(an.pair_name(an.MAIN_PAIR), "M5")]
    by = idx[("M5", 20)]
    starts = sorted(by["greedy_g1"])
    best_g = [min(by["greedy_g1"][s]["L"], by["greedy_g2"][s]["L"]) for s in starts]
    best_z = [min(by["zigzag_rows"][s]["L"], by["zigzag_cols"][s]["L"]) for s in starts]
    assert r["L_a"] == pytest.approx(np.mean(best_g)) and r["L_b"] == pytest.approx(np.mean(best_z))
    assert r["dL_pct"] == pytest.approx((np.mean(best_g) - np.mean(best_z)) / np.mean(best_z) * 100)
    assert r["n_starts"] == len(starts)


def test_best_not_worse_than_members(rows):
    idx = an.build_index(rows)
    d = {(r["pair"], r["map"]): r for r in an.delta_table(idx)}
    for m in ("M1", "M3", "M5"):
        best = d[(an.pair_name(an.MAIN_PAIR), m)]["L_a"]
        assert best <= d[(an.pair_name(("greedy_g1", an.BEST_Z)), m)]["L_a"] + 1e-9
        assert best <= d[(an.pair_name(("greedy_g2", an.BEST_Z)), m)]["L_a"] + 1e-9


def test_summary_has_all_algorithms(rows):
    s = an.summary_table(an.build_index(rows))
    assert len(s) == 3 * len(ex.ALGORITHMS)
    assert all(r["L_std"] >= 0 and r["n_starts"] == 8 for r in s)


def test_wilcoxon_counts_add_up(rows):
    w = an.wilcoxon_table(an.build_index(rows))
    assert all(r["n_win"] + r["n_tie"] + r["n_loss"] == r["n_starts"] for r in w)
    assert all(0 <= r["p_holm"] <= 1 for r in w if not math.isnan(r["p_holm"]))


def test_sensitivity_consistent_with_csv_t(rows):
    idx = an.build_index(rows)
    sens, brk = an.sensitivity_tables(idx, t_turns=(2,))
    d = {(r["pair"], r["map"]): r for r in an.delta_table(idx)}
    for s in sens:
        ref = d[(s["pair"], s["map"])]
        assert s["T_a"] == pytest.approx(ref["T_a"]) and s["T_b"] == pytest.approx(ref["T_b"])
    assert len(brk) == 3


def test_run_analysis_writes_files(rows, tmp_path):
    tables = an.run_analysis(rows, tmp_path, protocol={"zigzag_start_mode": "prefix"})
    for name in ("summary", "delta", "wilcoxon", "spearman", "sensitivity", "breakeven"):
        assert (tmp_path / f"stage6_{name}.csv").stat().st_size > 0
    text = (tmp_path / "stage6_report.md").read_text(encoding="utf-8")
    assert "Масштаб n = 20" in text and "prefix" in text
    assert tables["delta"]


def test_start_kind_filter(rows, tmp_path):
    t = an.run_analysis(rows, tmp_path, start_kind="corner")
    assert all(r["n_starts"] <= 4 for r in t["delta"])
