import numpy as np
import pytest
from coverage_planning.maps import MAP_CODES, make_map, shape_stats, count_components

SCALES = [20, 40, 80]


@pytest.mark.parametrize("code", MAP_CODES)
@pytest.mark.parametrize("n", SCALES)
def test_single_component(code, n):
    assert count_components(make_map(code, n)) == 1


@pytest.mark.parametrize("code", MAP_CODES)
@pytest.mark.parametrize("n", SCALES)
def test_binary_and_nonempty(code, n):
    g = make_map(code, n)
    assert set(np.unique(g)) <= {0, 1}
    assert g.sum() > 0


def test_square():
    st = shape_stats(make_map("M1", 40))
    assert st["N"] == 1600 and st["V"] == 1.0 and st["row_segments"] == 40


def test_rect_aspect_and_area():
    g = make_map("M2", 40)
    assert g.shape == (20, 80) and g.sum() == 1600
    assert shape_stats(g)["aspect"] == 4.0


def test_convex_maps_have_single_row_segments():
    for code in ["M1", "M2", "M3"]:
        st = shape_stats(make_map(code, 40))
        assert st["rows_multi"] == 0 and st["cols_multi"] == 0


def test_l_shape_area():
    assert make_map("M4", 40).sum() == 1200


def test_nonconvex_have_V_below_one():
    for code in ["M4", "M5", "M6", "M7", "M8"]:
        assert shape_stats(make_map(code, 40))["V"] < 0.95


def test_u_shape_has_two_segments_in_cut_rows():
    st = shape_stats(make_map("M5", 40))
    assert st["rows_multi"] == 2 * 40 // 3  # 26 строк с вырезом
    assert st["cols_multi"] == 0


def test_orthogonally_convex_maps_have_no_split_lines():
    # Г- и Т-образное поля невыпуклые (V < 1), но и строки, и столбцы
    # пересекают их одним отрезком (ортогонально выпуклые)
    for code in ["M4", "M6"]:
        st = shape_stats(make_map(code, 40))
        assert st["rows_multi"] == 0 and st["cols_multi"] == 0


def test_comb_splits_rows_only():
    st = shape_stats(make_map("M7", 40))
    assert st["rows_multi"] > 0 and st["cols_multi"] == 0


def test_rotated_u_splits_rows_and_columns():
    for n in SCALES:
        st = shape_stats(make_map("M8", n))
        assert st["rows_multi"] > 0 and st["cols_multi"] > 0
        assert st["V"] < 0.95
