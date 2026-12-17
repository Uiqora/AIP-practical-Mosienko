"""Генерация карт полей (задача 1).

Карта - двумерный массив numpy: 1 - свободная клетка (поле), 0 - вне поля.
Индексация: grid[i, j], i - строка (сверху вниз), j - столбец (слева направо).
Все карты строятся по параметру масштаба n (базовый размер в клетках).
"""
import numpy as np
from scipy.spatial import Delaunay
from scipy import ndimage

MAP_CODES = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"]

MAP_TITLES = {
    "M1": "Квадрат",
    "M2": "Прямоугольник 4:1",
    "M3": "Трапеция",
    "M4": "Г-образное поле",
    "M5": "П-образное поле",
    "M6": "Т-образное поле",
    "M7": "Гребёнка",
    "M8": "П-образное, повёрнутое на 45°",
}


def make_square(n):
    return np.ones((n, n), dtype=np.uint8)


def make_rect_4x1(n):
    # площадь n*n, соотношение сторон 4:1 (ширина 2n, высота n/2)
    h, w = max(n // 2, 2), 2 * n
    return np.ones((h, w), dtype=np.uint8)


def make_trapezoid(n):
    # верхнее основание n, нижнее n/2, высота n, симметрично относительно оси
    g = np.zeros((n, n), dtype=np.uint8)
    top, bottom = n, n // 2
    for i in range(n):
        width = round(top + (bottom - top) * i / (n - 1))
        left = (n - width) // 2
        g[i, left:left + width] = 1
    return g


def make_l_shape(n):
    g = np.ones((n, n), dtype=np.uint8)
    g[: n // 2, n // 2:] = 0  # вырезан правый верхний квадрант
    return g


def make_u_shape(n):
    g = np.ones((n, n), dtype=np.uint8)
    a = n // 3
    g[: 2 * n // 3, a: n - a] = 0  # вырезана центральная верхняя часть
    return g


def make_t_shape(n):
    g = np.zeros((n, n), dtype=np.uint8)
    a = n // 3
    g[:a, :] = 1  # верхняя перекладина
    g[:, a: n - a] = 1  # ножка
    return g


def make_comb(n):
    # 4 зубца и 3 промежутка шириной w, основание высотой 2w
    w = max(n // 7, 1)
    width = 7 * w
    g = np.zeros((n, width), dtype=np.uint8)
    g[n - 2 * w:, :] = 1  # основание
    for k in range(4):
        g[:, 2 * k * w: (2 * k + 1) * w] = 1  # зубцы
    return g


def make_u_rotated(n):
    """П-образное поле (как M5), повёрнутое на 45 градусов.

    У такого поля разрываются и строки, и столбцы сетки, поэтому
    ни одна ориентация проходов не избавляет змейку от переходов.
    """
    a = n // 3
    m = int(np.ceil(n * np.sqrt(2))) + 2
    c = (m - 1) / 2.0
    ii, jj = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    dy, dx = ii - c, jj - c
    t = np.pi / 4
    # обратный поворот в систему координат неповёрнутого П-образного поля
    x = dx * np.cos(t) + dy * np.sin(t) + n / 2.0
    y = -dx * np.sin(t) + dy * np.cos(t) + n / 2.0
    inside = (x >= 0) & (x < n) & (y >= 0) & (y < n)
    cut = (x >= a) & (x < n - a) & (y < 2 * n / 3.0)
    g = (inside & ~cut).astype(np.uint8)
    rows, cols = np.where(g == 1)
    return g[rows.min(): rows.max() + 1, cols.min(): cols.max() + 1]


_BUILDERS = {
    "M1": make_square, "M2": make_rect_4x1, "M3": make_trapezoid,
    "M4": make_l_shape, "M5": make_u_shape, "M6": make_t_shape,
    "M7": make_comb, "M8": make_u_rotated,
}


def make_map(code, n):
    """Вернуть карту по коду (M1..M7) и масштабу n."""
    return _BUILDERS[code](n)


# ---------- показатели формы ----------

def count_components(grid):
    """Число 4-связных компонент свободных клеток."""
    _, k = ndimage.label(grid)  # структура по умолчанию - 4-связность
    return k


def hull_cell_count(grid):
    """Число клеток, центры которых лежат в выпуклой оболочке центров свободных клеток."""
    pts = np.argwhere(grid == 1).astype(float)
    if len(pts) < 3:
        return len(pts)
    # вырожденный случай: все клетки на одной линии
    if np.linalg.matrix_rank(pts - pts.mean(axis=0)) < 2:
        return len(pts)
    h, w = grid.shape
    ii, jj = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    cand = np.column_stack([ii.ravel(), jj.ravel()]).astype(float)
    tri = Delaunay(pts)
    return int((tri.find_simplex(cand, tol=1e-9) >= 0).sum())


def row_segments(grid):
    """Список числа максимальных свободных отрезков в каждой строке."""
    res = []
    for row in grid:
        padded = np.concatenate([[0], row, [0]])
        res.append(int((np.diff(padded) == 1).sum()))
    return res


def shape_stats(grid):
    """Показатели формы поля для таблицы 1."""
    n_free = int(grid.sum())
    hull = hull_cell_count(grid)
    rs = row_segments(grid)
    cs = row_segments(grid.T)
    rows_i, cols_j = np.where(grid == 1)
    bb_h = int(rows_i.max() - rows_i.min() + 1)
    bb_w = int(cols_j.max() - cols_j.min() + 1)
    return {
        "H": bb_h,
        "W": bb_w,
        "N": n_free,
        "V": round(n_free / hull, 4),
        "aspect": round(max(bb_h, bb_w) / min(bb_h, bb_w), 2),
        "fill": round(n_free / (bb_h * bb_w), 4),
        "row_segments": int(sum(rs)),
        "col_segments": int(sum(cs)),
        "rows_multi": int(sum(1 for s in rs if s > 1)),
        "cols_multi": int(sum(1 for s in cs if s > 1)),
        "components": count_components(grid),
    }
