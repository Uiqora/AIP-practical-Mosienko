"""Рисунки: карты полей (этап 1), маршруты (этапы 2-3), графики (этап 6)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from .maps import MAP_CODES, MAP_TITLES, make_map


def draw_maps(n, path):
    """Обзорный рисунок всех карт одного масштаба."""
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    cmap = ListedColormap(["#ffffff", "#8fbf7f"])
    for ax, code in zip(axes.ravel(), MAP_CODES):
        g = make_map(code, n)
        ax.imshow(g, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"{code}: {MAP_TITLES[code]}\n{g.shape[0]}×{g.shape[1]}, N={int(g.sum())}", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#888")
    plt.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
