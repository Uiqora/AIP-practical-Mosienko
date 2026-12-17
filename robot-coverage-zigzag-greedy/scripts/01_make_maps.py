"""Этап 1: карты полей, таблица показателей формы, обзорный рисунок.
Запуск из корня репозитория: python scripts/01_make_maps.py"""
import pandas as pd

from coverage_planning.config import SCALES
from coverage_planning.maps import MAP_CODES, MAP_TITLES, make_map, shape_stats
from coverage_planning.visualize import draw_maps

rows = []
for code in MAP_CODES:
    for n in SCALES:
        rows.append({"map": code, "name": MAP_TITLES[code], "scale": n,
                     **shape_stats(make_map(code, n))})
df = pd.DataFrame(rows)
df.to_csv("results/tables/table1_maps.csv", index=False, encoding="utf-8-sig")
draw_maps(40, "figures/fig_maps_n40.png")
print(df.to_string(index=False))
