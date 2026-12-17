"""Статистика и анализ влияния формы поля (этап 6, задача 4).

Вход - строки эксперимента этапа 5 (`experiment.load_csv`). Все числа считаются
из этих строк, ничего не подставляется вручную.

Сравниваемые пары (greedy, zigzag):
  * best_greedy / best_zigzag - основная: на каждом старте берётся лучшая (по L)
    из двух версий жадного (G1, G2) и из двух ориентаций змейки (rows, cols);
    при равенстве L берётся первая в порядке ZIGZAG / GREEDY (rows, G1);
  * greedy_g1 / best_zigzag, greedy_g2 / best_zigzag - каждая версия жадного
    против лучшей змейки;
  * greedy_g2 / greedy_g1 - влияние правила сохранения курса.

Относительная разница: delta = (X_greedy - X_zigzag) / X_zigzag * 100 %, считается
по средним по стартам (для L, K, T, E). Для rho знаменатель может быть нулём,
поэтому берётся абсолютная разность d_rho. delta < 0 - первый алгоритм лучше
(значение меньше).

Критерий Уилкоксона применяется к парам значений на одном и том же старте
(внутри карты и масштаба); p-значения корректируются по Холму внутри каждой
пары алгоритмов и метрики. Корреляция Спирмена считается между показателями
формы (V, rows_multi, cols_multi) и разницей алгоритмов по точкам
"карта x масштаб". Чувствительность к t_turn: T пересчитывается из L и K
(t_step = 1), эксперимент заново не запускается.
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ZIGZAG = ("zigzag_rows", "zigzag_cols")
GREEDY = ("greedy_g1", "greedy_g2")
BEST_G, BEST_Z = "best_greedy", "best_zigzag"
MAIN_PAIR = (BEST_G, BEST_Z)
PAIRS = (MAIN_PAIR, ("greedy_g1", BEST_Z), ("greedy_g2", BEST_Z), ("greedy_g2", "greedy_g1"))
SUMMARY_METRICS = ("L", "K", "K180", "rho", "T", "E")
TEST_METRICS = ("L", "K", "T")
FACTORS = ("V", "rows_multi", "cols_multi")
SPEARMAN_TARGETS = ("dL_pct", "dK_pct", "dT_pct", "rho_a", "rho_b")
T_TURNS = (1, 2, 3, 4, 5)
ALPHA = 0.05
NAN = float("nan")


# ---------- вспомогательные функции ----------

def pair_name(pair):
    return f"{pair[0]}__vs__{pair[1]}"


def holm(pvalues):
    """Поправка Холма; nan остаются nan и в число проверок не входят."""
    p = list(pvalues)
    valid = sorted((i for i, v in enumerate(p) if not math.isnan(v)), key=lambda i: p[i])
    m = len(valid)
    out = [NAN] * len(p)
    running = 0.0
    for rank, i in enumerate(valid):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def delta_pct(x_a, x_b):
    """(x_a - x_b) / x_b * 100; nan, если x_b = 0."""
    return NAN if x_b == 0 else (x_a - x_b) / x_b * 100.0


def wilcoxon_safe(x, y):
    """(W, p) критерия Уилкоксона для парных выборок; если все разности нулевые, (0, 1)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if not np.any(x != y):
        return 0.0, 1.0
    try:
        r = stats.wilcoxon(x, y)
        return float(r.statistic), float(r.pvalue)
    except ValueError:
        return NAN, NAN


def spearman_safe(x, y):
    """(rs, p) корреляции Спирмена; nan, если выборка постоянна или точек меньше трёх."""
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return NAN, NAN
    r = stats.spearmanr(x, y)
    return float(r.statistic), float(r.pvalue)


def turn_verdict(d_l, d_k):
    """Когда первый алгоритм выигрывает по T = L + K * t_turn.

    d_l, d_k - разности средних L и K (первый минус второй). Первый лучше, если
    d_l + d_k * t < 0. Возвращает (t_star, код), t_star = -d_l / d_k.
    """
    if d_k == 0:
        return NAN, ("first_always" if d_l < 0 else "second_always")
    t_star = -d_l / d_k
    if d_k < 0:
        return t_star, ("first_always" if t_star <= 0 else "first_if_t_above")
    return t_star, ("second_always" if t_star <= 0 else "first_if_t_below")


def write_table(rows, path):
    """Записать список словарей в CSV (пустой список - пустой файл)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


# ---------- индекс, проверка, выбор версий ----------

def build_index(rows):
    """{(карта, масштаб): {алгоритм: {старт: строка}}}, ключи отсортированы."""
    tmp = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        tmp[(r["map"], r["scale"])][r["algorithm"]][r["start"]] = r
    return {k: dict(tmp[k]) for k in sorted(tmp)}


def check_rows(rows):
    """Проверка данных: C = 100 везде, наборы стартов совпадают у всех алгоритмов карты и масштаба."""
    if not rows:
        raise ValueError("нет данных для анализа")
    bad = [r for r in rows if abs(r["C"] - 100.0) > 1e-9]
    if bad:
        raise ValueError(f"в данных есть маршруты с C != 100 (например {bad[0]['map']} {bad[0]['algorithm']})")
    for key, by_alg in build_index(rows).items():
        sets = {a: frozenset(d) for a, d in by_alg.items()}
        if len(set(sets.values())) != 1:
            raise ValueError(f"наборы стартов различаются у алгоритмов: {key}")


def _candidates(by_alg, name):
    if name == BEST_G:
        return [a for a in GREEDY if a in by_alg]
    if name == BEST_Z:
        return [a for a in ZIGZAG if a in by_alg]
    return [name] if name in by_alg else []


def pair_available(by_alg, pair):
    return all(_candidates(by_alg, n) for n in pair)


def chosen_rows(by_alg, name, starts):
    """Строки алгоритма name по списку стартов; для best_* - лучшая по L (при равенстве первая)."""
    cands = _candidates(by_alg, name)
    res = []
    for s in starts:
        a = min(cands, key=lambda alg: by_alg[alg][s]["L"])  # min берёт первую при равенстве
        res.append(by_alg[a][s])
    return res


def _starts(by_alg):
    first = next(iter(by_alg.values()))
    return sorted(first)


def _mean(rows, key):
    return float(np.mean([r[key] for r in rows]))


# ---------- таблицы ----------

def summary_table(idx):
    """Среднее и стандартное отклонение (ddof = 1) метрик по стартам для каждого алгоритма."""
    out = []
    for (code, n), by_alg in idx.items():
        for alg, d in by_alg.items():
            rs = list(d.values())
            row = {"map": code, "scale": n, "algorithm": alg, "n_starts": len(rs),
                   "N": rs[0]["N"], "V": rs[0]["V"]}
            for m in SUMMARY_METRICS:
                v = [r[m] for r in rs]
                row[f"{m}_mean"] = float(np.mean(v))
                row[f"{m}_std"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            out.append(row)
    return out


def delta_table(idx, pairs=PAIRS):
    """Средние метрик двух алгоритмов и их относительные разности по картам и масштабам."""
    out = []
    for pair in pairs:
        for (code, n), by_alg in idx.items():
            if not pair_available(by_alg, pair):
                continue
            starts = _starts(by_alg)
            ra, rb = chosen_rows(by_alg, pair[0], starts), chosen_rows(by_alg, pair[1], starts)
            row = {"pair": pair_name(pair), "map": code, "scale": n, "n_starts": len(starts),
                   "V": ra[0]["V"], "rows_multi": ra[0]["rows_multi"], "cols_multi": ra[0]["cols_multi"]}
            for m in ("L", "K", "T", "E"):
                a, b = _mean(ra, m), _mean(rb, m)
                row[f"{m}_a"], row[f"{m}_b"], row[f"d{m}_pct"] = a, b, delta_pct(a, b)
            row["rho_a"], row["rho_b"] = _mean(ra, "rho"), _mean(rb, "rho")
            row["d_rho"] = row["rho_a"] - row["rho_b"]
            out.append(row)
    return out


def wilcoxon_table(idx, pairs=PAIRS, metrics=TEST_METRICS):
    """Парный критерий Уилкоксона по стартам; побед/ничьих/поражений первого алгоритма."""
    out = []
    for pair in pairs:
        for m in metrics:
            block = []
            for (code, n), by_alg in idx.items():
                if not pair_available(by_alg, pair):
                    continue
                starts = _starts(by_alg)
                xa = [r[m] for r in chosen_rows(by_alg, pair[0], starts)]
                xb = [r[m] for r in chosen_rows(by_alg, pair[1], starts)]
                d = np.asarray(xa, dtype=float) - np.asarray(xb, dtype=float)
                w, p = wilcoxon_safe(xa, xb)
                block.append({"pair": pair_name(pair), "metric": m, "map": code, "scale": n,
                              "n_starts": len(starts), "n_win": int((d < 0).sum()),
                              "n_tie": int((d == 0).sum()), "n_loss": int((d > 0).sum()),
                              "median_diff": float(np.median(d)), "W": w, "p": p})
            for row, ph in zip(block, holm([b["p"] for b in block])):
                row["p_holm"] = ph
                out.append(row)
    return out


def spearman_table(delta_rows, pair=MAIN_PAIR, targets=SPEARMAN_TARGETS, factors=FACTORS):
    """Корреляция Спирмена показателей формы с разницей алгоритмов (по точкам карта x масштаб)."""
    rows = [r for r in delta_rows if r["pair"] == pair_name(pair)]
    scales = sorted({r["scale"] for r in rows})
    out = []
    for label, subset in [(str(n), [r for r in rows if r["scale"] == n]) for n in scales] + [("all", rows)]:
        for t in targets:
            for f in factors:
                rs, p = spearman_safe([r[f] for r in subset], [r[t] for r in subset])
                out.append({"pair": pair_name(pair), "scale": label, "target": t, "factor": f,
                            "n_points": len(subset), "rho_s": rs, "p": p})
    return out


def sensitivity_tables(idx, pair=MAIN_PAIR, t_turns=T_TURNS, t_step=1.0):
    """Чувствительность к t_turn: (таблица по t_turn, таблица порогов t*).

    T = L * t_step + K * t_turn пересчитывается из L и K выбранных маршрутов (выбор по L не меняется).
    """
    sens, brk = [], []
    for (code, n), by_alg in idx.items():
        if not pair_available(by_alg, pair):
            continue
        starts = _starts(by_alg)
        ra, rb = chosen_rows(by_alg, pair[0], starts), chosen_rows(by_alg, pair[1], starts)
        for t in t_turns:
            ta = float(np.mean([r["L"] * t_step + r["K"] * t for r in ra]))
            tb = float(np.mean([r["L"] * t_step + r["K"] * t for r in rb]))
            sens.append({"pair": pair_name(pair), "map": code, "scale": n, "t_turn": t,
                         "T_a": ta, "T_b": tb, "dT_pct": delta_pct(ta, tb)})
        d_l, d_k = _mean(ra, "L") - _mean(rb, "L"), _mean(ra, "K") - _mean(rb, "K")
        t_star, verdict = turn_verdict(d_l, d_k)
        brk.append({"pair": pair_name(pair), "map": code, "scale": n, "dL": d_l, "dK": d_k,
                    "t_star": t_star, "verdict": verdict})
    return sens, brk


# ---------- отчёт ----------

def _f(x, nd=1):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def _md(headers, body):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in body]
    return "\n".join(lines)


def build_report(tables, meta):
    """Текст отчёта (Markdown) по таблицам run_analysis; числа берутся только из таблиц."""
    main = pair_name(MAIN_PAIR)
    delta = [r for r in tables["delta"] if r["pair"] == main]
    scales = sorted({r["scale"] for r in delta})
    out = ["# Этап 6: результаты анализа", "",
           f"Строк эксперимента: {meta['n_rows']}; стартов фильтр: {meta['start_kind']}; "
           f"режим старта змейки: {meta.get('zigzag_start_mode', 'неизвестен (нет протокола)')}.",
           "", "Основная пара: лучшая из G1 и G2 против лучшей из rows и cols (по L на каждом старте). "
           "delta = (жадный - змейка) / змейка * 100 %, отрицательное значение - жадный лучше.", ""]
    for n in scales:
        out += [f"## Масштаб n = {n}: основная пара", "",
                _md(["Карта", "V", "L жадн.", "L змейка", "dL, %", "K жадн.", "K змейка", "dK, %",
                     "dT, %", "rho жадн.", "rho змейка"],
                    [[r["map"], _f(r["V"], 2), _f(r["L_a"]), _f(r["L_b"]), _f(r["dL_pct"]),
                      _f(r["K_a"]), _f(r["K_b"]), _f(r["dK_pct"]), _f(r["dT_pct"]),
                      _f(r["rho_a"], 3), _f(r["rho_b"], 3)] for r in delta if r["scale"] == n]), ""]
    out += ["## G1 и G2: dL, % каждой версии относительно лучшей змейки и G2 относительно G1", ""]
    maps = sorted({r["map"] for r in delta})
    byk = {(r["pair"], r["map"], r["scale"]): r for r in tables["delta"]}
    head = ["Карта"] + [f"{p} n={n}" for n in scales for p in ("G1", "G2", "G2/G1")]
    body = []
    for c in maps:
        row = [c]
        for n in scales:
            for p in (pair_name(("greedy_g1", BEST_Z)), pair_name(("greedy_g2", BEST_Z)),
                      pair_name(("greedy_g2", "greedy_g1"))):
                r = byk.get((p, c, n))
                row.append(_f(r["dL_pct"]) if r else "-")
        body.append(row)
    out += [_md(head, body), ""]
    wl = [r for r in tables["wilcoxon"] if r["pair"] == main and r["metric"] == "L"]
    out += [f"## Критерий Уилкоксона, основная пара, метрика L (p по Холму < {ALPHA})", "",
            _md(["Карта", "n", "побед жадного", "ничьих", "поражений", "медиана L_g - L_z", "p_Holm", "вывод"],
                [[r["map"], r["scale"], r["n_win"], r["n_tie"], r["n_loss"], _f(r["median_diff"]),
                  _f(r["p_holm"], 4),
                  ("жадный короче" if r["median_diff"] < 0 else "змейка короче") if r["p_holm"] < ALPHA
                  else "нет значимой разницы"] for r in wl]), ""]
    out += ["## Корреляция Спирмена (основная пара, точки карта x масштаб)", "",
            "При 8 точках на масштаб значимой на уровне 0,05 считается |rs| не меньше примерно 0,74; "
            "точки разных масштабов одной карты зависимы, поэтому строка all носит описательный характер.", "",
            _md(["Масштаб", "Показатель", "Фактор", "точек", "rs", "p"],
                [[r["scale"], r["target"], r["factor"], r["n_points"], _f(r["rho_s"], 2), _f(r["p"], 3)]
                 for r in tables["spearman"] if r["target"] in ("dL_pct", "dT_pct")]), ""]
    sens = tables["sensitivity"]
    ts = sorted({r["t_turn"] for r in sens})
    n_mid = scales[len(scales) // 2]
    out += [f"## Чувствительность к t_turn (dT, %, основная пара, n = {n_mid})", "",
            _md(["Карта"] + [f"t_turn={t}" for t in ts] + ["порог t*", "вывод"],
                [[c] + [_f(next(r["dT_pct"] for r in sens if r["map"] == c and r["scale"] == n_mid
                                and r["t_turn"] == t)) for t in ts]
                 + [_f(b["t_star"], 2), b["verdict"]]
                 for c in maps for b in tables["breakeven"] if b["map"] == c and b["scale"] == n_mid]), "",
            "Коды вывода: first_always - жадный лучше по T при любом t_turn; second_always - змейка не хуже; "
            "first_if_t_above / first_if_t_below - жадный лучше при t_turn выше / ниже порога t*.", ""]
    return "\n".join(out)


def run_analysis(rows, out_dir, t_turns=T_TURNS, start_kind="all", protocol=None):
    """Полный анализ: таблицы CSV и отчёт stage6_report.md в out_dir; возвращает словарь таблиц."""
    if start_kind != "all":
        rows = [r for r in rows if r["start_kind"] == start_kind]
    check_rows(rows)
    idx = build_index(rows)
    delta = delta_table(idx)
    sens, brk = sensitivity_tables(idx, t_turns=t_turns)
    tables = {"summary": summary_table(idx), "delta": delta, "wilcoxon": wilcoxon_table(idx),
              "spearman": spearman_table(delta), "sensitivity": sens, "breakeven": brk}
    out_dir = Path(out_dir)
    for name, t in tables.items():
        write_table(t, out_dir / f"stage6_{name}.csv")
    meta = {"n_rows": len(rows), "start_kind": start_kind}
    if protocol:
        meta["zigzag_start_mode"] = protocol.get("zigzag_start_mode")
    (out_dir / "stage6_report.md").write_text(build_report(tables, meta), encoding="utf-8")
    return tables
