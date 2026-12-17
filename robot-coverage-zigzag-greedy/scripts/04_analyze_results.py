"""Анализ результатов этапа 5 (этап 6): python scripts/04_analyze_results.py [--start-kind all|corner|random]"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from coverage_planning import analysis as an
from coverage_planning.experiment import load_csv


def main():
    p = argparse.ArgumentParser(description="Статистика и анализ влияния формы (этап 6)")
    p.add_argument("--input", default=str(ROOT / "results" / "raw" / "stage5_runs.csv"))
    p.add_argument("--out-dir", default=str(ROOT / "results" / "tables"))
    p.add_argument("--start-kind", choices=["all", "corner", "random"], default="all")
    p.add_argument("--t-turns", nargs="+", type=float, default=list(an.T_TURNS))
    a = p.parse_args()

    src = Path(a.input)
    if not src.exists():
        sys.exit(f"Нет файла {src}: сначала выполните python scripts/03_run_experiment.py")
    proto_path = src.with_name("stage5_protocol.json")
    protocol = json.loads(proto_path.read_text(encoding="utf-8")) if proto_path.exists() else None

    tables = an.run_analysis(load_csv(src), a.out_dir, t_turns=a.t_turns,
                             start_kind=a.start_kind, protocol=protocol)
    main_rows = [r for r in tables["delta"] if r["pair"] == an.pair_name(an.MAIN_PAIR)]
    print(f"Готово: {len(main_rows)} точек карта x масштаб, таблицы и отчёт в {a.out_dir}")
    for r in main_rows:
        print(f"  {r['map']} n={r['scale']:>2}: dL = {r['dL_pct']:+6.1f} %, dK = {r['dK_pct']:+6.1f} %, "
              f"dT = {r['dT_pct']:+6.1f} %")
    print(f"Отчёт: {Path(a.out_dir) / 'stage6_report.md'}")


if __name__ == "__main__":
    main()
