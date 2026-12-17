"""Запуск эксперимента этапа 5: python scripts/03_run_experiment.py [--scales 20 40 80] ..."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from coverage_planning.maps import MAP_CODES
from coverage_planning import experiment as ex


def main():
    p = argparse.ArgumentParser(description="Эксперимент: змейка и жадный алгоритм на картах M1-M8")
    p.add_argument("--maps", nargs="+", default=list(MAP_CODES), choices=MAP_CODES)
    p.add_argument("--scales", nargs="+", type=int, default=list(ex.SCALES))
    p.add_argument("--algorithms", nargs="+", default=list(ex.ALGORITHMS), choices=ex.ALGORITHMS)
    p.add_argument("--seed", type=int, default=ex.SEED)
    p.add_argument("--n-random", type=int, default=ex.N_RANDOM)
    p.add_argument("--out", default=str(ROOT / "results" / "raw" / "stage5_runs.csv"))
    a = p.parse_args()

    rows, sec = ex.timed_run(map_codes=a.maps, scales=a.scales, algorithms=a.algorithms,
                             seed=a.seed, n_random=a.n_random, log=print)
    ex.save_csv(rows, a.out)
    proto = Path(a.out).with_name("stage5_protocol.json")
    ex.save_protocol(proto, {"maps": a.maps, "scales": a.scales, "algorithms": a.algorithms,
                             "seed": a.seed, "n_random": a.n_random}, len(rows), sec)
    print(f"Готово: {len(rows)} запусков за {sec:.1f} с, все маршруты прошли проверку (C = 100).")
    print(f"CSV: {a.out}\nПротокол: {proto}")


if __name__ == "__main__":
    main()
