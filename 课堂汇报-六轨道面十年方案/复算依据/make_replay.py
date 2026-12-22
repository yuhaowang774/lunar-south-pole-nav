"""Build replay_check.csv from the five logs produced by ops_10y/src/replay.py."""
import argparse
import csv
import math
from pathlib import Path

CASES = ("hybrid1", "hybrid2", "hybrid3", "hybrid50", "stress")
METRICS = ("min_alt_km", "sep_km", "sat_min", "ge5", "dv_mean", "dv_max", "burns")


def compare(root):
    for case in CASES:
        path = root / f"{case}.log"
        seen = set()
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            parts = line.split()
            if len(parts) != 7 or parts[1::2] != ["run", "archive", "difference"]:
                continue
            key = parts[0]
            if key not in METRICS or key in seen:
                raise ValueError(f"{path} unexpected or repeated metric {key}")
            run, archive, diff = map(float, parts[2::2])
            if not (math.isclose(run, archive, rel_tol=0, abs_tol=1e-12)
                    and math.isclose(diff, 0, abs_tol=1e-12)):
                raise ValueError(f"{path} mismatch {line}")
            seen.add(key)
            yield case, key, run, archive, diff
        if seen != set(METRICS):
            raise ValueError(f"{path} missing {set(METRICS) - seen}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(compare(args.logs))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "replay_check.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("case", "metric", "run", "archive", "difference"))
        writer.writerows(rows)
    print(f"Verified {len(rows)} values across {len(CASES)} replay cases.")
