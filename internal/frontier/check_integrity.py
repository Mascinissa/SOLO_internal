"""Measurement-integrity check for the scaling campaign.

The distributed executed-eval (dist_performance_eval.py) shards programs across many worker jobs using a
temp dir named `performance_dist_tmp_<timestamp>` at SECOND resolution. If two evals of the SAME experiment
directory start in the same second (e.g. many beam sizes of one seed submitted at once), they share that
temp dir and cross-contaminate chunks — so some programs' results end up computed from the WRONG beam
size's schedules. This script detects that: for each (dir, beam) it verifies every program's decoded
top-1 prediction appears in the results. A nonzero count means that cell is corrupted and must be re-run
(serially — see README.md).

Usage:
  python check_integrity.py --dirs <scaling_dir0> <scaling_dir1> ... [--eval-set benchmarks]
                            [--beams 1 2 3 4 5 6 7 8 10 15 20 25 30]
Exit code 0 = all clean, 1 = corruption found (prints the offending (seed,beam) cells).
"""
import argparse, json, os, sys

DEFAULT_BEAMS = [1, 2, 3, 4, 5, 6, 7, 8, 10, 15, 20, 25, 30]


def corrupted_programs(pred_file, res_file):
    """# programs whose decoded top-1 schedule is missing from the executed results (0 = clean)."""
    preds = json.load(open(pred_file))
    res = json.load(open(res_file))
    return sum(1 for p in preds
               if preds[p]["top_predictions"] and preds[p]["top_predictions"][0] not in res.get(p, {}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--eval-set", default="benchmarks")
    ap.add_argument("--beams", nargs="+", type=int, default=DEFAULT_BEAMS)
    args = ap.parse_args()
    es = args.eval_set

    print(f"integrity check ({es}): # programs where decoded top-1 is MISSING from results (0 = clean)")
    header = "seed/dir".ljust(46) + " ".join(f"B{b:<4}" for b in args.beams)
    print(header)
    bad = []
    for D in args.dirs:
        row = []
        for b in args.beams:
            pf = os.path.join(D, f"eval_predictions_{es}_BS{b}.json")
            rf = os.path.join(D, f"performance_results_{es}_BS{b}.json")
            if not (os.path.exists(pf) and os.path.exists(rf)):
                row.append("  - ")
                continue
            n = corrupted_programs(pf, rf)
            row.append(f"{n:4d}")
            if n:
                bad.append((D, b, n))
        print(os.path.basename(D.rstrip("/")).ljust(46) + " " + " ".join(row))

    if bad:
        print("\nCORRUPTED CELLS (re-evaluate these serially — one at a time per directory):")
        for D, b, n in bad:
            print(f"  {os.path.basename(D.rstrip('/'))}  beam {b}  ({n} programs)")
        sys.exit(1)
    print("\nALL CLEAN")


if __name__ == "__main__":
    main()
