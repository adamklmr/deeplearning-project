#!/usr/bin/env python3
"""
Per-repetition timing from the ORIGINAL gd_cluster_mlp.py logs (no change to the method code).  WRITTEN BY US.

The original script prints tqdm progress bars: 10 "Training surrogate model" bars (anchor refinement)
and one "Final model training" bar per repetition, then "Results saved. N/10 records so far."
We read the elapsed time each bar shows at its last update and sum them per repetition.

  python3 repro/parse_mlp_log_times.py logs/arc_gd_cluster_mlp_20.log [more logs ...]
  -> prints a table and writes logs/mlp_rep_times.csv
"""
import csv
import os
import re
import sys

BAR = re.compile(r"(Training surrogate model|Final model training):\s+\d+%\|[^|]*\|\s*(\d+)/(\d+)\s*\[([\d:]+)<")
SAVED = re.compile(r"Results saved\.\s*(\d+)/10")
EARLY = re.compile(r"Early stopping triggered at epoch (\d+)")
RES = re.compile(r"Best test error \(MAE\):\s*([\d.]+)")
TAU = re.compile(r"Best test Kendall's τ:\s*([-\d.]+)")


def secs(t):
    s = 0
    for p in t.split(":"):
        s = s * 60 + int(p)
    return s


def parse(path):
    text = open(path, "rb").read().decode("utf-8", "replace").replace("\r", "\n")
    k = re.search(r"_(\d+)\.log$", path)
    k = int(k.group(1)) if k else None
    reps, cur = [], None
    bar_kind, bar_n, bar_el = None, -1, 0
    surrogate, final, early, mae, tau = [], 0, None, None, None

    def close_bar():
        nonlocal bar_kind, final
        if bar_kind == "Training surrogate model":
            surrogate.append(bar_el)
        elif bar_kind == "Final model training":
            final = bar_el
        bar_kind = None

    for line in text.split("\n"):
        m = BAR.search(line)
        if m:
            kind, n, el = m.group(1), int(m.group(2)), secs(m.group(4))
            if kind != bar_kind or n < bar_n:  # a new bar started
                close_bar()
                bar_kind = kind
            bar_n, bar_el = n, el
            continue
        if (m := EARLY.search(line)):
            early = int(m.group(1))
        if (m := RES.search(line)):
            mae = float(m.group(1))
        if (m := TAU.search(line)):
            tau = float(m.group(1))
        if (m := SAVED.search(line)):
            close_bar()
            reps.append({
                "log": os.path.basename(path), "anchors": k, "rep": int(m.group(1)),
                "refine_s": sum(surrogate[-10:]), "final_train_s": final,
                "total_s": sum(surrogate[-10:]) + final,
                "early_stop_epoch": early if early is not None else "20000 (no stop)",
                "mae_pct": round(100 * mae, 4) if mae is not None else "", "kendall_tau": tau,
            })
            surrogate, final, early, mae, tau = [], 0, None, None, None
            bar_n = -1
    return reps


def main():
    rows = [r for p in sys.argv[1:] for r in parse(p)]
    if not rows:
        raise SystemExit("no finished repetitions found")
    out = os.path.join(os.path.dirname(sys.argv[1]) or ".", "mlp_rep_times.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'k':>4} {'rep':>4} {'refine s':>9} {'final s':>8} {'total s':>8} {'early stop':>16} {'MAE %':>8} {'tau':>7}")
    for r in rows:
        print(f"{r['anchors']:>4} {r['rep']:>4} {r['refine_s']:>9} {r['final_train_s']:>8} {r['total_s']:>8} "
              f"{str(r['early_stop_epoch']):>16} {r['mae_pct']:>8} {r['kendall_tau']:>7.4f}")
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
