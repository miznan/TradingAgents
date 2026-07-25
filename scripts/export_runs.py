"""Write the benchmark's run history to a CSV that outlives the log files.

The logs are large, live outside the repo and get cleaned up; the HTML boards
are a rendering, not a record. This is the record: one row per run, only the
mechanical fields, sorted so the file diffs cleanly when runs are appended.

Re-running it over the same directories is idempotent. Point it at more
directories and it rewrites the whole file, so the CSV always reflects every
log currently on disk rather than accumulating stale rows.

Usage:
    python scripts/export_runs.py <log-dir> [<log-dir> ...] -o benchmarks/runs.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_report import EXCLUDE, parse_run  # noqa: E402

FIELDS = (
    "model", "provider", "ticker", "date", "decision", "rating",
    "completed", "clean", "fallbacks", "tool_choice_errors",
    "quote_leaks", "market_leaks", "recursion", "tool_calls", "lines", "log",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_dir", type=Path, nargs="+")
    parser.add_argument("-o", "--output", type=Path, default=Path("benchmarks/runs.csv"))
    parser.add_argument("--glob", default="*.log")
    args = parser.parse_args()

    paths = [
        p
        for directory in args.log_dir
        for p in sorted(directory.glob(args.glob))
        if p.name not in EXCLUDE
    ]
    if not paths:
        print("no logs found", file=sys.stderr)
        return 1

    runs = [parse_run(p) for p in paths]
    # Sorted by model then date so appending a run touches one line, not the file.
    runs.sort(key=lambda r: (r.model, r.date, r.path.name))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for run in runs:
            writer.writerow({
                "model": run.model,
                "provider": run.provider,
                "ticker": run.ticker,
                "date": run.date,
                "decision": run.decision if run.completed else "",
                "rating": run.rating if run.completed else "",
                "completed": int(run.completed),
                "clean": int(run.clean),
                "fallbacks": run.fallbacks,
                "tool_choice_errors": run.tool_choice_errors,
                "quote_leaks": run.quote_leaks,
                "market_leaks": run.market_leaks,
                "recursion": int(run.recursion),
                "tool_calls": run.tool_calls,
                "lines": run.lines,
                "log": run.path.name,
            })

    models = len({r.model for r in runs})
    print(f"wrote {args.output} ({len(runs)} runs, {models} models)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
