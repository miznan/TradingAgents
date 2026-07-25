"""Run one model panel across many analysis dates, unattended and resumable.

The scorer needs a sample it did not choose, so the dates come from a fixed
stride across a span rather than being picked by hand: choosing dates after
seeing the chart is how a backtest ends up measuring the author's hindsight.

Runs are resumable. A log that already ends in a rating is left alone, so an
interrupted batch can be restarted with the same command and will only run what
is missing. Hosted models share a small concurrency pool -- pushing more at a
provider is how the earlier 504s happened -- while a local model runs strictly
one at a time, since they contend for the same GPU.

Usage:
    python scripts/run_batch.py --out logs/batch \\
        --from 2022-01-05 --to 2026-01-07 --every 75 \\
        --model nvidia:nvidia/nemotron-3-super-120b-a12b \\
        --model nvidia:qwen/qwen3-next-80b-a3b-instruct
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

RATINGS = ("Buy", "Overweight", "Hold", "Underweight", "Sell")

# Providers that resolve their own endpoint are hosted; anything pointed at a
# local server contends for one GPU and must not run concurrently with itself.
LOCAL_PROVIDERS = frozenset({"openai_compatible", "openai"})

# The pipeline is long; a stall shows up as no output rather than an error, so a
# per-run ceiling keeps one hung request from holding the batch open all night.
RUN_TIMEOUT_SECONDS = 3 * 60 * 60

_print_lock = threading.Lock()

# venv layout differs by platform, and a wrong default here fails only at run
# time, inside a scheduled job, where nobody sees the error.
VENV_PYTHON = Path("venv/Scripts/python.exe") if os.name == "nt" else Path("venv/bin/python")


def log(message: str) -> None:
    with _print_lock:
        print(f"{datetime.now():%H:%M:%S}  {message}", flush=True)


@dataclass(frozen=True)
class Job:
    provider: str
    model: str
    ticker: str
    date: str
    path: Path

    @property
    def local(self) -> bool:
        return self.provider in LOCAL_PROVIDERS


def date_range(start: str, end: str, stride: int) -> list[str]:
    first = datetime.strptime(start, "%Y-%m-%d")
    last = datetime.strptime(end, "%Y-%m-%d")
    if last < first:
        raise SystemExit("--to is before --from")
    dates, cursor = [], first
    while cursor <= last:
        dates.append(cursor.strftime("%Y-%m-%d"))
        cursor += timedelta(days=stride)
    return dates


def already_done(path: Path) -> bool:
    """A finished run ends in the five-tier rating run_local.py prints last."""
    if not path.exists() or not path.stat().st_size:
        return False
    tail = path.read_text(encoding="utf-8", errors="replace").splitlines()
    last = next((line.strip() for line in reversed(tail) if line.strip()), "")
    return last in RATINGS


def slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", model.split("/")[-1].lower()).strip("-")


def run(job: Job, python: Path) -> tuple[Job, bool]:
    # The OPENAI_API_KEY in .env is an LM Studio placeholder; left set it is sent
    # to hosted providers, which reject it. Drop it for every run.
    env = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
    env["PYTHONIOENCODING"] = "utf-8"

    command = [
        str(python), "run_local.py",
        "--provider", job.provider,
        "--model", job.model,
        "--ticker", job.ticker,
        "--date", job.date,
    ]
    log(f"start  {slug(job.model)} @ {job.date}")
    with job.path.open("w", encoding="utf-8") as sink:
        try:
            subprocess.run(
                command, stdout=sink, stderr=subprocess.STDOUT, env=env,
                timeout=RUN_TIMEOUT_SECONDS, check=False,
            )
        except subprocess.TimeoutExpired:
            sink.write(f"\nbatch: aborted after {RUN_TIMEOUT_SECONDS}s\n")
            log(f"TIMEOUT {slug(job.model)} @ {job.date}")
            return job, False
    ok = already_done(job.path)
    log(f"{'done  ' if ok else 'FAILED'} {slug(job.model)} @ {job.date}")
    return job, ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="Directory for the run logs")
    parser.add_argument("--from", dest="start", required=True, help="First analysis date")
    parser.add_argument("--to", dest="end", required=True, help="Last analysis date")
    parser.add_argument("--every", type=int, default=75, help="Stride in days (default: 75)")
    parser.add_argument("--ticker", default="BTC-USD")
    parser.add_argument("--model", action="append", required=True, metavar="PROVIDER:MODEL",
                        help="Repeatable, e.g. nvidia:qwen/qwen3-next-80b-a3b-instruct")
    parser.add_argument("--concurrency", type=int, default=3,
                        help="Concurrent hosted runs (default: 3); local always runs one at a time")
    parser.add_argument("--python", type=Path, default=VENV_PYTHON)
    parser.add_argument("--dry-run", action="store_true", help="List the work and exit")
    args = parser.parse_args()

    specs = []
    for spec in args.model:
        provider, _, model = spec.partition(":")
        if not model:
            raise SystemExit(f"--model must be PROVIDER:MODEL, got {spec!r}")
        specs.append((provider, model))

    dates = date_range(args.start, args.end, args.every)
    # A 90-day horizon on a recent date has not closed, so the run would produce
    # a decision the scorer cannot grade. Better to say so than to burn the hours.
    unresolved = [d for d in dates
                  if datetime.strptime(d, "%Y-%m-%d") + timedelta(days=90) > datetime.now()]

    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [
        Job(provider, model, args.ticker, date,
            args.out / f"{slug(model)}_{date.replace('-', '')}.log")
        for provider, model in specs
        for date in dates
    ]
    pending = [j for j in jobs if not already_done(j.path)]

    print(f"{len(dates)} dates x {len(specs)} models = {len(jobs)} runs; "
          f"{len(jobs) - len(pending)} already complete, {len(pending)} to run")
    print(f"dates: {', '.join(dates)}")
    if unresolved:
        print(f"note: {len(unresolved)} date(s) have no closed 90-day window yet "
              f"({', '.join(unresolved)})")
    if args.dry_run:
        return 0
    if not pending:
        print("nothing to do")
        return 0

    local = [j for j in pending if j.local]
    hosted = [j for j in pending if not j.local]
    failures: list[Job] = []

    def drain(queue: list[Job], workers: int, label: str) -> None:
        if not queue:
            return
        log(f"{label}: {len(queue)} runs, {workers} at a time")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run, job, args.python) for job in queue]
            for future in as_completed(futures):
                job, ok = future.result()
                if not ok:
                    failures.append(job)

    # Local and hosted work do not compete for the same resource, so the two
    # pools run side by side; within each, the limits above apply.
    threads = [
        threading.Thread(target=drain, args=(hosted, max(args.concurrency, 1), "hosted")),
        threading.Thread(target=drain, args=(local, 1, "local")),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    print(f"\nbatch finished: {len(pending) - len(failures)} succeeded, {len(failures)} failed")
    for job in failures:
        print(f"  failed: {slug(job.model)} @ {job.date}  ({job.path.name})")
    if failures:
        print("re-run the same command to retry only these")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
