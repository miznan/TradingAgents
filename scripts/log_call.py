"""Record a live pipeline call, then grade it once the horizon closes.

A backtest can be re-run until it flatters you; a call written down before the
outcome exists cannot. This keeps the paper-trading ledger: one row per call,
appended when the call is made, and filled in later with what the market did.

The ledger is the evidence that matters. Everything in benchmarks/runs.csv was
scored after the fact on dates chosen with hindsight available; these rows were
committed blind.

Usage:
    python scripts/log_call.py --model nvidia/nemotron-3-super-120b-a12b
    python scripts/log_call.py --mark
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_report import parse_run  # noqa: E402

FIELDS = (
    "analysis_date", "logged_at", "model", "ticker", "decision", "rating",
    "price", "horizon_days", "price_later", "return_pct", "correct", "log",
)

DEFAULT_HORIZON = 30

# venv layout differs by platform, and a wrong default here fails only at run
# time, inside a scheduled job, where nobody sees the error.
VENV_PYTHON = Path("venv/Scripts/python.exe") if os.name == "nt" else Path("venv/bin/python")


def price_on(ticker: str, date: str) -> float | None:
    """Close for one date, or None when the market had no print that day."""
    import yfinance as yf

    start = datetime.strptime(date, "%Y-%m-%d")
    frame = yf.download(
        ticker, start=start.strftime("%Y-%m-%d"),
        end=(start + timedelta(days=1)).strftime("%Y-%m-%d"),
        progress=False, auto_adjust=True,
    )
    if frame.empty:
        return None
    closes = frame["Close"]
    if hasattr(closes, "columns"):
        closes = closes.iloc[:, 0]
    return float(closes.iloc[0])


def read_ledger(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_ledger(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def record(args: argparse.Namespace) -> int:
    date = args.date or datetime.now().strftime("%Y-%m-%d")
    rows = read_ledger(args.out)
    if any(r["analysis_date"] == date and r["model"] == args.model for r in rows):
        print(f"{args.model} already logged for {date}; nothing to do")
        return 0

    args.log_dir.mkdir(parents=True, exist_ok=True)
    slug = args.model.split("/")[-1]
    log_path = args.log_dir / f"{slug}_{date.replace('-', '')}.log"

    # The OPENAI_API_KEY in .env is an LM Studio placeholder that hosted
    # providers reject, so it is dropped for every run.
    env = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
    env["PYTHONIOENCODING"] = "utf-8"
    command = [
        str(args.python), "run_local.py", "--provider", args.provider,
        "--model", args.model, "--ticker", args.ticker, "--date", date,
    ]
    print(f"running {slug} on {args.ticker} @ {date}")
    with log_path.open("w", encoding="utf-8") as sink:
        subprocess.run(command, stdout=sink, stderr=subprocess.STDOUT, env=env, check=False)

    run = parse_run(log_path)
    if not run.completed:
        print(f"run did not finish; nothing logged (see {log_path})", file=sys.stderr)
        return 1

    price = price_on(args.ticker, date)
    rows.append({
        "analysis_date": date,
        "logged_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "model": args.model,
        "ticker": args.ticker,
        "decision": run.decision,
        "rating": run.rating,
        "price": f"{price:.2f}" if price is not None else "",
        "horizon_days": str(args.horizon),
        "price_later": "",
        "return_pct": "",
        "correct": "",
        "log": log_path.name,
    })
    rows.sort(key=lambda r: (r["analysis_date"], r["model"]))
    write_ledger(args.out, rows)
    print(f"logged {run.decision} ({run.rating}) at {price} -> {args.out}")
    return 0


def mark(args: argparse.Namespace) -> int:
    """Fill in outcomes for every row whose horizon has closed."""
    rows = read_ledger(args.out)
    if not rows:
        print("ledger is empty", file=sys.stderr)
        return 1

    today = datetime.now()
    filled = 0
    for row in rows:
        if row["return_pct"] or not row["price"]:
            continue
        horizon = int(row["horizon_days"] or DEFAULT_HORIZON)
        due = datetime.strptime(row["analysis_date"], "%Y-%m-%d") + timedelta(days=horizon)
        if due > today:
            continue
        later = price_on(row["ticker"], due.strftime("%Y-%m-%d"))
        if later is None:
            continue
        start = float(row["price"])
        change = later / start - 1
        row["price_later"] = f"{later:.2f}"
        row["return_pct"] = f"{change * 100:+.2f}"
        # HOLD makes no directional claim, so it is graded as neither right nor wrong.
        if row["decision"] == "BUY":
            row["correct"] = str(int(change > 0))
        elif row["decision"] == "SELL":
            row["correct"] = str(int(change < 0))
        filled += 1

    write_ledger(args.out, rows)
    open_rows = sum(1 for r in rows if not r["return_pct"])
    graded = [r for r in rows if r["correct"] in ("0", "1")]
    print(f"marked {filled} row(s); {open_rows} still open, {len(graded)} directional calls graded")
    if graded:
        hits = sum(1 for r in graded if r["correct"] == "1")
        print(f"live record so far: {hits}/{len(graded)} correct")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mark", action="store_true",
                        help="Grade rows whose horizon has closed instead of running the pipeline")
    parser.add_argument("--model", default="nvidia/nemotron-3-super-120b-a12b")
    parser.add_argument("--provider", default="nvidia")
    parser.add_argument("--ticker", default="BTC-USD")
    parser.add_argument("--date", default=None, help="Analysis date (default: today)")
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON,
                        help=f"Days until the call is graded (default: {DEFAULT_HORIZON})")
    parser.add_argument("--out", type=Path, default=Path("benchmarks/paper_trades.csv"))
    parser.add_argument("--log-dir", type=Path, default=Path("logs/live"))
    parser.add_argument("--python", type=Path, default=VENV_PYTHON)
    args = parser.parse_args()

    return mark(args) if args.mark else record(args)


if __name__ == "__main__":
    raise SystemExit(main())
