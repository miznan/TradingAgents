"""Score benchmark decisions against what the market actually did next.

The dashboard measures whether a model followed the protocol. This measures
whether its call made money, which is a different and harder question: it needs
prices from after the analysis date, so it can only ever run on dates that have
since resolved.

Two things it deliberately does not do. It does not pick the dates -- you do,
and choosing them after seeing the chart is how backtests come to lie. And it
does not smooth over a thin sample: the header prints the sample size, because
at N=3 the numbers are a plumbing test, not a result.

Usage:
    python scripts/score_runs.py <log-dir> [<log-dir> ...] [--horizons 7,30,90]
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_report import EXCLUDE, parse_run  # noqa: E402

# Spot, long-only: the realistic constraint. BUY takes the position, SELL and
# HOLD stay in cash. A long-short reading would flatter SELL calls by assuming a
# short the operator may not be able or willing to place.
POSITION = {"BUY": 1.0, "HOLD": 0.0, "SELL": 0.0}

# One side of a taker fee on a mainstream spot venue. A round trip pays it twice,
# which is why a strategy that trades often needs a large edge to survive.
FEE_PER_SIDE = 0.001


@dataclass(frozen=True)
class Scored:
    """One decision, paired with what the market did over the horizon."""

    model: str
    date: str
    decision: str
    forward_return: float

    def strategy_return(self) -> float:
        position = POSITION[self.decision]
        if not position:
            return 0.0
        return position * self.forward_return - 2 * FEE_PER_SIDE

    def directionally_right(self) -> bool | None:
        """None where the model declined to call a direction."""
        if self.decision == "BUY":
            return self.forward_return > 0
        if self.decision == "SELL":
            return self.forward_return < 0
        return None


def load_prices(ticker: str, start: str, end: str) -> dict[str, float]:
    """Daily closes as a date -> close mapping, fetched once for every run."""
    import yfinance as yf

    frame = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if frame.empty:
        raise SystemExit(f"no price data for {ticker} between {start} and {end}")
    closes = frame["Close"]
    if hasattr(closes, "columns"):  # yfinance returns a frame for a single ticker
        closes = closes.iloc[:, 0]
    return {index.strftime("%Y-%m-%d"): float(value) for index, value in closes.items()}


def forward_return(prices: dict[str, float], date: str, horizon: int) -> float | None:
    """Return over ``horizon`` calendar days, or None if either end is missing.

    Crypto trades daily so an exact match is the norm, but a missing print --
    a vendor gap, or a horizon running past the data -- must not be silently
    filled with the nearest available price: that would move the measurement
    date and quietly change what is being scored.
    """
    start = prices.get(date)
    if start is None:
        return None
    target = (datetime.strptime(date, "%Y-%m-%d") + timedelta(days=horizon)).strftime("%Y-%m-%d")
    end = prices.get(target)
    if end is None:
        return None
    return end / start - 1


def buy_and_hold(prices: dict[str, float], dates: list[str], horizon: int) -> float | None:
    """The baseline every strategy has to beat: hold the asset over the same windows."""
    returns = [r for d in dates if (r := forward_return(prices, d, horizon)) is not None]
    return sum(returns) / len(returns) if returns else None


def score(scored: list[Scored]) -> dict[str, object]:
    taken = [s for s in scored if POSITION[s.decision]]
    hits = [right for s in scored if (right := s.directionally_right()) is not None]
    return {
        "n": len(scored),
        "trades": len(taken),
        "mean_return": sum(s.strategy_return() for s in scored) / len(scored) if scored else 0.0,
        "hit_rate": sum(hits) / len(hits) if hits else None,
        "directional_calls": len(hits),
        "hits": sum(hits),
    }


def chance_of_hit_rate(hits: int, calls: int) -> float | None:
    """Probability a coin flip would match or beat this many correct calls.

    A hit rate above 50% invites the reading "it has an edge", which a small
    sample cannot support: 12 of 17 looks strong and happens by luck roughly one
    time in fourteen. Reported so the number is read against chance, not zero.
    """
    if not calls:
        return None
    from math import comb

    return sum(comb(calls, k) for k in range(hits, calls + 1)) / 2**calls


def _pct(value: float | None) -> str:
    return "     -" if value is None else f"{value * 100:+6.1f}%"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_dir", type=Path, nargs="+", help="Directories of captured run logs")
    parser.add_argument(
        "--horizons", default="7,30,90", help="Comma-separated forward windows, in days"
    )
    parser.add_argument("--glob", default="*.log", help="Log filename pattern")
    args = parser.parse_args()

    paths = [
        p
        for directory in args.log_dir
        for p in sorted(directory.glob(args.glob))
        if p.name not in EXCLUDE
    ]
    runs = [r for r in (parse_run(p) for p in paths) if r.completed and r.decision in POSITION]
    if not runs:
        print("no completed runs with a decision to score", file=sys.stderr)
        return 1

    tickers = {r.ticker for r in runs}
    if len(tickers) > 1:
        print(f"runs span several tickers ({', '.join(sorted(tickers))}); score them separately",
              file=sys.stderr)
        return 1
    ticker = tickers.pop()

    horizons = [int(h) for h in args.horizons.split(",") if h.strip()]
    dates = sorted({r.date for r in runs})
    span_end = datetime.strptime(dates[-1], "%Y-%m-%d") + timedelta(days=max(horizons) + 5)
    if span_end > datetime.now():
        print(
            f"warning: the {max(horizons)}-day window on {dates[-1]} has not closed yet; "
            "those cells will be blank",
            file=sys.stderr,
        )
    prices = load_prices(ticker, dates[0], span_end.strftime("%Y-%m-%d"))

    print(f"\n{ticker} — {len(runs)} decisions across {len(dates)} dates: {', '.join(dates)}")
    print(f"long-only spot, {FEE_PER_SIDE * 100:.1f}% fee per side\n")

    for horizon in horizons:
        rows = []
        by_model: dict[str, list[Scored]] = {}
        for run in runs:
            fwd = forward_return(prices, run.date, horizon)
            if fwd is None:
                continue
            by_model.setdefault(run.model.split("/")[-1], []).append(
                Scored(run.model, run.date, run.decision, fwd)
            )
        if not by_model:
            print(f"— {horizon}d: no closed windows —\n")
            continue

        baseline = buy_and_hold(prices, dates, horizon)
        for model, scored in sorted(by_model.items()):
            summary = score(scored)
            # Compared against holding over the dates this model actually ran, so a
            # model that only saw the bull date is not credited for skipping the crash.
            own = buy_and_hold(prices, sorted({s.date for s in scored}), horizon)
            edge = summary["mean_return"] - own if own is not None else None
            rows.append(
                (model, summary["n"], summary["trades"], summary["mean_return"], edge,
                 summary["hit_rate"], summary["hits"], summary["directional_calls"])
            )

        print(f"── {horizon}-day horizon ── buy & hold over all dates: {_pct(baseline)} per window")
        print(f"{'model':44} {'n':>2} {'trades':>6} {'mean':>7} {'vs B&H':>7} {'hit':>6}"
              f"  {'directional calls':>18}")
        for model, n, trades, mean, edge, hit, hits, calls in sorted(rows, key=lambda r: -r[3]):
            hit_text = "     -" if hit is None else f"{hit * 100:5.0f}%"
            luck = chance_of_hit_rate(hits, calls)
            # A hit rate a coin flip reproduces this easily is not evidence of skill.
            verdict = "" if luck is None else (
                f"  {hits}/{calls}, chance would do this {luck * 100:.0f}% of the time"
            )
            print(f"{model[:44]:44} {n:>2} {trades:>6} {_pct(mean)} {_pct(edge)} {hit_text}{verdict}")
        print()

    smallest = min(len(v) for v in by_model.values()) if by_model else 0
    if smallest < 20:
        print(
            f"N={smallest} per model. This is a plumbing test, not a result: at this sample size a\n"
            "single date decides the ranking, and 'beats buy & hold' means nothing yet. Add dates.\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
