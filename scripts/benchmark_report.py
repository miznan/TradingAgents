"""Summarise TradingAgents benchmark runs into a single HTML dashboard.

Each run is one captured stdout log from ``run_local.py``. The metrics here are
deliberately mechanical -- decision, protocol failures, look-ahead leakage --
because those are the parts that can be judged without reading the transcript.
Reasoning quality is not scored: it is qualitative and belongs in the notes.

Usage:
    python scripts/benchmark_report.py <log-dir> -o benchmark.html
"""
from __future__ import annotations

import argparse
import html
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# Superseded runs, excluded from the dashboard. The first five predate the fixes
# (no-fix or single-fix branches cut from main); the last two ran on the fixed
# branch but before the FRED key and the second look-ahead channel landed, and
# have since been re-run clean. The board shows only fully-fixed runs.
EXCLUDE: frozenset[str] = frozenset({
    "run_agentic.log",
    "run_agentic2.log",
    "run_ornith9b.log",
    "run_ornith_fixed.log",
    "run_toolchoice.log",
    "run_dev.log",
    "run_35b.log",
})

# The five-tier rating run_local.py prints as its last line (see
# tradingagents/agents/utils/rating.py). Its presence is what proves the
# pipeline reached the end rather than dying partway.
RATINGS = ("Buy", "Overweight", "Hold", "Underweight", "Sell")

HEADER_RE = re.compile(
    r"provider=(?P<provider>\S+)\s+model=(?P<model>\S+)\s+quick=(?P<quick>\S+)\s+"
    r"url=(?P<url>\S+)\s+ticker=(?P<ticker>\S+)\s+date=(?P<date>\S+)\s+rounds=(?P<rounds>\d+)"
)
PROPOSAL_RE = re.compile(r"FINAL TRANSACTION PROPOSAL:\s*\**\s*(BUY|SELL|HOLD)", re.I)

# Look-ahead channel 1: yfinance's live quote snapshot -- the 200-day average,
# 52-week range and market cap describe today rather than the analysed date.
# These literals are the values that appeared for BTC-USD before the fix.
# Matched with digit boundaries so an indicator value that merely contains the
# digits (72810.327734375) is not counted as the leaked quote. A price keeps its
# two decimals ($126,198.07), so a short fraction stays a match and a long one
# -- which no quote ever carries -- does not.
QUOTE_LEAK_RE = re.compile(
    r"(?<![\d.,])(?:72,?810|126,?198)(?![\d,])(?!\.\d{3})|\$?\s?1\.31\s?(?:T\b|trillion)"
)

# Look-ahead channel 2: Polymarket serves only open markets, so every one it
# returns resolves in the future. Any resolution date after the analysis date is
# an event that had not happened yet -- detected generically rather than by
# literal, so it keeps working on tickers and dates this benchmark hasn't seen.
RESOLVES_RE = re.compile(r"resolves (\d{4}-\d{2}-\d{2})")

# A run can die before any model work happens; the reason belongs in the notes
# so an unfunded account is never mistaken for a model that performed badly.
API_FAILURES = (
    ("Insufficient balance", "account has no balance"),
    ("invalid_api_key", "API key rejected"),
    ("AuthenticationError", "authentication failed"),
    ("RateLimitError", "rate limited"),
    # A gateway timeout is the provider failing, not the model; without this note a
    # 504 reads as a model that could not finish the pipeline.
    ("Error code: 504", "provider gateway timeout (504)"),
)

# LangChain prints one indented "Args:" per tool invocation, so this counts the
# individual calls rather than the "Tool Calls" headers, which batch them.
TOOL_CALL_RE = re.compile(r"^\s+Args:", re.M)

FALLBACK_MARKER = "structured-output invocation failed"
TOOL_CHOICE_MARKER = "tool_choice"
RECURSION_MARKER = "GraphRecursionError"


@dataclass
class Run:
    """One benchmark run, reduced to what can be compared across models."""

    path: Path
    provider: str
    model: str
    stage: str
    inferred: bool
    completed: bool
    decision: str
    rating: str
    fallbacks: int
    tool_choice_errors: int
    quote_leaks: int
    market_leaks: int
    recursion: bool
    tool_calls: int
    lines: int
    ticker: str
    date: str
    when: datetime
    notes: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        """A run with no protocol failures and no leaked future data."""
        return (
            self.completed
            and not self.fallbacks
            and not self.tool_choice_errors
            and not self.quote_leaks
            and not self.market_leaks
            and not self.recursion
        )


def parse_run(path: Path) -> Run:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    header = HEADER_RE.search(text)
    # The authoritative call is the LAST proposal (Portfolio Manager); an
    # upstream analyst may emit the prefix early, so .search's first hit is wrong.
    proposals = PROPOSAL_RE.findall(text)

    # run_local.py prints the rating as its final line, so a log ending in one
    # is a run that finished; anything else crashed or is still in flight.
    tail = next((ln.strip() for ln in reversed(lines) if ln.strip()), "")
    rating = tail if tail in RATINGS else "-"

    notes: list[str] = []
    if not header:
        notes.append("model not identifiable from log")

    recursion = RECURSION_MARKER in text
    if recursion:
        notes.append("hit the LangGraph recursion limit")

    for marker, note in API_FAILURES:
        if marker in text:
            notes.append(note)
            break

    analysis_date = header.group("date") if header else "2024-11-01"

    # Leak detection only means something for a backtest. On a live date the live
    # quote and an open prediction market are the genuine information set, not
    # contamination, so counting them would condemn every real-time run.
    backtest = analysis_date < datetime.now().strftime("%Y-%m-%d")
    market_leaks = (
        sum(1 for d in RESOLVES_RE.findall(text) if d > analysis_date) if backtest else 0
    )
    if market_leaks:
        notes.append(f"{market_leaks} prediction markets resolving after {analysis_date}")

    return Run(
        path=path,
        provider=header.group("provider") if header else "openai (local)",
        model=header.group("model") if header else path.stem,
        stage="all fixes",
        inferred=not header,
        completed=rating != "-",
        decision=proposals[-1].upper() if proposals else "-",
        rating=rating,
        fallbacks=text.lower().count(FALLBACK_MARKER),
        tool_choice_errors=text.count("invalid_request_error") if TOOL_CHOICE_MARKER in text else 0,
        quote_leaks=len(QUOTE_LEAK_RE.findall(text)) if backtest else 0,
        market_leaks=market_leaks,
        recursion=recursion,
        tool_calls=len(TOOL_CALL_RE.findall(text)),
        lines=len(lines),
        ticker=header.group("ticker") if header else "BTC-USD",
        date=analysis_date,
        when=datetime.fromtimestamp(path.stat().st_mtime),
        notes=notes,
    )


DECISIONS = ("BUY", "HOLD", "SELL")


def _short_model(model: str) -> str:
    """Drop the vendor namespace so the model column stays legible."""
    return model.split("/")[-1]


@dataclass
class Summary:
    """One model's whole history on the board, which is the unit worth comparing."""

    model: str
    provider: str
    runs: int
    completed: int
    clean: int
    calls: Counter
    fallbacks: int
    leaks: int
    tool_calls: float
    dates: int

    @property
    def verdict(self) -> tuple[str, str]:
        """Whether the model can be trusted to run unattended, and why not."""
        if self.completed < self.runs:
            return "unreliable", f"{self.runs - self.completed} of {self.runs} runs never finished"
        if self.clean < self.completed:
            return "degraded", f"{self.completed - self.clean} runs needed a fallback"
        if self.completed > 1 and len(self.calls) == 1:
            return "constant", "same call every date, so the output ignores the input"
        return "solid", "finished clean every time"


def summarise(runs: list[Run]) -> list[Summary]:
    grouped: dict[str, list[Run]] = {}
    for run in runs:
        grouped.setdefault(run.model, []).append(run)

    summaries = []
    for model, model_runs in grouped.items():
        done = [r for r in model_runs if r.completed]
        summaries.append(Summary(
            model=_short_model(model),
            provider=model_runs[0].provider,
            runs=len(model_runs),
            completed=len(done),
            clean=sum(1 for r in model_runs if r.clean),
            calls=Counter(r.decision for r in done),
            fallbacks=sum(r.fallbacks for r in model_runs),
            leaks=sum(r.quote_leaks + r.market_leaks for r in model_runs),
            tool_calls=sum(r.tool_calls for r in done) / len(done) if done else 0.0,
            dates=len({r.date for r in model_runs}),
        ))
    # Most-tested first: twenty runs say more than one run.
    return sorted(summaries, key=lambda s: (-s.runs, -s.clean, s.model))


def _mix(summary: Summary) -> str:
    """The call distribution, which is what shows whether a model reads the data."""
    if not summary.completed:
        return '<span class="none">&mdash;</span>'
    parts = []
    for call in DECISIONS:
        count = summary.calls.get(call, 0)
        state = call.lower() if count else "zero"
        parts.append(f'<span class="mix {state}">{count}</span>')
    return f'<span class="mixes">{"".join(parts)}</span>'


def render_html(runs: list[Run]) -> str:
    summaries = summarise(runs)
    rows = []
    for s in summaries:
        verdict, why = s.verdict
        rows.append(
            "<tr>"
            f'<td class="model">{html.escape(s.model)}'
            f'<div class="sub">{html.escape(s.provider)}</div></td>'
            f'<td class="num">{s.runs}</td>'
            f'<td class="num">{s.dates}</td>'
            f'<td class="num {"hit" if s.clean < s.runs else "ok"}">{s.clean}</td>'
            f"<td>{_mix(s)}</td>"
            f'<td class="num">{s.tool_calls:.0f}</td>'
            f'<td><span class="tag {verdict}">{verdict}</span>'
            f'<div class="sub">{html.escape(why)}</div></td>'
            "</tr>"
        )

    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    tickers = sorted({r.ticker for r in runs})
    dates = sorted({r.date for r in runs})
    solid = [s for s in summaries if s.verdict[0] == "solid"]

    return f"""<title>TradingAgents model benchmark</title>
<style>
  :root {{
    --ground: #f4f5f7; --panel: #fff; --ink: #171b23; --muted: #5f6875;
    --faint: #9aa3b0; --rule: #dfe2e8; --accent: #4655c4;
    --pass: #0f766e; --fail: #a8412f; --warn: #8a6212;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --ground: #11151d; --panel: #171c26; --ink: #e6e9ef; --muted: #98a2b3;
      --faint: #6b7484; --rule: #262d3a; --accent: #8f9dff;
      --pass: #37c5ac; --fail: #f0917d; --warn: #d8ab4f;
    }}
  }}
  :root[data-theme="light"] {{
    --ground: #f4f5f7; --panel: #fff; --ink: #171b23; --muted: #5f6875;
    --faint: #9aa3b0; --rule: #dfe2e8; --accent: #4655c4;
    --pass: #0f766e; --fail: #a8412f; --warn: #8a6212;
  }}
  :root[data-theme="dark"] {{
    --ground: #11151d; --panel: #171c26; --ink: #e6e9ef; --muted: #98a2b3;
    --faint: #6b7484; --rule: #262d3a; --accent: #8f9dff;
    --pass: #37c5ac; --fail: #f0917d; --warn: #d8ab4f;
  }}
  body {{ margin: 0; padding: 3rem 1.5rem 5rem; background: var(--ground); color: var(--ink);
         font: 15px/1.6 ui-sans-serif, system-ui, "Segoe UI", Roboto, sans-serif; }}
  main {{ max-width: 58rem; margin: 0 auto; display: flex; flex-direction: column; gap: 1.75rem; }}
  .eyebrow {{ font: 600 .7rem/1 ui-monospace, SFMono-Regular, Consolas, monospace;
              letter-spacing: .14em; text-transform: uppercase; color: var(--accent); }}
  h1 {{ margin: .4rem 0 0; font-family: "Iowan Old Style", Palatino, Georgia, serif;
        font-size: clamp(1.6rem, 1.2rem + 1.4vw, 2.1rem); font-weight: 600; letter-spacing: -.015em; }}
  .lede {{ margin: .5rem 0 0; color: var(--muted); max-width: 38rem; }}
  .scroll {{ overflow-x: auto; background: var(--panel); border: 1px solid var(--rule);
             border-radius: .5rem; }}
  table {{ border-collapse: collapse; width: 100%; min-width: 44rem; }}
  th, td {{ padding: .7rem .9rem; text-align: left; border-bottom: 1px solid var(--rule);
            vertical-align: top; }}
  thead th {{ font: 600 .66rem/1.3 ui-monospace, SFMono-Regular, Consolas, monospace;
              letter-spacing: .1em; text-transform: uppercase; color: var(--faint); white-space: nowrap; }}
  tbody tr:last-child td {{ border-bottom: 0; }}
  .model {{ font-weight: 600; }}
  .sub {{ margin-top: .2rem; font-weight: 400; font-size: .72rem; color: var(--faint);
          font-family: ui-monospace, SFMono-Regular, Consolas, monospace; max-width: 18rem; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums;
          font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }}
  .num.hit {{ color: var(--fail); font-weight: 700; }}
  .num.ok {{ color: var(--pass); }}
  .mixes {{ display: inline-flex; gap: .25rem; }}
  .mix {{ min-width: 1.9rem; text-align: center; border-radius: .2rem; border: 1px solid var(--rule);
          font: 600 .7rem/1.7 ui-monospace, SFMono-Regular, Consolas, monospace; }}
  .mix.buy {{ color: var(--pass); background: color-mix(in srgb, var(--pass) 13%, transparent); }}
  .mix.sell {{ color: var(--fail); background: color-mix(in srgb, var(--fail) 13%, transparent); }}
  .mix.hold {{ color: var(--muted); background: color-mix(in srgb, var(--faint) 12%, transparent); }}
  .mix.zero {{ color: var(--faint); }}
  .none {{ color: var(--faint); }}
  .tag {{ font: 600 .68rem/1.6 ui-monospace, SFMono-Regular, Consolas, monospace;
          padding: 0 .4rem; border-radius: .2rem; white-space: nowrap; }}
  .tag.solid {{ color: var(--pass); background: color-mix(in srgb, var(--pass) 13%, transparent); }}
  .tag.constant {{ color: var(--warn); background: color-mix(in srgb, var(--warn) 15%, transparent); }}
  .tag.degraded {{ color: var(--warn); background: color-mix(in srgb, var(--warn) 15%, transparent); }}
  .tag.unreliable {{ color: var(--fail); background: color-mix(in srgb, var(--fail) 13%, transparent); }}
  .note {{ border-left: 2px solid var(--accent); padding-left: 1rem; color: var(--muted);
           font-size: .9rem; max-width: 42rem; }}
  .note p {{ margin: 0 0 .6rem; }}
  .note p:last-child {{ margin: 0; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: .85em; }}
  footer {{ color: var(--faint); font-size: .76rem;
            font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }}
</style>
<main>
  <header>
    <div class="eyebrow">{html.escape(", ".join(tickers))} &middot; {len(dates)} analysis dates</div>
    <h1>Which models can run the pipeline unattended</h1>
    <p class="lede">One row per model, not per run. Everything here is mechanical: whether the run
       finished, whether it needed a fallback, and how its calls were distributed. Profitability is
       a separate question &mdash; see <code>scripts/score_runs.py</code>.</p>
  </header>

  <div class="scroll">
    <table>
      <thead><tr>
        <th scope="col">Model</th>
        <th scope="col" class="num">Runs</th>
        <th scope="col" class="num">Dates</th>
        <th scope="col" class="num">Clean</th>
        <th scope="col">Buy / Hold / Sell</th>
        <th scope="col" class="num">Tools</th>
        <th scope="col">Verdict</th>
      </tr></thead>
      <tbody>{"".join(rows)}</tbody>
    </table>
  </div>

  <div class="note">
    <p><strong>Clean</strong> counts runs that finished with no structured-output fallback and no
       look-ahead leakage. <strong>Tools</strong> is the mean tool calls per finished run.</p>
    <p>The call mix is the useful column. A model showing all its runs in one bucket answered every
       regime the same way, so its output does not depend on its input &mdash; that rules it out
       before profitability is even asked about.</p>
    <p>{len(solid)} of {len(summaries)} models finished clean on every attempt. A clean run is
       well-behaved, not right.</p>
  </div>

  <footer>Generated {generated} &middot; full per-run record in <code>benchmarks/runs.csv</code></footer>
</main>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "log_dir", type=Path, nargs="+",
        help="Directories of captured run logs; pass several to compare analysis dates",
    )
    parser.add_argument("-o", "--output", type=Path, default=Path("benchmark.html"))
    parser.add_argument("--glob", default="*.log", help="Log filename pattern")
    args = parser.parse_args()

    paths = [
        p
        for directory in args.log_dir
        for p in sorted(directory.glob(args.glob))
        if p.name not in EXCLUDE
    ]
    if not paths:
        print(f"no logs matching {args.glob} in {args.log_dir}", file=sys.stderr)
        return 1

    # A batch runner's progress log lives beside the run logs but is not a run; a
    # real capture carries the run_local.py header, so that is the filter.
    runs = [r for r in (parse_run(p) for p in paths) if not r.inferred]
    if not runs:
        print("no run logs found (a run log carries the run_local.py header)", file=sys.stderr)
        return 1
    args.output.write_text(render_html(runs), encoding="utf-8")
    print(f"wrote {args.output} ({len(runs)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
