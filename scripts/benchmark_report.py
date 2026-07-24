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
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# Runs captured before run_local.py printed a header line: the model cannot be
# recovered from the log itself, so it is recorded here and shown as inferred.
# The fixes were developed on separate branches cut from main, so a run on the
# tool_choice branch still leaks look-ahead data and vice versa -- the stage
# labels below say which fix was present, and the metrics corroborate them.
LEGACY_RUNS: dict[str, dict[str, str]] = {
    "run_agentic.log": {"model": "gemma-4-12b-agentic", "stage": "no fixes"},
    "run_agentic2.log": {"model": "gemma-4-12b-agentic", "stage": "no fixes"},
    "run_ornith9b.log": {"model": "ornith-1.0-9b", "stage": "no fixes"},
    "run_ornith_fixed.log": {"model": "ornith-1.0-9b", "stage": "look-ahead fix only"},
    "run_toolchoice.log": {"model": "ornith-1.0-9b", "stage": "tool_choice fix only"},
}

# Runs whose log carries a header but whose branch state is still worth naming.
STAGE_BY_FILE: dict[str, str] = {
    "run_dev.log": "all fixes",
    "run_35b.log": "all fixes",
}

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
QUOTE_LEAK_MARKERS = ("72,810", "72810", "126,198", "126198", "1.31T", "$1.31 trillion")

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
)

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
    legacy = LEGACY_RUNS.get(path.name, {})
    # The authoritative call is the LAST proposal (Portfolio Manager); an
    # upstream analyst may emit the prefix early, so .search's first hit is wrong.
    proposals = PROPOSAL_RE.findall(text)

    # run_local.py prints the rating as its final line, so a log ending in one
    # is a run that finished; anything else crashed or is still in flight.
    tail = next((ln.strip() for ln in reversed(lines) if ln.strip()), "")
    rating = tail if tail in RATINGS else "-"

    notes: list[str] = []
    if not header and not legacy:
        notes.append("model not identifiable from log")

    recursion = RECURSION_MARKER in text
    if recursion:
        notes.append("hit the LangGraph recursion limit")

    for marker, note in API_FAILURES:
        if marker in text:
            notes.append(note)
            break

    analysis_date = header.group("date") if header else "2024-11-01"
    market_leaks = sum(1 for d in RESOLVES_RE.findall(text) if d > analysis_date)
    if market_leaks:
        notes.append(f"{market_leaks} prediction markets resolving after {analysis_date}")

    return Run(
        path=path,
        provider=header.group("provider") if header else "openai (local)",
        model=header.group("model") if header else legacy.get("model", path.stem),
        stage=STAGE_BY_FILE.get(path.name, legacy.get("stage", "all fixes")),
        inferred=not header,
        completed=rating != "-",
        decision=proposals[-1].upper() if proposals else "-",
        rating=rating,
        fallbacks=text.lower().count(FALLBACK_MARKER),
        tool_choice_errors=text.count("invalid_request_error") if TOOL_CHOICE_MARKER in text else 0,
        quote_leaks=sum(text.count(m) for m in QUOTE_LEAK_MARKERS),
        market_leaks=market_leaks,
        recursion=recursion,
        lines=len(lines),
        ticker=header.group("ticker") if header else "BTC-USD",
        date=analysis_date,
        when=datetime.fromtimestamp(path.stat().st_mtime),
        notes=notes,
    )


def _status_pill(run: Run) -> str:
    if run.completed:
        return '<span class="pill pass">finished</span>'
    if run.notes:
        return '<span class="pill blocked">blocked</span>'
    return '<span class="pill fail">incomplete</span>'


def _count_cell(value: int) -> str:
    """Zero is the good outcome for every failure column, so it reads quiet."""
    if value == 0:
        return '<td class="num zero">0</td>'
    return f'<td class="num hit">{value}</td>'


def render_html(runs: list[Run]) -> str:
    rows = []
    for run in sorted(runs, key=lambda r: r.when):
        model = html.escape(run.model)
        if run.inferred:
            model += ' <span class="inferred" title="not in the log; recorded by hand">inferred</span>'
        decision_kind = {"BUY": "buy", "SELL": "sell", "HOLD": "hold"}.get(run.decision, "none")
        notes = html.escape("; ".join(run.notes)) if run.notes else ""
        rows.append(
            f'<tr{" class=clean" if run.clean else ""}>'
            f'<td class="model">{model}<div class="sub">{html.escape(run.provider)}'
            f' &middot; {html.escape(run.stage)}</div></td>'
            f"<td>{_status_pill(run)}</td>"
            f'<td><span class="rating {run.rating.lower() if run.completed else "none"}">'
            f"{html.escape(run.rating)}</span></td>"
            f'<td class="prop {decision_kind}">{html.escape(run.decision)}</td>'
            f"{_count_cell(run.fallbacks)}"
            f"{_count_cell(run.tool_choice_errors)}"
            f"{_count_cell(run.quote_leaks)}"
            f"{_count_cell(run.market_leaks)}"
            f'<td class="num quiet">{run.lines:,}</td>'
            f'<td class="notes">{notes}</td>'
            "</tr>"
        )

    clean = [r for r in runs if r.clean]
    leaked = sum(r.quote_leaks + r.market_leaks for r in runs)
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    scope = sorted({f"{r.ticker} @ {r.date}" for r in runs})

    return f"""<title>TradingAgents model benchmark</title>
<style>
  :root {{
    --ground: #f4f5f7;
    --panel: #ffffff;
    --ink: #171b23;
    --muted: #5f6875;
    --faint: #9aa3b0;
    --rule: #dfe2e8;
    --accent: #4655c4;
    --pass: #0f766e;
    --fail: #a8412f;
    --warn: #8a6212;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --ground: #11151d;
      --panel: #171c26;
      --ink: #e6e9ef;
      --muted: #98a2b3;
      --faint: #6b7484;
      --rule: #262d3a;
      --accent: #8f9dff;
      --pass: #37c5ac;
      --fail: #f0917d;
      --warn: #d8ab4f;
    }}
  }}
  :root[data-theme="light"] {{
    --ground: #f4f5f7; --panel: #ffffff; --ink: #171b23; --muted: #5f6875;
    --faint: #9aa3b0; --rule: #dfe2e8; --accent: #4655c4;
    --pass: #0f766e; --fail: #a8412f; --warn: #8a6212;
  }}
  :root[data-theme="dark"] {{
    --ground: #11151d; --panel: #171c26; --ink: #e6e9ef; --muted: #98a2b3;
    --faint: #6b7484; --rule: #262d3a; --accent: #8f9dff;
    --pass: #37c5ac; --fail: #f0917d; --warn: #d8ab4f;
  }}

  body {{
    margin: 0;
    padding: 3rem 1.5rem 5rem;
    background: var(--ground);
    color: var(--ink);
    font: 15px/1.6 ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  main {{ max-width: 70rem; margin: 0 auto; display: flex; flex-direction: column; gap: 2rem; }}

  header {{ display: flex; flex-direction: column; gap: .5rem; }}
  .eyebrow {{
    font: 600 .72rem/1 ui-monospace, SFMono-Regular, "Cascadia Mono", Consolas, monospace;
    letter-spacing: .14em; text-transform: uppercase; color: var(--accent);
  }}
  h1 {{
    margin: 0; font-family: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
    font-size: clamp(1.75rem, 1.2rem + 1.8vw, 2.4rem); font-weight: 600;
    letter-spacing: -.015em; text-wrap: balance;
  }}
  .lede {{ margin: 0; color: var(--muted); max-width: 40rem; }}

  .strip {{ display: grid; gap: 1px; grid-template-columns: repeat(auto-fit, minmax(9rem, 1fr));
            background: var(--rule); border: 1px solid var(--rule); border-radius: .5rem; overflow: hidden; }}
  .stat {{ background: var(--panel); padding: 1rem 1.1rem; display: flex; flex-direction: column; gap: .25rem; }}
  .stat b {{ font: 600 1.9rem/1 ui-monospace, SFMono-Regular, "Cascadia Mono", Consolas, monospace;
             letter-spacing: -.03em; font-variant-numeric: tabular-nums; }}
  .stat span {{ font-size: .74rem; letter-spacing: .09em; text-transform: uppercase; color: var(--faint); }}
  .stat.flag b {{ color: var(--fail); }}

  .scroll {{ overflow-x: auto; background: var(--panel); border: 1px solid var(--rule); border-radius: .5rem; }}
  table {{ border-collapse: collapse; width: 100%; min-width: 58rem; }}
  caption {{ text-align: left; padding: .9rem 1.1rem .2rem; color: var(--muted); font-size: .85rem; }}
  th, td {{ padding: .68rem .9rem; text-align: left; border-bottom: 1px solid var(--rule); vertical-align: top; }}
  thead th {{
    font: 600 .68rem/1.3 ui-monospace, SFMono-Regular, "Cascadia Mono", Consolas, monospace;
    letter-spacing: .1em; text-transform: uppercase; color: var(--faint); white-space: nowrap;
  }}
  tbody tr:last-child td {{ border-bottom: 0; }}
  tbody tr.clean {{ box-shadow: inset 3px 0 0 var(--pass); }}

  .model {{ font-weight: 600; white-space: nowrap; }}
  .sub {{ margin-top: .2rem; font-weight: 400; font-size: .76rem; color: var(--faint);
          font-family: ui-monospace, SFMono-Regular, "Cascadia Mono", Consolas, monospace; }}
  .inferred {{ font: .64rem/1.4 ui-monospace, SFMono-Regular, Consolas, monospace;
               color: var(--faint); border: 1px dashed var(--rule); border-radius: .25rem;
               padding: 0 .3rem; margin-left: .3rem; vertical-align: middle; }}

  .pill {{ display: inline-block; font: 600 .7rem/1.6 ui-monospace, SFMono-Regular, Consolas, monospace;
           padding: 0 .45rem; border-radius: .25rem; white-space: nowrap; }}
  .pill.pass {{ color: var(--pass); background: color-mix(in srgb, var(--pass) 12%, transparent); }}
  .pill.fail {{ color: var(--fail); background: color-mix(in srgb, var(--fail) 12%, transparent); }}
  .pill.blocked {{ color: var(--warn); background: color-mix(in srgb, var(--warn) 14%, transparent); }}

  .rating {{ font-weight: 600; }}
  .rating.none {{ color: var(--faint); font-weight: 400; }}
  .prop {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: .82rem; color: var(--muted); }}
  .prop.buy {{ color: var(--pass); font-weight: 600; }}
  .prop.sell {{ color: var(--fail); font-weight: 600; }}

  .num {{ text-align: right; font-variant-numeric: tabular-nums;
          font-family: ui-monospace, SFMono-Regular, "Cascadia Mono", Consolas, monospace; }}
  .num.zero {{ color: var(--faint); }}
  .num.hit {{ color: var(--fail); font-weight: 700; }}
  .num.quiet {{ color: var(--faint); font-size: .82rem; }}
  .notes {{ color: var(--muted); font-size: .82rem; max-width: 15rem; }}

  .reading {{ border-left: 2px solid var(--accent); padding: .2rem 0 .2rem 1.1rem;
              color: var(--muted); font-size: .92rem; max-width: 46rem; }}
  .reading h2 {{ margin: 0 0 .4rem; font-size: .95rem; color: var(--ink); font-weight: 650; }}
  .reading p {{ margin: 0 0 .6rem; }}
  .reading p:last-child {{ margin-bottom: 0; }}
  .reading em {{ color: var(--ink); font-style: italic; }}

  footer {{ color: var(--faint); font-size: .78rem;
            font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }}
  a {{ color: var(--accent); }}
  a:focus-visible, tr:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
</style>
<main>
  <header>
    <div class="eyebrow">{html.escape(", ".join(scope))} &middot; identical inputs</div>
    <h1>Which models can actually run the pipeline</h1>
    <p class="lede">Every run below analyses the same instrument on the same date, so nothing here
       measures forecasting skill. What it measures is whether a model follows the protocol and
       stays inside its information set.</p>
  </header>

  <div class="strip">
    <div class="stat"><b>{len(runs)}</b><span>runs</span></div>
    <div class="stat"><b>{len({r.model for r in runs})}</b><span>models</span></div>
    <div class="stat"><b>{len(clean)}</b><span>clean runs</span></div>
    <div class="stat{" flag" if leaked else ""}">
      <b>{leaked}</b><span>leaked values</span></div>
  </div>

  <div class="scroll">
    <table>
      <caption>Failure columns count events in the run log; zero is the good outcome, so any
        highlighted figure is a run that misbehaved. A green rail marks a fully clean run.</caption>
      <thead><tr>
        <th scope="col">Model</th>
        <th scope="col">Status</th>
        <th scope="col">Rating</th>
        <th scope="col">Proposal</th>
        <th scope="col" class="num">Fallbacks</th>
        <th scope="col" class="num">tool_choice</th>
        <th scope="col" class="num" title="Live quote values postdating the analysis date">Quote&nbsp;leaks</th>
        <th scope="col" class="num" title="Prediction markets resolving after the analysis date">Market&nbsp;leaks</th>
        <th scope="col" class="num">Lines</th>
        <th scope="col">Notes</th>
      </tr></thead>
      <tbody>{"".join(rows)}</tbody>
    </table>
  </div>

  <div class="reading">
    <h2>How to read this</h2>
    <p><strong>Fallbacks</strong> are structured-output misses &mdash; the model was asked for a typed
       decision and returned something unparseable, so the pipeline retried as free text.
       <strong>tool_choice</strong> counts API rejections of the object-form tool choice that local
       servers refuse.</p>
    <p>The two leak columns count look-ahead bias reaching the agents, by channel.
       <strong>Quote leaks</strong> are live yfinance snapshot values &mdash; market cap, the 52-week
       range, the 200-day average &mdash; that describe today rather than the analysis date.
       <strong>Market leaks</strong> are prediction markets resolving after the analysis date:
       Polymarket serves only open markets, so a backtest was being priced on events that had not
       happened yet. Both are suppressed on historical dates now; non-zero rows predate the fix.</p>
    <p>A model scoring zero everywhere is <em>well-behaved</em>, not <em>right</em>. Agreement between
       models is not corroboration either &mdash; they are reasoning over identical data. Judging the
       calls themselves needs dates that resolved badly, and reading the transcripts.</p>
  </div>

  <footer>Generated {generated} &middot; {len(runs)} logs &middot; earlier runs predate the
    look-ahead and tool_choice fixes, marked per row.</footer>
</main>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_dir", type=Path, help="Directory of captured run logs")
    parser.add_argument("-o", "--output", type=Path, default=Path("benchmark.html"))
    parser.add_argument("--glob", default="*.log", help="Log filename pattern")
    args = parser.parse_args()

    paths = sorted(args.log_dir.glob(args.glob))
    if not paths:
        print(f"no logs matching {args.glob} in {args.log_dir}", file=sys.stderr)
        return 1

    runs = [parse_run(p) for p in paths]
    args.output.write_text(render_html(runs), encoding="utf-8")
    print(f"wrote {args.output} ({len(runs)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
