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
    market_leaks = sum(1 for d in RESOLVES_RE.findall(text) if d > analysis_date)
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
        quote_leaks=len(QUOTE_LEAK_RE.findall(text)),
        market_leaks=market_leaks,
        recursion=recursion,
        tool_calls=len(TOOL_CALL_RE.findall(text)),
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


def _short_model(model: str) -> str:
    """Drop the vendor namespace so chips and bar labels stay legible."""
    return model.split("/")[-1]


# The three terminal calls, in bull-to-bear order so the spread reads left-to-
# right. HOLD carries the neutral tone; BUY/SELL carry the semantic pass/fail.
DECISIONS = (("BUY", "Buy", "buy"), ("HOLD", "Hold", "hold"), ("SELL", "Sell", "sell"))


def _decision_spread(clean: list[Run]) -> str:
    """Group the clean runs' calls into Buy / Hold / Sell columns of chips.

    This is the headline: once the leaks are closed, models that were forced
    into agreement by shared contaminated inputs visibly disagree.
    """
    cols = []
    for key, label, kind in DECISIONS:
        models = [_short_model(r.model) for r in clean if r.decision == key]
        chips = "".join(f'<span class="chip">{html.escape(m)}</span>' for m in models)
        cols.append(
            f'<div class="col {kind}">'
            f'<div class="col-head">{len(models)}<span>{label}</span></div>'
            f'<div class="chips">{chips or "<span class=chip-none>&mdash;</span>"}</div>'
            "</div>"
        )
    return f'<div class="spread">{"".join(cols)}</div>'


def _regime_chart(runs: list[Run]) -> str:
    """Plot each model's call per analysis date, one row per model.

    The point of running the same panel on contrasting regimes: a model that
    tracks the tape moves across the row, while one anchored to a trained prior
    repeats itself no matter what the data says.
    """
    dates = sorted({r.date for r in runs})
    by_model: dict[str, dict[str, str]] = {}
    for run in runs:
        if run.completed:
            by_model.setdefault(_short_model(run.model), {})[run.date] = run.decision

    # A model that ran on only one date has no trajectory to show.
    tracked = sorted((m, d) for m, d in by_model.items() if len(d) > 1)
    if not tracked:
        return ""

    # repeat() will not accept a var() count, so the track list is written out
    # literally; a custom property here silently collapses the whole grid.
    grid = f'style="grid-template-columns: minmax(0, 9.5rem) repeat({len(dates)}, 1fr)"'

    head = "".join(f'<span class="rg-date">{html.escape(d)}</span>' for d in dates)
    rows = []
    for model, calls in tracked:
        cells = []
        for date in dates:
            call = calls.get(date)
            kind = {"BUY": "buy", "SELL": "sell", "HOLD": "hold"}.get(call or "", "none")
            label = html.escape(call) if call else "&ndash;"
            cells.append(f'<span class="rg-cell {kind}">{label}</span>')
        moved = " moved" if len(set(calls.values())) > 1 else ""
        verdict = "tracks data" if moved else "constant"
        rows.append(
            f'<div class="rg-row{moved}" {grid}>'
            f'<span class="rg-model" title="{html.escape(model)} &mdash; {verdict}">'
            f"{html.escape(model)}</span>{''.join(cells)}</div>"
        )
    return (
        f'<div class="regime">'
        f'<div class="rg-row rg-head" {grid}><span class="rg-model"></span>{head}</div>'
        f'{"".join(rows)}</div>'
    )


def _responsiveness_chart(runs: list[Run]) -> str:
    """Place each multi-date model by how much it moved against how it leaned.

    A model pinned to the left edge returned the same call through a crash and a
    top: its output does not depend on the input, which disqualifies it before
    any question of profitability. Height is only which way it leaned.
    """
    calls_by_model: dict[str, dict[str, str]] = {}
    for run in runs:
        if run.completed and run.decision in {"BUY", "HOLD", "SELL"}:
            calls_by_model.setdefault(_short_model(run.model), {})[run.date] = run.decision

    plotted = sorted((m, c) for m, c in calls_by_model.items() if len(c) > 1)
    if not plotted:
        return ""

    weight = {"BUY": 1.0, "HOLD": 0.0, "SELL": -1.0}
    dots = []
    for model, calls in plotted:
        ordered = [calls[d] for d in sorted(calls)]
        changes = sum(1 for a, b in zip(ordered, ordered[1:]) if a != b)
        moved = changes / (len(ordered) - 1)
        bias = sum(weight[c] for c in ordered) / len(ordered)
        # Inset so a dot at either extreme still sits inside the plot frame.
        left = 8 + moved * 84
        bottom = 8 + (bias + 1) / 2 * 84
        kind = "buy" if bias > 0.2 else "sell" if bias < -0.2 else "hold"
        # Past the midline the label would run off the frame, so it flips inward.
        side = " flip" if left > 55 else ""
        dots.append(
            f'<div class="dot {kind}" style="left:{left:.1f}%;bottom:{bottom:.1f}%" '
            f'title="{html.escape(model)}: {" / ".join(ordered)}">'
            f'<span class="dot-label{side}">{html.escape(model)}</span></div>'
        )
    return (
        '<div class="quad">'
        '<div class="quad-plot">'
        '<div class="axis-x"></div><div class="axis-y"></div>'
        f'{"".join(dots)}'
        '<span class="qtick tl">bullish</span><span class="qtick bl">bearish</span>'
        "</div>"
        '<div class="quad-x"><span>never changed its call</span>'
        "<span>changed every time</span></div>"
        "</div>"
    )


def _fingerprints(runs: list[Run]) -> str:
    """One card per model: its calls, how hard it worked, whether it stayed clean.

    The run table repeats a model once per date without saying what separates it
    from the next one; this collapses each model to the few numbers that differ.
    """
    by_model: dict[str, list[Run]] = {}
    for run in runs:
        by_model.setdefault(_short_model(run.model), []).append(run)

    busiest = max((r.tool_calls for r in runs), default=0) or 1
    cards = []
    for model, model_runs in sorted(by_model.items()):
        ordered = sorted(model_runs, key=lambda r: r.date)
        calls = [r.decision if r.completed else "-" for r in ordered]
        decided = [c for c in calls if c != "-"]
        if len(decided) > 1:
            tag, tag_kind = ("tracks data", "good") if len(set(decided)) > 1 else ("constant", "bad")
        else:
            tag, tag_kind = "single date", "quiet"

        chips = "".join(
            '<span class="fp-call {kind}" title="{date}">{label}</span>'.format(
                kind={"BUY": "buy", "SELL": "sell", "HOLD": "hold"}.get(c, "none"),
                date=html.escape(r.date),
                label=html.escape(c) if c != "-" else "&ndash;",
            )
            for c, r in zip(calls, ordered)
        )
        tools = sum(r.tool_calls for r in ordered) / len(ordered)
        clean = sum(1 for r in ordered if r.clean)
        cards.append(
            f'<article class="fp">'
            f'<h3 title="{html.escape(model)}">{html.escape(model)}</h3>'
            f'<div class="fp-calls">{chips}</div>'
            f'<div class="fp-meter"><div class="fp-fill" '
            f'style="width:{min(tools / busiest * 100, 100):.0f}%"></div></div>'
            f'<div class="fp-foot"><span>{tools:.0f} tool calls</span>'
            f'<span class="fp-tag {tag_kind}">{tag}</span></div>'
            f'<div class="fp-foot"><span>{clean}/{len(ordered)} clean</span>'
            f'<span>{sum(r.lines for r in ordered) // len(ordered):,} lines</span></div>'
            "</article>"
        )
    return f'<div class="fps">{"".join(cards)}</div>'


def _reliability_bars(completed: list[Run]) -> str:
    """One bar per finished run: total protocol + leak events, clean reads full.

    A clean run has nothing to plot, so it shows a full quiet-teal track; a
    run with issues shows a rust bar scaled against the worst run on the board.
    """
    scored = sorted(
        (
            (r.model, r.fallbacks + r.tool_choice_errors + r.quote_leaks + r.market_leaks)
            for r in completed
        ),
        key=lambda mn: (-mn[1], mn[0]),
    )
    worst = max((n for _, n in scored), default=0) or 1
    rows = []
    for model, n in scored:
        if n == 0:
            fill = '<div class="fill clean" style="width:100%"></div>'
            value = '<span class="bar-val clean">clean</span>'
        else:
            fill = f'<div class="fill" style="width:{max(n / worst * 100, 8):.0f}%"></div>'
            value = f'<span class="bar-val">{n}</span>'
        rows.append(
            f'<div class="bar-row"><span class="bar-label">{html.escape(_short_model(model))}</span>'
            f'<div class="track">{fill}</div>{value}</div>'
        )
    return f'<div class="bars">{"".join(rows)}</div>'


def render_html(runs: list[Run]) -> str:
    rows = []
    for run in sorted(runs, key=lambda r: r.when):
        model = html.escape(run.model)
        if run.inferred:
            model += ' <span class="inferred" title="not in the log; recorded by hand">inferred</span>'
        # A run that never finished may still contain a mid-loop proposal; it
        # did not actually decide, so show a dash rather than that stray call.
        decision = run.decision if run.completed else "-"
        decision_kind = {"BUY": "buy", "SELL": "sell", "HOLD": "hold"}.get(decision, "none")
        notes = html.escape("; ".join(run.notes)) if run.notes else ""
        rows.append(
            f'<tr{" class=clean" if run.clean else ""}>'
            f'<td class="model">{model}<div class="sub">{html.escape(run.provider)}'
            f' &middot; {html.escape(run.stage)}</div></td>'
            f"<td>{_status_pill(run)}</td>"
            f'<td><span class="rating {run.rating.lower() if run.completed else "none"}">'
            f"{html.escape(run.rating)}</span></td>"
            f'<td class="prop {decision_kind}">{html.escape(decision)}</td>'
            f"{_count_cell(run.fallbacks)}"
            f"{_count_cell(run.tool_choice_errors)}"
            f"{_count_cell(run.quote_leaks)}"
            f"{_count_cell(run.market_leaks)}"
            f'<td class="num quiet">{run.lines:,}</td>'
            f'<td class="notes">{notes}</td>'
            "</tr>"
        )

    clean = [r for r in runs if r.clean]
    completed = [r for r in runs if r.completed]
    leaked = sum(r.quote_leaks + r.market_leaks for r in runs)
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    scope = sorted({f"{r.ticker} @ {r.date}" for r in runs})
    spread_chart = _decision_spread(clean)
    reliability_chart = _reliability_bars(completed)
    regime_chart = _regime_chart(runs)
    quadrant = _responsiveness_chart(runs)
    fingerprints = _fingerprints(runs)
    dates = sorted({r.date for r in runs})
    lede = (
        "Every run analyses the same instrument on the same date, so nothing here measures "
        "forecasting skill. What it measures is whether a model follows the protocol and stays "
        "inside its information set."
        if len(dates) == 1
        else f"The same panel run across {len(dates)} market regimes on identical tooling. Within a "
        "date the inputs are identical, so a disagreement is disagreement rather than noise; across "
        "dates, a call that moves is a model reading the data rather than reciting a prior."
    )
    quadrant_card = (
        f"""<section class="card">
      <h2>Does the call depend on the data</h2>
      <p class="cap">Horizontal is how often a model changed its call between regimes; vertical is
         which way it leaned. Anything pinned to the left edge answered a crash and a top the same
         way &mdash; its output does not depend on its input, whatever the reasoning says.</p>
      {quadrant}
    </section>"""
        if quadrant
        else ""
    )
    # With nothing beside it the lead card should span the grid rather than leave a hole.
    lead_class = "card" if quadrant else "card wide"

    # Across several dates a single Buy/Hold/Sell tally is meaningless -- it would
    # pool calls made on different data -- so the regime chart takes that slot.
    lead_card = (
        f"""<section class="{lead_class}">
      <h2>Same panel, different regimes</h2>
      <p class="cap">Each model's terminal call per analysis date. A row that changes is a model
         reading the data; one that repeats itself across a crash and a top is answering from a
         prior. Bold labels moved. Models that ran a single date are omitted &mdash; no trajectory.</p>
      {regime_chart}
    </section>"""
        if regime_chart
        else f"""<section class="{lead_class}">
      <h2>The call, once inputs are clean</h2>
      <p class="cap">Where the {len(clean)} fully clean runs landed. Identical inputs &mdash; the spread
         is disagreement, not noise, and a clean run is well-behaved, not necessarily right.</p>
      {spread_chart}
    </section>"""
    )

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

  .findings {{ display: grid; gap: 1rem; grid-template-columns: 1.35fr 1fr; align-items: start; }}
  .card.wide {{ grid-column: 1 / -1; }}
  @media (max-width: 54rem) {{ .findings {{ grid-template-columns: 1fr; }} }}
  .card {{ background: var(--panel); border: 1px solid var(--rule); border-radius: .5rem;
           padding: 1.15rem 1.25rem; display: flex; flex-direction: column; gap: .85rem; }}
  .card h2 {{ margin: 0; font: 600 .72rem/1 ui-monospace, SFMono-Regular, Consolas, monospace;
              letter-spacing: .12em; text-transform: uppercase; color: var(--faint); }}
  .card .cap {{ margin: 0; font-size: .8rem; line-height: 1.5; color: var(--muted); }}

  .spread {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: .7rem; margin-top: .1rem; }}
  .col {{ display: flex; flex-direction: column; gap: .5rem; padding-top: .55rem;
          border-top: 2px solid var(--rule); }}
  .col.buy {{ border-color: var(--pass); }}
  .col.sell {{ border-color: var(--fail); }}
  .col.hold {{ border-color: var(--faint); }}
  .col-head {{ display: flex; flex-direction: column; gap: .05rem;
               font: 600 1.6rem/1 ui-monospace, SFMono-Regular, Consolas, monospace;
               font-variant-numeric: tabular-nums; }}
  .col.buy .col-head {{ color: var(--pass); }}
  .col.sell .col-head {{ color: var(--fail); }}
  .col.hold .col-head {{ color: var(--muted); }}
  .col-head span {{ font: 600 .62rem/1 ui-monospace, SFMono-Regular, Consolas, monospace;
                    letter-spacing: .1em; text-transform: uppercase; color: var(--faint); }}
  .chips {{ display: flex; flex-direction: column; gap: .3rem; }}
  .chip {{ font: .71rem/1.35 ui-monospace, SFMono-Regular, Consolas, monospace; color: var(--ink);
           background: color-mix(in srgb, var(--accent) 9%, transparent);
           border: 1px solid var(--rule); border-radius: .25rem; padding: .12rem .4rem;
           word-break: break-word; }}
  .chip-none {{ color: var(--faint); font: .8rem/1 ui-monospace, Consolas, monospace; }}

  .regime {{ display: flex; flex-direction: column; gap: .3rem; margin-top: .1rem; }}
  .rg-row {{ display: grid; gap: .3rem; align-items: center; }}
  .rg-model {{ font: .72rem/1.3 ui-monospace, SFMono-Regular, Consolas, monospace; color: var(--muted);
               text-align: right; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
               padding-right: .2rem; }}
  .rg-row.moved .rg-model {{ color: var(--ink); font-weight: 600; }}
  .rg-date {{ font: 600 .64rem/1 ui-monospace, SFMono-Regular, Consolas, monospace;
              letter-spacing: .06em; color: var(--faint); text-align: center; }}
  .rg-cell {{ font: 600 .68rem/1.9 ui-monospace, SFMono-Regular, Consolas, monospace;
              letter-spacing: .05em; text-align: center; border-radius: .25rem;
              border: 1px solid var(--rule); color: var(--faint); }}
  .rg-cell.buy {{ color: var(--pass); border-color: color-mix(in srgb, var(--pass) 45%, transparent);
                  background: color-mix(in srgb, var(--pass) 13%, transparent); }}
  .rg-cell.sell {{ color: var(--fail); border-color: color-mix(in srgb, var(--fail) 45%, transparent);
                   background: color-mix(in srgb, var(--fail) 13%, transparent); }}
  .rg-cell.hold {{ color: var(--muted); background: color-mix(in srgb, var(--faint) 12%, transparent); }}

  .quad {{ margin-top: .2rem; }}
  .quad-plot {{ position: relative; aspect-ratio: 1.25; border: 1px solid var(--rule);
                border-radius: .4rem; background: color-mix(in srgb, var(--faint) 5%, transparent); }}
  .axis-x {{ position: absolute; left: 0; right: 0; top: 50%; border-top: 1px dashed var(--rule); }}
  .axis-y {{ position: absolute; top: 0; bottom: 0; left: 50%; border-left: 1px dashed var(--rule); }}
  .dot {{ position: absolute; width: .62rem; height: .62rem; border-radius: 50%;
          transform: translate(-50%, 50%); background: var(--faint); }}
  .dot.buy {{ background: var(--pass); }}
  .dot.sell {{ background: var(--fail); }}
  .dot.hold {{ background: var(--muted); }}
  .dot-label {{ position: absolute; left: .85rem; top: -.35rem; max-width: 9rem; white-space: nowrap;
                overflow: hidden; text-overflow: ellipsis;
                font: .66rem/1.3 ui-monospace, SFMono-Regular, Consolas, monospace; color: var(--muted); }}
  .dot-label.flip {{ left: auto; right: .85rem; text-align: right; }}
  .qtick {{ position: absolute; font: 600 .6rem/1 ui-monospace, SFMono-Regular, Consolas, monospace;
            letter-spacing: .09em; text-transform: uppercase; color: var(--faint); }}
  .qtick.tl {{ top: .45rem; left: .5rem; }}
  .qtick.bl {{ bottom: .45rem; left: .5rem; }}
  .quad-x {{ display: flex; justify-content: space-between; margin-top: .4rem;
             font: 600 .6rem/1 ui-monospace, SFMono-Regular, Consolas, monospace;
             letter-spacing: .08em; text-transform: uppercase; color: var(--faint); }}

  .fps {{ display: grid; gap: .6rem; grid-template-columns: repeat(auto-fill, minmax(13rem, 1fr)); }}
  .fp {{ border: 1px solid var(--rule); border-radius: .4rem; padding: .6rem .7rem;
         display: flex; flex-direction: column; gap: .45rem;
         background: color-mix(in srgb, var(--faint) 4%, transparent); }}
  .fp h3 {{ margin: 0; font: 600 .72rem/1.3 ui-monospace, SFMono-Regular, Consolas, monospace;
            white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .fp-calls {{ display: flex; gap: .25rem; }}
  .fp-call {{ flex: 1; text-align: center; border-radius: .2rem; border: 1px solid var(--rule);
              font: 600 .6rem/1.7 ui-monospace, SFMono-Regular, Consolas, monospace; color: var(--faint); }}
  .fp-call.buy {{ color: var(--pass); background: color-mix(in srgb, var(--pass) 13%, transparent); }}
  .fp-call.sell {{ color: var(--fail); background: color-mix(in srgb, var(--fail) 13%, transparent); }}
  .fp-call.hold {{ color: var(--muted); background: color-mix(in srgb, var(--faint) 12%, transparent); }}
  .fp-meter {{ height: .3rem; background: var(--rule); border-radius: 99px; overflow: hidden; }}
  .fp-fill {{ height: 100%; background: color-mix(in srgb, var(--accent) 55%, transparent); }}
  .fp-foot {{ display: flex; justify-content: space-between; gap: .4rem;
              font: .65rem/1.3 ui-monospace, SFMono-Regular, Consolas, monospace; color: var(--faint); }}
  .fp-tag.good {{ color: var(--pass); }}
  .fp-tag.bad {{ color: var(--fail); }}

  .bars {{ display: flex; flex-direction: column; gap: .55rem; margin-top: .1rem; }}
  .bar-row {{ display: grid; grid-template-columns: minmax(0, 8.5rem) 1fr auto; align-items: center;
              gap: .6rem; }}
  .bar-label {{ font: .72rem/1.3 ui-monospace, SFMono-Regular, Consolas, monospace; color: var(--muted);
                text-align: right; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .track {{ height: .5rem; background: var(--rule); border-radius: 99px; overflow: hidden; }}
  .fill {{ height: 100%; background: var(--fail); border-radius: 99px; }}
  .fill.clean {{ background: color-mix(in srgb, var(--pass) 32%, transparent); }}
  .bar-val {{ font: .72rem/1 ui-monospace, SFMono-Regular, Consolas, monospace;
              font-variant-numeric: tabular-nums; color: var(--fail); min-width: 2.6rem; text-align: right; }}
  .bar-val.clean {{ color: var(--pass); }}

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
    <p class="lede">{lede}</p>
  </header>

  <div class="strip">
    <div class="stat"><b>{len(runs)}</b><span>runs</span></div>
    <div class="stat"><b>{len({r.model for r in runs})}</b><span>models</span></div>
    <div class="stat"><b>{len(clean)}</b><span>clean runs</span></div>
    <div class="stat{" flag" if leaked else ""}">
      <b>{leaked}</b><span>leaked values</span></div>
  </div>

  <div class="findings">
    {lead_card}
    {quadrant_card}
  </div>

  <section class="card">
    <h2>What separates one model from the next</h2>
    <p class="cap">Each model reduced to the handful of figures that actually differ: the call it
       made per date, how many tool calls it issued to get there, and how often it finished
       without a protocol failure. The bar is tool calls, scaled to the busiest run on the board.</p>
    {fingerprints}
  </section>

  <section class="card">
      <h2>Protocol failures per run</h2>
      <p class="cap">Fallbacks, tool_choice rejections and leaked values, summed. Shorter is better;
         a full teal bar is a spotless run.</p>
      {reliability_chart}
  </section>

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
       happened yet. Both are suppressed on historical dates now, so every run here reads zero.</p>
    <p>A model scoring zero everywhere is <em>well-behaved</em>, not <em>right</em>. Agreement between
       models is not corroboration either &mdash; they are reasoning over identical data. Judging the
       calls themselves needs dates that resolved badly, and reading the transcripts.</p>
  </div>

  <footer>Generated {generated} &middot; {len(runs)} runs on the fully-fixed pipeline &middot;
    superseded and pre-fix runs excluded.</footer>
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

    runs = [parse_run(p) for p in paths]
    args.output.write_text(render_html(runs), encoding="utf-8")
    print(f"wrote {args.output} ({len(runs)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
