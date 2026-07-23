"""Run one TradingAgents analysis against a chosen provider/model.

Defaults to a local LM Studio server; pass --provider/--model to compare
against a hosted API. Examples:

    python run_local.py
    python run_local.py --model ornith-1.0-9b
    python run_local.py --provider glm --model glm-4.6
    python run_local.py --provider openrouter --model qwen/qwen3-max --ticker AAPL
"""
import argparse
import sys

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.trading_graph import TradingAgentsGraph

LOCAL_BACKEND_URL = "http://localhost:1234/v1"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", default="openai_compatible",
                        help="LLM provider (default: openai_compatible, i.e. a local server)")
    parser.add_argument("--model", default="local-model",
                        help="Model for both deep and quick thinking (default: local-model)")
    parser.add_argument("--quick-model", default=None,
                        help="Override the quick-thinking model (default: same as --model)")
    parser.add_argument("--backend-url", default=None,
                        help=f"Endpoint for local/compatible providers (default: {LOCAL_BACKEND_URL}); "
                             "ignored by providers that ship their own")
    parser.add_argument("--ticker", default="BTC-USD", help="Ticker to analyze (default: BTC-USD)")
    parser.add_argument("--date", default="2024-11-01", help="Analysis date, YYYY-MM-DD (default: 2024-11-01)")
    parser.add_argument("--rounds", type=int, default=1, help="Bull/bear debate rounds (default: 1)")
    return parser.parse_args()


def main():
    args = parse_args()

    # Agent reports contain em-dashes and box characters; on Windows a redirected
    # stdout defaults to cp1252 and the run dies mid-report on the first one.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    config = DEFAULT_CONFIG.copy()
    config["llm_provider"] = args.provider
    config["deep_think_llm"] = args.model
    config["quick_think_llm"] = args.quick_model or args.model
    config["max_debate_rounds"] = args.rounds

    # Providers with their own endpoint (glm, openrouter, deepseek, ...) resolve
    # it themselves; only user-supplied endpoints need a URL, and those are the
    # ones defaulting to the local server.
    if args.backend_url:
        config["backend_url"] = args.backend_url
    elif args.provider in ("openai_compatible", "openai"):
        config["backend_url"] = LOCAL_BACKEND_URL

    print(
        f"provider={config['llm_provider']} model={config['deep_think_llm']} "
        f"quick={config['quick_think_llm']} url={config.get('backend_url')} "
        f"ticker={args.ticker} date={args.date} rounds={args.rounds}",
        flush=True,
    )

    ta = TradingAgentsGraph(debug=True, config=config)
    _, decision = ta.propagate(args.ticker, args.date)
    print(decision)


if __name__ == "__main__":
    main()
