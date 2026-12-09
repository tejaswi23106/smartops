"""Command line: smartops ask | serve | eval | eval-retrieval | tools"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from .config import Settings


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="smartops")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask", help="ask one question")
    a.add_argument("question")
    a.add_argument("--trace", action="store_true", help="print each agent's step")
    s = sub.add_parser("serve", help="run the API and web UI")
    s.add_argument("--port", type=int, default=8000)
    e = sub.add_parser("eval", help="run the evaluation set through the agents (uses the LLM)")
    e.add_argument("--resume", help="continue an earlier run id")
    e.add_argument("--limit", type=int)
    sub.add_parser("eval-retrieval", help="compare vector, BM25 and hybrid retrieval (no LLM)")
    sub.add_parser("tools", help="list the MCP data tools")
    args = p.parse_args(argv)
    settings = Settings()

    if args.cmd == "ask":
        from .graph import Copilot

        r = Copilot(settings).ask(args.question)
        print(r["answer"])
        if r["citations"]:
            print("\nSources:")
            for c in r["citations"]:
                print(f"  [{c['marker']}] " + (f"{c['title']}, page {c['page']} ({c['section']})" if c["type"] == "sop"
                                                else f"{c['table']} table: {json.dumps(c['query'])}"))
        if args.trace:
            print("\nTrace:")
            for t in r["trace"]:
                print("  " + json.dumps(t))
    elif args.cmd == "serve":
        import uvicorn

        from .api import create_app

        print(f"SmartOps on http://127.0.0.1:{args.port}")
        uvicorn.run(create_app(), host="127.0.0.1", port=args.port)
    elif args.cmd == "eval":
        from .evaluation import run_eval
        from .graph import Copilot

        out = run_eval(Copilot(settings), run_id=args.resume, limit=args.limit)
        print((out / "report.md").read_text(encoding="utf-8"))
    elif args.cmd == "eval-retrieval":
        from .evaluation import retrieval_eval

        rep = retrieval_eval(settings)
        print("| Retrieval | Recall@5 (right page in top 5) | MRR | Missed |\n|---|---|---|---|")
        for mode, r in rep.items():
            print(f"| {mode} | {r['recall@5'] * 100:.0f}% | {r['mrr']:.2f} | {', '.join(r['misses']) or '-'} |")
    elif args.cmd == "tools":
        from .mcp_client import connect

        async def show() -> None:
            async with connect(settings) as tb:
                for t in tb.tools:
                    print(f"{t.name} (read_only={t.annotations.read_only_hint if t.annotations else None})")
                    print(f"  {(t.description or '').splitlines()[0]}")

        asyncio.run(show())
    return 0


if __name__ == "__main__":
    sys.exit(main())
