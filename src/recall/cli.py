"""Command line: recall index | search | ask | eval."""

from __future__ import annotations

import argparse
import os
import sys
import textwrap
from pathlib import Path

DEFAULT_HOME = os.environ.get("RECALL_HOME", ".recall")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="recall", description="Ask questions about your own notes.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--home", default=DEFAULT_HOME, help="where the index lives (default .recall)")

    sp = sub.add_parser("index", help="index (or re-index) a folder of notes")
    sp.add_argument("folder")
    common(sp)

    sp = sub.add_parser("search", help="show the most relevant chunks, no LLM")
    sp.add_argument("question")
    sp.add_argument("-k", type=int, default=5)
    common(sp)

    sp = sub.add_parser("ask", help="answer from your notes with Claude or a local model, with citations")
    sp.add_argument("question")
    sp.add_argument("-k", type=int, default=6)
    sp.add_argument("--model")
    sp.add_argument("--local", action="store_true", help="answer with a local Ollama model, nothing leaves this machine")
    common(sp)

    sp = sub.add_parser("eval", help="score retrieval against a JSONL of questions")
    sp.add_argument("cases")
    sp.add_argument("-k", type=int, default=5)
    common(sp)
    return p


class AskError(Exception):
    """A failed `ask`, with a message fit to print."""


def _ask_local(args, hits):
    from recall.local import DEFAULT_LOCAL_MODEL, DEFAULT_URL, LocalModelError, answer_local

    model = args.model or os.environ.get("RECALL_LOCAL_MODEL") or DEFAULT_LOCAL_MODEL
    url = os.environ.get("RECALL_OLLAMA_URL") or DEFAULT_URL
    try:
        return answer_local(args.question, hits, model=model, url=url)
    except LocalModelError as e:
        raise AskError(str(e)) from e


def _ask_claude(args, hits):
    import anthropic

    from recall.answer import DEFAULT_MODEL, answer

    model = args.model or os.environ.get("RECALL_MODEL") or DEFAULT_MODEL
    try:
        return answer(args.question, hits, client=anthropic.Anthropic(), model=model)
    except anthropic.AuthenticationError as e:
        raise AskError("Claude rejected the API key. Check ANTHROPIC_API_KEY in .env.") from e
    except anthropic.APIConnectionError as e:
        raise AskError("Couldn't reach the Claude API. Check your connection.") from e
    except TypeError as e:  # raised by the SDK when no credentials are configured at all
        raise AskError(
            f"No Claude credentials found ({e}). Put ANTHROPIC_API_KEY in .env or run `ant auth login`."
        ) from e


def main(argv: list[str] | None = None, embed_model=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)

    from dotenv import load_dotenv

    from recall.index import NoteIndex
    from recall.loader import load_notes

    load_dotenv()
    home = Path(args.home)

    if args.cmd == "index":
        try:
            notes = load_notes(args.folder)
        except FileNotFoundError as e:
            print(e)
            return 1
        idx = NoteIndex(home, embed_model=embed_model)
        r = idx.sync(notes)
        print(
            f"{len(notes)} notes: {r.added} added, {r.updated} updated, "
            f"{r.removed} removed, {r.unchanged} unchanged. {idx.chunk_count()} chunks in {home}"
        )
        return 0

    if not (home / "manifest.json").exists():
        print(f"No index in {home}. Run: recall index <notes folder>")
        return 1
    idx = NoteIndex(home, embed_model=embed_model)

    if args.cmd == "search":
        for i, h in enumerate(idx.search(args.question, k=args.k), start=1):
            snippet = textwrap.shorten(" ".join(h.text.split()), 160)
            print(f"[{i}] {h.score:.2f}  {h.path}\n    {snippet}")
        return 0

    if args.cmd == "eval":
        from recall.evaluate import evaluate, load_cases

        res = evaluate(load_cases(args.cases), idx.search, k=args.k)
        for row in res.rows:
            mark = f"#{row.rank}" if row.rank else "miss"
            print(f"{mark:>5}  {row.question}  ->  {row.expected}")
        print(f"\nhit rate@{res.k}: {res.hit_rate:.0%}   MRR: {res.mrr:.2f}   ({len(res.rows)} questions)")
        return 0

    if args.cmd == "ask":
        hits = idx.search(args.question, k=args.k)
        try:
            result = _ask_local(args, hits) if args.local else _ask_claude(args, hits)
        except AskError as e:
            print(e)
            return 1
        print(result.text)
        if result.cited:
            print("\nSources:")
            for i, h in enumerate(hits, start=1):
                if h in result.cited:
                    print(f"  [{i}] {h.path}")
                    if args.local:  # small models misread, so show what they read
                        print(textwrap.indent(h.text.strip(), "      "))
                        print()
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
