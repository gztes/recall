"""`recall chat`: keep the index and the model loaded and just type questions."""

from __future__ import annotations

import textwrap
from collections.abc import Callable

from recall.answer import Answer
from recall.feedback import Log
from recall.index import Hit
from recall.quiz import Quiz

HELP = """Type a question, or:
  /show N            the full passage behind source [N]
  /good              the last answer was right
  /bad [correction]  the last answer was wrong (add the right answer if you know it)
  /quiz [topic]      read a passage from your notes, then answer a question on it
  /quit              leave (Ctrl+C works too)"""
CLEAR = "\033[2J\033[H"


def run_chat(
    search: Callable[[str, int], list[Hit]],
    answer: Callable[[str, list[Hit]], Answer],
    log: Log,
    model: str,
    quiz: Quiz | None = None,
    input_fn: Callable[[str], str] | None = None,
    print_fn: Callable[..., None] = print,
    k: int = 6,
) -> None:
    input_fn = input_fn or (lambda prompt: input(prompt))  # looked up at call time
    last_id: str | None = None
    last_hits: list[Hit] = []
    print_fn(f"recall chat ({model}). /help for commands.\n")

    while True:
        try:
            line = input_fn("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print_fn("")
            return
        if not line:
            continue

        if line.startswith("/"):
            cmd, _, rest = line.partition(" ")
            rest = rest.strip()
            if cmd in ("/quit", "/exit", "/q"):
                return
            if cmd in ("/good", "/bad"):
                if last_id is None:
                    print_fn("Nothing to mark yet.")
                    continue
                log.mark(last_id, cmd[1:], rest or None)
                print_fn("Marked. Thanks, that goes into the next training set.\n")
                continue
            if cmd == "/show":
                n = int(rest) if rest.isdigit() else 0
                if 1 <= n <= len(last_hits):
                    h = last_hits[n - 1]
                    print_fn(f"[{n}] {h.path}\n{textwrap.indent(h.text.strip(), '    ')}\n")
                else:
                    print_fn("Usage: /show N, with N one of the sources of the last answer.")
                continue
            if cmd == "/quiz" and quiz is not None:
                try:
                    last_id = _run_quiz(quiz, rest or None, log, model, input_fn, print_fn)
                except Exception as e:  # noqa: BLE001
                    print_fn(f"{e} Ollama usually recovers: try /quiz again.\n")
                last_hits = []
                continue
            print_fn(HELP)
            continue

        hits = search(line, k)
        print_fn("thinking... (Ctrl+C to cancel)")
        try:
            result = answer(line, hits)
        except KeyboardInterrupt:
            print_fn("Cancelled. Ask another question, or /quit.\n")
            continue
        except Exception as e:  # noqa: BLE001  a GPU hiccup shouldn't end the session
            print_fn(f"{e} Ollama usually recovers: try again.\n")
            continue
        last_id, last_hits = log.answer(line, hits, result.text, model), hits
        print_fn(f"\n{result.text}\n")
        cited = [i for i, h in enumerate(hits, start=1) if h in result.cited]
        for i in cited:
            print_fn(f"  [{i}] {hits[i - 1].path}")
        if cited:
            print_fn("  (/show N for the passage, /good or /bad to mark the answer)\n")


def _run_quiz(quiz: Quiz, topic, log: Log, model: str, input_fn, print_fn) -> str | None:
    hit = quiz.pick(topic) if quiz.pick else None
    if hit is None:
        print_fn("No passage found for that topic.")
        return None
    print_fn(f"\nRead this ({hit.path}):\n\n{textwrap.indent(hit.text.strip(), '    ')}\n")
    try:
        input_fn("Press Enter when you're ready for the question... ")
    except (EOFError, KeyboardInterrupt):
        return None
    print_fn(CLEAR)
    question = quiz.question(hit)
    if not question:
        print_fn("The model couldn't write a question for that passage. Try /quiz again.")
        return None
    print_fn(f"Q: {question}\n")
    try:
        user_answer = input_fn("your answer> ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    feedback = quiz.grade(hit, question, user_answer)
    print_fn(f"\n{feedback}\n\nFrom your notes ({hit.path}):\n{textwrap.indent(hit.text.strip(), '    ')}\n")
    print_fn("(/bad if the check itself was wrong)\n")
    return log.quiz(hit, question, user_answer, feedback, model)
