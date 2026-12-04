"""Step 5 of RAG: generation.

The retrieved chunks are pasted into the prompt as numbered sources, and Claude
is told to answer only from them and cite them as [n]. Grounding the model in
retrieved text is the "augmented" part of retrieval-augmented generation:
the model's job becomes reading, not remembering.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from recall.index import Hit

DEFAULT_MODEL = "claude-opus-5-5"
NO_ANSWER = "I couldn't find anything in your notes about that."
CITATION = re.compile(r"\[(\d+)\]")

SYSTEM = (
    "You answer questions using only the user's own notes, given as numbered sources. "
    "Cite every claim with the source number in square brackets, like [2]. "
    "If the sources don't contain the answer, say so plainly instead of guessing. "
    "Be concise: a few sentences or a short list."
)


@dataclass
class Answer:
    text: str
    cited: list[Hit] = field(default_factory=list)


def build_messages(question: str, hits: list[Hit]) -> tuple[str, str]:
    sources = "\n\n".join(
        f"[{i}] {h.title} ({h.path})\n{h.text}" for i, h in enumerate(hits, start=1)
    )
    return SYSTEM, f"Sources:\n\n{sources}\n\nQuestion: {question}"


def cited_hits(text: str, hits: list[Hit]) -> list[Hit]:
    cited, seen = [], set()
    for m in CITATION.finditer(text):
        n = int(m.group(1))
        if 1 <= n <= len(hits) and n not in seen:
            seen.add(n)
            cited.append(hits[n - 1])
    return cited


def answer(question: str, hits: list[Hit], client, model: str = DEFAULT_MODEL) -> Answer:
    if not hits:
        return Answer(NO_ANSWER)

    system, user = build_messages(question, hits)
    response = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": "medium"},
        # if a safety classifier declines, the API retries on a fallback model
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        return Answer("Claude declined to answer this one. Try rephrasing the question.")

    text = "".join(b.text for b in response.content if b.type == "text").strip()
    return Answer(text, cited_hits(text, hits))
