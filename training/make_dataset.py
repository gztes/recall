"""Build the distillation dataset: teacher (qwen3:4b-instruct) answers, student learns.

    .venv\\Scripts\\python training\\make_dataset.py 200

Writes .recall/distill/train.jsonl (git-ignored: it is made from your notes).
Safe to stop and rerun: chunks already used are skipped.
"""

from __future__ import annotations

import json
import random
import sys
import time
import urllib.request
from pathlib import Path

from recall.answer import build_messages
from recall.distill import clean_question, keep_answer, too_similar
from recall.index import NoteIndex
from recall.local import answer_local
from recall.quiz import ASK_FOR_QUESTION, load_exclude

TEACHER = "qwen3:4b-instruct"
OUT = Path(".recall/distill/train.jsonl")
# the baseline questions: never train on them or close rewordings
HELD_OUT = [
    "What did I cover in circular supply chain session 6?",
    "In vendor leasing, whose balance sheet are the products on, who pays interest, and when is it safer?",
    "What is the circularity percentage of remanufacturing and recycling?",
    "When should a company not use blockchain?",
]


def chat(prompt: str) -> str:
    # num_ctx must match answer_local's, or Ollama reloads the model on every switch
    body = {"model": TEACHER, "messages": [{"role": "user", "content": prompt}],
            "stream": False, "options": {"temperature": 0.7, "num_ctx": 8192}}
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=600) as r:
        return json.load(r)["message"]["content"]


def retry(fn, *args, tries: int = 3):
    """The Arc GPU sometimes crashes ("device lost"); Ollama restarts it, so wait and retry."""
    for attempt in range(tries):
        try:
            return fn(*args)
        except Exception as e:  # noqa: BLE001
            if attempt == tries - 1:
                raise
            print(f"  ollama failed ({e}); retrying in 15 s", flush=True)
            time.sleep(15)


def main(target: int) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = [json.loads(line) for line in OUT.open(encoding="utf-8")] if OUT.exists() else []
    used = {d["chunk_id"] for d in done}
    kept = len(done)

    idx = NoteIndex(".recall")
    stored = idx._collection.get(include=["documents", "metadatas"])
    exclude = load_exclude(".recall")  # private notes never become training data
    chunks = [(i, t) for i, t, m in zip(stored["ids"], stored["documents"], stored["metadatas"])
              if len(t) > 300 and not any(x in m["path"].replace("\\", "/").lower() for x in exclude)]
    print(f"{len(chunks)} eligible chunks", flush=True)
    random.Random(0).shuffle(chunks)

    for chunk_id, text in chunks:
        if kept >= target:
            break
        if chunk_id in used:
            continue
        t = time.time()
        question = clean_question(retry(chat, ASK_FOR_QUESTION + text))
        if not question or too_similar(question, HELD_OUT):
            print(f"skip question: {question!r}", flush=True)
            continue
        hits = idx.search(question, k=6)
        answer = retry(answer_local, question, hits, TEACHER).text
        if not keep_answer(answer):
            print(f"skip answer (no citation): {question}", flush=True)
            continue
        system, user = build_messages(question, hits)
        row = {"chunk_id": chunk_id, "question": question, "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer}]}
        with OUT.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        kept += 1
        print(f"{kept}/{target}  {time.time() - t:4.0f}s  {question}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
