"""Keep course content only: drop examples whose source chunk is admin or personal.

    .venv\\Scripts\\python training\\filter_dataset.py

Reads .recall/distill/train.jsonl and the exclude list, writes .recall/distill/clean.jsonl (the file to upload).
"""

import json

import chromadb
from chromadb.config import Settings

SRC, OUT = ".recall/distill/train.jsonl", ".recall/distill/clean.jsonl"
# Path fragments of notes to keep out of training, one per line. Kept in the
# git-ignored .recall/ folder because the note names themselves are private.
EXCLUDE = ".recall/exclude.txt"  # also used by `recall quiz`
PERSONAL = tuple(line.strip().lower() for line in open(EXCLUDE, encoding="utf-8")
                 if line.strip() and not line.startswith("#"))

rows = [json.loads(line) for line in open(SRC, encoding="utf-8")]
notes = chromadb.PersistentClient(path=".recall/chroma",
                                  settings=Settings(anonymized_telemetry=False)).get_collection("notes")
meta = notes.get(ids=[r["chunk_id"] for r in rows], include=["metadatas"])
path = {i: m["path"].replace("\\", "/").lower() for i, m in zip(meta["ids"], meta["metadatas"])}

def personal(r):
    # the source chunk, and every retrieved passage shown in the prompt (sources carry their path)
    text = (path[r["chunk_id"]] + " " + r["messages"][1]["content"].replace("\\", "/")).lower()
    return any(p in text for p in PERSONAL)


kept = [r for r in rows if not personal(r)]
with open(OUT, "w", encoding="utf-8") as f:
    for r in kept:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"kept {len(kept)} of {len(rows)} (dropped {len(rows) - len(kept)} admin/personal)")
