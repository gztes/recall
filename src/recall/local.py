"""Step 5 of RAG, fully local: the same grounded prompt, answered by Ollama.

Nothing leaves the machine: only loopback addresses are accepted, proxies are
bypassed, and Ollama's cloud-hosted models are refused.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from recall.answer import NO_ANSWER, Answer, build_messages, cited_hits
from recall.index import Hit

DEFAULT_LOCAL_MODEL = "qwen3:1.7b"
DEFAULT_URL = "http://127.0.0.1:11434"
LOOPBACK = {"127.0.0.1", "localhost", "::1"}


class LocalModelError(Exception):
    """The local model couldn't answer, with a message fit to show the user."""


def answer_local(
    question: str, hits: list[Hit], model: str = DEFAULT_LOCAL_MODEL, url: str = DEFAULT_URL
) -> Answer:
    if urlsplit(url).hostname not in LOOPBACK or model.endswith("cloud"):
        raise LocalModelError("--local only uses models on this machine, so your notes stay here.")
    if not hits:
        return Answer(NO_ANSWER)

    system, user = build_messages(question, hits)
    content = _chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}], model, url
    )
    # some models think anyway, and may not send the opening tag
    text = content.rpartition("</think>")[2].strip()
    return Answer(text, cited_hits(text, hits))


def complete_local(prompt: str, model: str = DEFAULT_LOCAL_MODEL, url: str = DEFAULT_URL,
                   temperature: float = 0.3) -> str:
    """One plain prompt, one reply: used by the quiz to write and check questions."""
    content = _chat([{"role": "user", "content": prompt}], model, url, temperature)
    return content.rpartition("</think>")[2].strip()


def _chat(messages: list[dict], model: str, url: str, temperature: float = 0) -> str:
    if urlsplit(url).hostname not in LOOPBACK or model.endswith("cloud"):
        raise LocalModelError("--local only uses models on this machine, so your notes stay here.")
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "keep_alive": "30m",  # stay loaded between questions in a chat or revision session
        # the default context can be smaller than the sources, and Ollama truncates silently
        "options": {"num_ctx": 8192, "temperature": temperature},
    }
    request = urllib.request.Request(
        f"{url.rstrip('/')}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=600) as response:
            return json.load(response)["message"]["content"]
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise LocalModelError(f"Model not found. Run: ollama pull {model}") from e
        raise LocalModelError(f"Ollama returned an error ({e.code}).") from e
    except OSError as e:
        raise LocalModelError("Couldn't reach Ollama. Is it running?") from e
