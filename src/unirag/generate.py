"""Answer generation with a local LLM (Ollama) and source attribution."""
import re

import requests

from . import config, gate
from .retrieve import tokenize

SYSTEM = (
    "You answer students' questions about university rules. "
    "Use ONLY the numbered passages. Answer in one to three short sentences, "
    "in the same language as the question. Copy numbers, dates and deadlines exactly. "
    f'If the passages do not contain the answer, reply exactly: "{gate.REFUSAL}"'
)
MIN_SUPPORT = 0.5


def pages(hit: dict) -> str:
    if hit["page"] == hit["page_end"]:
        return f'page {hit["page"]}'
    return f'pages {hit["page"]}-{hit["page_end"]}'


def build_prompt(question: str, hits: list[dict]) -> str:
    passages = "\n\n".join(
        f'[{n}] {h["title"]}, {pages(h)}, {h["section"]}\n{h["text"]}'
        for n, h in enumerate(hits, start=1))
    return f"Passages:\n\n{passages}\n\nQuestion: {question}\nAnswer:"


def support(answer: str, passage: str) -> float:
    """Share of the answer's words found in the passage. Numbers count three times."""
    words = {w for w in tokenize(answer) if len(w) > 2 or w.isdigit()}
    weights = {w: 3 if w.isdigit() else 1 for w in words}
    if not weights:
        return 0.0
    found = words & set(tokenize(passage))
    return sum(weights[w] for w in found) / sum(weights.values())


def find_source(answer: str, hits: list[dict]) -> int | None:
    """Index of the passage that best supports the answer, or None if none does.

    Small models rarely cite reliably, so the source is matched here instead.
    On a tie, the passage ranked higher by the search wins.
    """
    scores = [support(answer, h["text"]) for h in hits]
    best = max(range(len(hits)), key=lambda i: (scores[i], -i))
    return best if scores[best] >= MIN_SUPPORT else None


def ask_llm(question: str, hits: list[dict]) -> str:
    response = requests.post(f"{config.OLLAMA_URL}/api/chat", timeout=600, json={
        "model": config.LLM_MODEL,
        "stream": False,
        "keep_alive": "10m",
        "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 220},
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": build_prompt(question, hits)}],
    })
    response.raise_for_status()
    text = response.json()["message"]["content"]
    return re.sub(r"\s*\[\d+(?:,\s*\d+)*\]", "", text).strip()


def answer(question: str, retriever, threshold: float | None = None) -> dict:
    hits = retriever.search(question, mode="hybrid_rerank")
    if not gate.passes(hits, threshold):
        return {"answer": gate.REFUSAL, "refused": True, "hits": hits, "source": None}
    text = ask_llm(question, hits)
    refused = gate.REFUSAL.rstrip(".").lower() in text.lower()
    return {"answer": text, "refused": refused, "hits": hits,
            "source": None if refused else find_source(text, hits)}
