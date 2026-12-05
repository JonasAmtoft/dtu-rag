"""
LLM reranking of retrieved chunks: a small model picks the chunks most useful for the question.
"""

import logging
import re
import time
from typing import List

from config import Config
from log_utils import current_request_id
from rag.llm import chat_completion

logger = logging.getLogger("gunicorn.error")

_PROMPT = (
    "You rank passages from course material for a student's question. "
    "Return the numbers of the {k} passages most useful for answering it, most useful first, "
    "as a comma-separated list and nothing else. Prefer the passages that state the definitions, "
    "theorems and methods the answer needs."
)
_PASSAGE_CHARS = 800  # enough for the heading and the statement; keeps the call small


def rerank(question: str, hits: list, k: int) -> list:
    """The k hits the model finds most useful, best first; embedding order fills any gap or a failed call."""
    if len(hits) <= k:
        return hits
    body = "\n\n".join(f"[{i}] {h.heading or ''}\n{(h.text or '')[:_PASSAGE_CHARS]}" for i, h in enumerate(hits))
    started = time.perf_counter()
    try:
        raw = chat_completion(
            [{"role": "system", "content": _PROMPT.format(k=k)},
             {"role": "user", "content": f"QUESTION: {question}\n\nPASSAGES:\n{body}"}],
            temperature=0.0, max_tokens=80, chat_model=Config.RERANK_MODEL,
        )
    except Exception:
        logger.exception("[req:%s] [rerank] failed, keeping embedding order", current_request_id())
        return hits[:k]
    picked = _picked(raw, len(hits))[:k]
    logger.info("[req:%s] [rerank] %d -> %d in %.2fs order=%s", current_request_id(), len(hits),
                len(picked), time.perf_counter() - started, picked)
    picked += [i for i in range(len(hits)) if i not in picked][:k - len(picked)]
    return [hits[i] for i in picked]


def _picked(raw: str, n: int) -> List[int]:
    """Distinct passage numbers below n, in the order the model gave them."""
    out = []
    for s in re.findall(r"\d+", raw or ""):
        i = int(s)
        if i < n and i not in out:
            out.append(i)
    return out
