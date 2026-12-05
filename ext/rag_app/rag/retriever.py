"""
Qdrant retriever: embedding search, extended with named blocks, BM25 keyword hits and neighbour chunks.
"""

import logging
import math
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import List

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from config import Config
from log_utils import current_request_id
from rag import settings as RAG
from rag.rerank import rerank

logger = logging.getLogger("gunicorn.error")


def _preview(s: str, n: int = 1800) -> str:
    """The text on one line (newlines escaped), cut to n characters, for logging."""
    s =(s or "").replace("\n", "\\n")
    return s[:n] + ("…" if len(s) > n else "")


def _tokens(text: str) -> List[str]:
    """Lowercase words of two or more characters for keyword search; LaTeX commands like \\mathbf are dropped."""
    text = re.sub(r"\\[a-zA-Z]+", " ", (text or "").lower())
    return [t for t in re.findall(r"\w+", text) if len(t) > 1]


class BM25:
    """
    BM25 keyword search over all chunks (heading + text), same as scripts/run_retrieval.py.
    Finds chunks with rare exact words that the embedding search ranks too low.
    """

    K1, B = 1.5, 0.75

    def __init__(self, points: list):
        """Index the term counts and IDF of the given chunks."""
        self.points = points
        self.docs = [Counter(_tokens(f"{p['heading']} {p['text']}")) for p in points]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg_len = (sum(self.lens) / len(self.lens)) if self.lens else 1.0
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, course: str | None = None) -> list:
        """Chunks (as stored in points) best first; only chunks of the given course if one is given."""
        terms = set(_tokens(query))
        scored = []
        for p, doc, length in zip(self.points, self.docs, self.lens):
            if course and p["course"] != course:
                continue
            s = 0.0
            for t in terms:
                f = doc.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.K1 + 1) / (f + self.K1 * (1 - self.B + self.B * length / self.avg_len))
            if s > 0:
                scored.append((s, p))
        scored.sort(key=lambda x: -x[0])
        return [p for _, p in scored]


@dataclass
class Hit:
    idx: int
    score: float
    text: str
    source: str
    heading: str | None = None
    page: int | None = None  # PDF page, only for OCR'd notes
    y: int | None = None  # where on the page the chunk starts
    page_starts: list | None = None  # (offset, page) pairs when the chunk spans pages


class Retriever:
    """Searches the Qdrant collection for the chunks most relevant to a query."""

    KEYWORD_EXTRA = 1  # best keyword (BM25) hits added after the top_k embedding hits
    KEYWORD_RECHECK_S = 60  # how often to ask Qdrant whether the collection changed

    def __init__(self):
        """Connect to Qdrant; a missing collection only logs a warning and is rechecked on use."""
        self.client = QdrantClient(
            url=Config.QDRANT_URL,
            api_key=Config.QDRANT_API_KEY,
        )
        self.collection = Config.QDRANT_COLLECTION
        self._bm25 = None
        self._bm25_count = -1
        self._bm25_checked = 0.0
        self._by_index = {}
        self._bm25_lock = threading.Lock()

        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection not in collections:
            logger.warning(
                "[req:%s] [retriever] Qdrant collection '%s' not found. "
                "Available: %s. Ingest notes to populate it.",
                current_request_id(),
                self.collection,
                collections,
            )
            self._ready = False
        else:
            self._ready = True
            info = self.client.get_collection(self.collection)
            logger.info(
                "[req:%s] [retriever] connected to Qdrant collection '%s' (%d points)",
                current_request_id(),
                self.collection,
                info.points_count,
            )

    def _ensure_ready(self) -> bool:
        """Whether the collection exists; rechecked, since it may be created after startup."""
        if self._ready:
            return True
        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection in collections:
            self._ready = True
            info = self.client.get_collection(self.collection)
            logger.info(
                "[req:%s] [retriever] collection '%s' now available (%d points)",
                current_request_id(),
                self.collection,
                info.points_count,
            )
        return self._ready

    def _keyword_index(self) -> BM25:
        """
        BM25 index over every chunk in the collection, built on first use.
        Rebuilt when the point count changes (a re-ingest), checked at most every KEYWORD_RECHECK_S seconds.
        """
        if self._bm25 is not None and time.monotonic() - self._bm25_checked < self.KEYWORD_RECHECK_S:
            return self._bm25
        with self._bm25_lock:
            now = time.monotonic()
            if self._bm25 is not None and now - self._bm25_checked < self.KEYWORD_RECHECK_S:
                return self._bm25
            self._bm25_checked = now
            count = self.client.get_collection(self.collection).points_count
            if self._bm25 is not None and count == self._bm25_count:
                return self._bm25
            points, offset = [], None
            while True:
                batch, offset = self.client.scroll(
                    collection_name=self.collection, limit=256, offset=offset, with_payload=True, with_vectors=False
                )
                for point in batch:
                    payload = point.payload or {}
                    meta = payload.get("metadata", {})
                    points.append({
                        "id": point.id,
                        "text": payload.get("page_content", ""),
                        "heading": meta.get("heading") or "",
                        "course": meta.get("course"),
                        "meta": meta,
                    })
                if offset is None:
                    break
            self._by_index = {(p["meta"].get("source"), p["meta"].get("chunk_index")): p for p in points}
            self._bm25, self._bm25_count = BM25(points), count
            logger.info("[req:%s] [retrieve] keyword index built (%d chunks)", current_request_id(), len(points))
            return self._bm25

    def chunk(self, source: str, idx: int) -> dict | None:
        """One chunk by its source and number: text, heading, page, y and page_starts, or None."""
        if not self._ensure_ready():
            return None
        self._keyword_index()
        p = self._by_index.get((source, idx))
        if p is None:
            return None
        meta = p["meta"]
        return {
            "text": p["text"],
            "heading": meta.get("heading"),
            "page": meta.get("page"),
            "y": meta.get("y"),
            "page_starts": meta.get("page_starts"),
        }

    def _keyword_extra(self, query_text: str, have: set, course: str | None) -> List[Hit]:
        """The best KEYWORD_EXTRA keyword hits that the embedding search did not already return (score 0.0)."""
        extra = []
        for p in self._keyword_index().search(query_text, course):
            if len(extra) >= self.KEYWORD_EXTRA:
                break
            if p["id"] in have:
                continue
            meta = p["meta"]
            extra.append(Hit(
                idx=meta.get("chunk_index", 0),
                score=0.0,
                text=p["text"],
                source=meta.get("source", ""),
                heading=meta.get("heading"),
                page=meta.get("page"),
                y=meta.get("y"),
                page_starts=meta.get("page_starts"),
            ))
        return extra

    def _named_blocks(self, query_text: str, course: str | None) -> List[Hit]:
        """
        The first chunk of each block the question names by number ("Theorem 5.6.4"), score 0.0.
        Neither the embedding nor BM25 finds a block from its number. Word and number must match;
        if no heading has the word (e.g. another language), the number alone is used.
        """
        found = []
        for word, num in re.findall(r"([^\W\d_]+)\s+(\d+(?:\.\d+)+)", query_text or ""):
            points = sorted(
                (p for p in self._keyword_index().points
                 if (not course or p["course"] == course)
                 and re.match(rf"(?:\w+\s+)?{re.escape(num)}(?![.\d])", p["heading"])),
                key=lambda p: p["meta"].get("chunk_index", 0),
            )
            same = [p for p in points if p["heading"].lower().startswith(word.lower() + " ")]
            for p in same[:1] or points[:2]:
                if all(f is not p for f in found):
                    found.append(p)
        return [Hit(
            idx=p["meta"].get("chunk_index", 0),
            score=0.0,
            text=p["text"],
            source=p["meta"].get("source", ""),
            heading=p["meta"].get("heading"),
            page=p["meta"].get("page"),
            y=p["meta"].get("y"),
            page_starts=p["meta"].get("page_starts"),
        ) for p in found]

    def _neighbours(self, hits: List[Hit]) -> List[Hit]:
        """The chunk after each hit in the same source, if not already a hit (score 0.0), in hit order."""
        self._keyword_index()
        have = {(h.source, h.idx) for h in hits}
        extra = []
        for h in hits:
            key = (h.source, h.idx + 1)
            p = self._by_index.get(key)
            if p is None or key in have:
                continue
            have.add(key)
            meta = p["meta"]
            extra.append(Hit(
                idx=meta.get("chunk_index", 0),
                score=0.0,
                text=p["text"],
                source=meta.get("source", ""),
                heading=meta.get("heading"),
                page=meta.get("page"),
                y=meta.get("y"),
                page_starts=meta.get("page_starts"),
            ))
        return extra

    def search(
        self,
        query_vec: np.ndarray,
        top_k: int,
        *,
        log_hits: bool = True,
        course: str | None = None,
        query_text: str | None = None,
    ) -> List[Hit]:
        """
        The top_k embedding hits (reranked when enabled), with named blocks first,
        then keyword hits and neighbour chunks appended (score 0.0).
        """
        if not self._ensure_ready():
            if log_hits:
                logger.info(
                    "[req:%s] [retrieve] collection not ready, returning empty hits",
                    current_request_id(),
                )
            return []

        q = query_vec.astype("float32")
        if q.ndim != 1:
            q = q.flatten()

        if log_hits:
            logger.info(
                "[req:%s] [retrieve] top_k=%d vec_dim=%d course=%s",
                current_request_id(),
                top_k,
                len(q),
                course or "-",
            )

        q_filter = None
        if course:
            q_filter = Filter(
                must=[
                    FieldCondition(
                        key="metadata.course",
                        match=MatchValue(value=course),
                    )
                ]
            )

        reranking = RAG.RERANK and bool(query_text)
        try:
            results = self.client.query_points(
                collection_name=self.collection,
                query=q.tolist(),
                limit=max(top_k, RAG.RERANK_CANDIDATES) if reranking else top_k,
                query_filter=q_filter,
                with_payload=True,
            ).points
        except Exception:
            logger.exception(
                "[req:%s] [retrieve] query_points failed collection=%s top_k=%d vec_dim=%d course=%s",
                current_request_id(),
                self.collection,
                top_k,
                len(q),
                course or "-",
            )
            raise

        hits: List[Hit] = []
        for rank, point in enumerate(results, start=1):
            payload = point.payload or {}
            meta = payload.get("metadata", {})

            hit = Hit(
                idx=meta.get("chunk_index", rank),
                score=float(point.score),
                text=payload.get("page_content", ""),
                source=meta.get("source", ""),
                heading=meta.get("heading"),
                page=meta.get("page"),
                y=meta.get("y"),
                page_starts=meta.get("page_starts"),
            )
            hits.append(hit)

            if log_hits:
                logger.info(
                    "[req:%s] [retrieve] #%d id=%s score=%.6f src=%s heading=%s chars=%d preview=%s",
                    current_request_id(),
                    rank,
                    point.id,
                    hit.score,
                    hit.source,
                    (hit.heading or ""),
                    len(hit.text or ""),
                    _preview(hit.text or ""),
                )

        point_ids = {id(h): p.id for h, p in zip(hits, results)}
        if reranking:
            hits = rerank(query_text, hits, top_k)

        if query_text:
            named = self._named_blocks(query_text, course)
            keys = {(h.source, h.idx) for h in named}
            hits = named + [h for h in hits if (h.source, h.idx) not in keys]
            for hit in named:
                point_ids[id(hit)] = self._by_index[(hit.source, hit.idx)]["id"]
                if log_hits:
                    logger.info(
                        "[req:%s] [retrieve] named src=%s heading=%s chars=%d",
                        current_request_id(),
                        hit.source,
                        (hit.heading or ""),
                        len(hit.text or ""),
                    )

            for hit in self._keyword_extra(query_text, {point_ids[id(h)] for h in hits}, course):
                hits.append(hit)
                if log_hits:
                    logger.info(
                        "[req:%s] [retrieve] #%d keyword src=%s heading=%s chars=%d preview=%s",
                        current_request_id(),
                        len(hits),
                        hit.source,
                        (hit.heading or ""),
                        len(hit.text or ""),
                        _preview(hit.text or ""),
                    )

        if RAG.NEIGHBOUR_CHUNKS:
            for hit in self._neighbours(hits):
                hits.append(hit)
                if log_hits:
                    logger.info(
                        "[req:%s] [retrieve] #%d neighbour src=%s heading=%s chars=%d preview=%s",
                        current_request_id(),
                        len(hits),
                        hit.source,
                        (hit.heading or ""),
                        len(hit.text or ""),
                        _preview(hit.text or ""),
                    )

        return hits
