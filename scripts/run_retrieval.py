"""Retrieval test: rank of each expected page for every question with expected pages in eval/questions.csv.

Compares four searches over the chunks:
- dense:   embedding of the question → nearest chunks in Qdrant
- bm25:    keyword search over the same chunks, computed locally
- hybrid:  dense and bm25 merged with reciprocal rank fusion (RRF)
- context: dense search over chunks embedded with a short chat-model context ("contextual retrieval");
           contexts are cached in eval/chunk_context.json, so only missing ones call the chat model.

Usage (from the repo root, with the docker stack up):  python scripts/run_retrieval.py
Reads EMBEDDINGS_URL, EMBEDDINGS_MODEL, CHAT_URL, CHAT_MODEL and LLM_API_KEY from ext/rag_app/.env.
"""

import csv
import json
import math
import re
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path


QDRANT_URL = "http://localhost:6333"
COLLECTION = "mat1_notes"
ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / "ext" / "rag_app" / ".env"
QUESTIONS = ROOT / "eval" / "questions.csv"
RESULTS_DIR = ROOT / "eval" / "results"
CONTEXT_FILE = ROOT / "eval" / "chunk_context.json"

DEPTH = 30  # how far down each ranking we look
TOP_K_APP = 10  # what the app sends to the chat model (RAG_TOP_K_DEFAULT)
KS = [3, 6, 10, 20]
RRF_K = 60  # standard constant in reciprocal rank fusion
BM25_K1, BM25_B = 1.5, 0.75

EMBED_BATCH = 64  # texts per embeddings request
CONTEXT_WORKERS = 8  # parallel chat calls when writing contexts

CONTEXT_PROMPT = (
    "You get an excerpt (chunk) from a Danish first-year math textbook (MAT1), with the text just before "
    "and after it. Write 1 to 2 short sentences in Danish that situate the excerpt for search: which section "
    "it belongs to, what it defines, states or shows, and what it is typically used for. "
    "Output only the sentences."
)


def _post(url: str, payload: dict, headers: dict | None = None) -> dict:
    """POST JSON to url and return the JSON reply."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def _read_env() -> dict:
    """Read KEY=value lines from the rag_app .env file."""
    env = {}
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def _embeddings_url(url: str) -> str:
    """Same normalisation as Config.embeddings_base_url, plus the /embeddings path."""
    for suffix in ["/embeddings", "/v1/embeddings"]:
        if url.endswith(suffix):
            url = url[: -len(suffix)]
            break
    if not url.endswith("/v1"):
        url = url.rstrip("/") + "/v1"
    return url + "/embeddings"


def _embed(env: dict, text: str) -> list[float]:
    """Embed a single text."""
    return _embed_many(env, [text])[0]


def _embed_many(env: dict, texts: list[str]) -> list[list[float]]:
    """Embed a list of texts, EMBED_BATCH at a time, in the same order."""
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH):
        r = _post(
            _embeddings_url(env["EMBEDDINGS_URL"]),
            {"model": env["EMBEDDINGS_MODEL"], "input": texts[i : i + EMBED_BATCH]},
            {"Authorization": f"Bearer {env['LLM_API_KEY']}"},
        )
        vectors += [d["embedding"] for d in sorted(r["data"], key=lambda d: d["index"])]
    return vectors


def _write_context(env: dict, before: dict | None, chunk: dict, after: dict | None) -> str:
    """Ask the chat model for 1–2 sentences that situate the chunk in the book."""
    neighbour = lambda c: f"{c['heading']}\n{c['text'][:800]}" if c else "(none)"
    prompt = (
        f"Text before:\n{neighbour(before)}\n\n"
        f"Excerpt (page {chunk['page']}):\n{chunk['heading']}\n{chunk['text']}\n\n"
        f"Text after:\n{neighbour(after)}"
    )
    payload = {
        "model": env["CHAT_MODEL"],
        "messages": [
            {"role": "system", "content": CONTEXT_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }
    r = _post(env["CHAT_URL"], payload, {"Authorization": f"Bearer {env['LLM_API_KEY']}"})
    return r["choices"][0]["message"]["content"].strip()


def _contexts(env: dict, chunks: list[dict]) -> dict:
    """Return {chunk id: context} from the cache file, writing and saving missing contexts."""
    cache = json.loads(CONTEXT_FILE.read_text(encoding="utf-8")) if CONTEXT_FILE.exists() else {}
    ordered = sorted(chunks, key=lambda c: (c["source"], c["chunk_index"]))
    todo = [
        (ordered[i - 1] if i > 0 else None, c, ordered[i + 1] if i + 1 < len(ordered) else None)
        for i, c in enumerate(ordered)
        if str(c["id"]) not in cache
    ]
    if todo:
        print(f"Writing context for {len(todo)} chunks (once, cached in {CONTEXT_FILE.name}) ...")
        with ThreadPoolExecutor(CONTEXT_WORKERS) as pool:
            futures = {pool.submit(_write_context, env, *t): t[1]["id"] for t in todo}
            for n, future in enumerate(as_completed(futures), start=1):
                try:
                    cache[str(futures[future])] = future.result()
                except Exception as e:
                    print(f"  chunk {futures[future]}: {e}")
                if n % 50 == 0 or n == len(todo):
                    print(f"  {n}/{len(todo)}")
                    CONTEXT_FILE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return cache


def _unit(vector: list[float]) -> list[float]:
    """Return the vector scaled to unit length."""
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector]


def _nearest(query: list[float], ids: list, vectors: list[list[float]]) -> list:
    """Cosine search over local vectors (all unit length) → chunk ids, best first."""
    q = _unit(query)
    scores = [(sum(a * b for a, b in zip(q, v)), doc_id) for doc_id, v in zip(ids, vectors)]
    scores.sort(key=lambda x: -x[0])
    return [doc_id for _, doc_id in scores[:DEPTH]]


def _all_chunks() -> list[dict]:
    """Scroll every chunk in the collection → [{id, source, chunk_index, page, heading, text}]."""
    chunks, offset = [], None
    while True:
        payload = {"limit": 256, "with_payload": True, "with_vector": False}
        if offset is not None:
            payload["offset"] = offset
        r = _post(f"{QDRANT_URL}/collections/{COLLECTION}/points/scroll", payload)["result"]
        for p in r["points"]:
            meta = p["payload"].get("metadata", {})
            chunks.append({
                "id": p["id"],
                "source": meta.get("source", ""),
                "chunk_index": meta.get("chunk_index") or 0,
                "page": meta.get("page"),
                "heading": meta.get("heading", ""),
                "text": p["payload"].get("page_content", ""),
            })
        offset = r.get("next_page_offset")
        if offset is None:
            return chunks


def _dense(vector: list[float]) -> list:
    """The app's search: nearest chunks by embedding → chunk ids, best first."""
    r = _post(f"{QDRANT_URL}/collections/{COLLECTION}/points/query", {"query": vector, "limit": DEPTH})
    return [p["id"] for p in r["result"]["points"]]


def _tokens(text: str) -> list[str]:
    """Return lowercase words of two or more characters, with LaTeX commands like \\mathbf dropped."""
    text = re.sub(r"\\[a-zA-Z]+", " ", text.lower())
    return [t for t in re.findall(r"\w+", text) if len(t) > 1]


class BM25:
    """Plain BM25 over the chunk texts (heading included, it is short and informative)."""

    def __init__(self, chunks: list[dict]):
        """Index the chunks' term counts, lengths and IDF."""
        self.ids = [c["id"] for c in chunks]
        self.docs = [Counter(_tokens(c["heading"] + " " + c["text"])) for c in chunks]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lens) / len(self.lens)
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str) -> list:
        """Return the ids of the best-scoring chunks for the query, best first."""
        terms = set(_tokens(query))
        scores = []
        for doc_id, doc, length in zip(self.ids, self.docs, self.lens):
            s = 0.0
            for t in terms:
                f = doc.get(t, 0)
                if f:
                    s += self.idf[t] * f * (BM25_K1 + 1) / (f + BM25_K1 * (1 - BM25_B + BM25_B * length / self.avg_len))
            if s > 0:
                scores.append((s, doc_id))
        scores.sort(key=lambda x: -x[0])
        return [doc_id for _, doc_id in scores[:DEPTH]]


def _rrf(*rankings: list) -> list:
    """Reciprocal rank fusion: each list gives 1/(RRF_K + rank) to its chunks."""
    scores = Counter()
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1 / (RRF_K + rank)
    return [doc_id for doc_id, _ in scores.most_common(DEPTH)]


def _page_rank(ranking: list, page_of: dict, page: int) -> int | None:
    """Return the 1-based rank of the first chunk that starts on the page, or None."""
    for rank, doc_id in enumerate(ranking, start=1):
        if page_of[doc_id] == page:
            return rank
    return None


def main() -> int:
    """Rank the expected pages under every search method, save the ranks and print top-k hit rates."""
    env = _read_env()
    with open(QUESTIONS, encoding="utf-8-sig", newline="") as f:
        questions = [q for q in csv.DictReader(f, delimiter=";") if q["forventede_sider"].strip()]

    chunks = _all_chunks()
    page_of = {c["id"]: c["page"] for c in chunks}
    heading_of = {c["id"]: c["heading"] for c in chunks}
    bm25 = BM25(chunks)
    print(f"{len(chunks)} chunks, {len(questions)} questions with expected pages")

    context = _contexts(env, chunks)
    with_context = [c for c in chunks if str(c["id"]) in context]
    print(f"Embedding {len(with_context)} chunks with context ...")
    context_ids = [c["id"] for c in with_context]
    context_vectors = [
        _unit(v)
        for v in _embed_many(env, [f"{context[str(c['id'])]}\n{c['heading']}\n{c['text']}" for c in with_context])
    ]

    methods = ["dense", "bm25", "hybrid", "context"]
    rows = []
    for q in questions:
        q_vector = _embed(env, q["spoergsmaal"])
        dense = _dense(q_vector)
        keyword = bm25.search(q["spoergsmaal"])
        rankings = {
            "dense": dense,
            "bm25": keyword,
            "hybrid": _rrf(dense, keyword),
            "context": _nearest(q_vector, context_ids, context_vectors),
        }

        for page in [int(p) for p in re.findall(r"\d+", q["forventede_sider"])]:
            row = {"id": q["id"], "side": page}
            for m in methods:
                rank = _page_rank(rankings[m], page_of, page)
                row[f"rang_{m}"] = rank if rank else ""
            row[f"dense_top{TOP_K_APP}"] = " | ".join(f"p{page_of[i]} {heading_of[i]}" for i in dense[:TOP_K_APP])
            rows.append(row)
            print(f"{q['id']} p{page}: " + "  ".join(f"{m}={row[f'rang_{m}'] or '-'}" for m in methods))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"retrieval_{datetime.now():%Y%m%d_%H%M}.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        w.writeheader()
        w.writerows(rows)

    print(f"\nSaved {out}\n")
    print("method   " + "  ".join(f"top{k:<3}" for k in KS) + f"  all pages in top{TOP_K_APP}")
    for m in methods:
        found = [
            sum(1 for r in rows if r[f"rang_{m}"] and r[f"rang_{m}"] <= k) for k in KS
        ]
        complete = sum(
            all(r[f"rang_{m}"] and r[f"rang_{m}"] <= TOP_K_APP for r in rows if r["id"] == q["id"])
            for q in questions
        )
        print(f"{m:<8} " + "  ".join(f"{n:>2}/{len(rows):<3}" for n in found) + f"  {complete}/{len(questions)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
