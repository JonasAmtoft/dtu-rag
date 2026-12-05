import os

def _env_int(name: str, default: int) -> int:
    """Integer environment variable; unset or blank gives the default."""
    v = os.getenv(name)
    return int(v) if v is not None and v.strip() != "" else default

def _env_float(name: str, default: float) -> float:
    """Float environment variable; unset or blank gives the default."""
    v = os.getenv(name)
    return float(v) if v is not None and v.strip() != "" else default

def _env_str(name: str, default: str) -> str:
    """String environment variable; unset or blank gives the default."""
    v = os.getenv(name)
    return v if v is not None and v.strip() != "" else default


TOP_K_DEFAULT = _env_int("RAG_TOP_K_DEFAULT", 10)
# Above the chunker's 4000, so a source reaches the model whole
MAX_CHARS_PER_CHUNK = _env_int("RAG_MAX_CHARS_PER_CHUNK", 4500)
# Also return the chunk that follows each hit in the same source (lead-in -> theorem -> proof)
NEIGHBOUR_CHUNKS = _env_int("RAG_NEIGHBOUR_CHUNKS", 1) == 1
# Fetch RERANK_CANDIDATES chunks and let a small model keep the top_k most useful
RERANK = _env_int("RAG_RERANK", 1) == 1
RERANK_CANDIDATES = _env_int("RAG_RERANK_CANDIDATES", 32)

# Coverage heuristic: shortest best chunk that still counts as full coverage
MIN_BEST_CHUNK_CHARS_FOR_FULL = _env_int("RAG_MIN_BEST_CHUNK_CHARS_FOR_FULL", 120)

# Pass 1 (notes) generation controls
NOTES_TEMPERATURE = _env_float("RAG_NOTES_TEMPERATURE", 0.2)
NOTES_MAX_TOKENS = _env_int("RAG_NOTES_MAX_TOKENS", 8000)

# Pass 2 (extra) generation controls
EXTRA_TEMPERATURE = _env_float("RAG_EXTRA_TEMPERATURE", 0.5)
EXTRA_MAX_TOKENS = _env_int("RAG_EXTRA_MAX_TOKENS", 1800)

# Defaults when the client does not specify
EXTRA_MODE_DEFAULT = _env_str("RAG_EXTRA_MODE_DEFAULT", "auto")  # auto|always|never
INCLUDE_EXTRA_DEFAULT = _env_int("RAG_INCLUDE_EXTRA_DEFAULT", 1) == 1
