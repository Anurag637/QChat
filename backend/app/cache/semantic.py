import json
import math
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

_WORD_RE = re.compile(r"[a-z0-9]+")


def embed_text(text: str) -> Dict[str, float]:
    """
    Build a lightweight L2-normalized sparse vector from words and character trigrams
    for zero-dependency semantic similarity matching.
    """
    normalized = " ".join(_WORD_RE.findall(text.lower()))
    if not normalized:
        return {}

    counts: Counter[str] = Counter()
    words = normalized.split()
    for word in words:
        counts[f"w:{word}"] += 2.0
    padded = f" {normalized} "
    for idx in range(max(0, len(padded) - 2)):
        counts[f"g:{padded[idx:idx + 3]}"] += 1.0

    norm = math.sqrt(sum(v * v for v in counts.values()))
    if norm == 0.0:
        return {}
    return {k: v / norm for k, v in counts.items()}


def cosine_similarity(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
    """Compute cosine similarity between two L2-normalized sparse vectors."""
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    return sum(val * vec_b.get(key, 0.0) for key, val in vec_a.items())


class SemanticPromptCache:
    """
    Two-tier response cache:
      1) Exact SHA-256 lookup on normalized request parameters.
      2) Cosine-similarity semantic lookup across recent entries in the same model/params bucket.
    """

    def __init__(self, store, ttl_seconds: int = 3600, threshold: float = 0.86, max_bucket: int = 40):
        self.store = store
        self.ttl_seconds = ttl_seconds
        self.threshold = threshold
        self.max_bucket = max_bucket

    async def lookup(
        self,
        exact_key: str,
        bucket_key: str,
        prompt: str,
        semantic_enabled: bool = True,
    ) -> Optional[Tuple[dict, str, float]]:
        raw = await self.store.get(exact_key)
        if raw is not None:
            try:
                return json.loads(raw), "exact", 1.0
            except (ValueError, TypeError):
                pass

        if not semantic_enabled:
            return None

        bucket_raw = await self.store.get(bucket_key)
        if not bucket_raw:
            return None

        try:
            entries: List[dict] = json.loads(bucket_raw)
        except (ValueError, TypeError):
            return None

        query_vec = embed_text(prompt)
        if not query_vec:
            return None

        best_score = 0.0
        best_entry: Optional[dict] = None
        for entry in entries:
            sim = cosine_similarity(query_vec, entry.get("vector") or {})
            if sim > best_score:
                best_score = sim
                best_entry = entry

        if best_entry is not None and best_score >= self.threshold:
            return best_entry["payload"], "semantic", round(best_score, 4)
        return None

    async def save(
        self,
        exact_key: str,
        bucket_key: str,
        prompt: str,
        payload: dict,
        semantic_enabled: bool = True,
    ) -> None:
        await self.store.setex(exact_key, self.ttl_seconds, json.dumps(payload))
        if not semantic_enabled:
            return

        vec = embed_text(prompt)
        if not vec:
            return

        entries: List[dict] = []
        bucket_raw = await self.store.get(bucket_key)
        if bucket_raw:
            try:
                entries = json.loads(bucket_raw)
            except (ValueError, TypeError):
                entries = []

        entries = [e for e in entries if e.get("key") != exact_key]
        entries.append({"key": exact_key, "vector": vec, "payload": payload})
        if len(entries) > self.max_bucket:
            entries = entries[-self.max_bucket :]

        await self.store.setex(bucket_key, self.ttl_seconds, json.dumps(entries))
