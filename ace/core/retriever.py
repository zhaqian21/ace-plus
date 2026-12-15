"""
Scoped Top-K + Q-value Playbook Retriever for ACE-Plus.

Combines:
1. Stage 1 (Semantic Retrieval): Embeds playbook bullets locally using
   sentence-transformers and retrieves top candidate_k bullets for the current query.
2. Stage 2 (Utility / Q-value Reranking): Reranks candidates using bounded
   empirical utility q = (helpful - harmful) / (helpful + harmful + 1.0)
   to suppress harmful bullets without discarding unverified (0/0) long-tail rules.
"""

import hashlib
import re
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np

BULLET_RE = re.compile(
    r"^\s*\[([^\]]+)\]\s+helpful=(\d+)\s+harmful=(\d+)\s*::\s*(.*)$"
)


class PlaybookRetriever:
    """Thread-safe local embedding + Q-value retriever over ACE playbooks."""

    def __init__(
        self,
        top_k: int = 10,
        candidate_k: Optional[int] = None,
        mode: str = "hybrid",
        q_weight: float = 0.15,
        min_similarity: float = 0.0,
        sim_margin: float = 0.12,
        min_k: int = 0,
        pinned_sections: Optional[List[str]] = None,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        if mode not in ("semantic", "hybrid", "adaptive"):
            raise ValueError(f"Unsupported retrieval mode: {mode}")
        self.top_k = top_k
        self.candidate_k = candidate_k if candidate_k is not None else max(top_k * 2, top_k)
        self.mode = mode
        self.q_weight = q_weight
        self.min_similarity = min_similarity
        self.sim_margin = sim_margin
        self.min_k = min_k
        self.pinned_sections = {s.strip().upper() for s in (pinned_sections or [])}
        self.model_name = model_name

        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device="cpu")
        self._lock = threading.Lock()
        self._cache_key: Optional[str] = None
        self._cached_bullets: List[Dict] = []
        self._cached_embeddings: Optional[np.ndarray] = None

    @staticmethod
    def parse_playbook(playbook: str) -> List[Dict]:
        """Parse playbook text into structured bullet entries preserving section order."""
        bullets: List[Dict] = []
        current_section = "## OTHERS"
        for raw_line in playbook.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("##"):
                current_section = line
                continue
            m = BULLET_RE.match(line)
            if m:
                bullets.append(
                    {
                        "section": current_section,
                        "bullet_id": m.group(1),
                        "helpful": int(m.group(2)),
                        "harmful": int(m.group(3)),
                        "content": m.group(4).strip(),
                        "raw_line": line,
                    }
                )
        return bullets

    def _ensure_index(self, playbook: str) -> Tuple[List[Dict], Optional[np.ndarray]]:
        key = hashlib.md5(playbook.encode("utf-8")).hexdigest()
        with self._lock:
            if self._cache_key == key:
                return self._cached_bullets, self._cached_embeddings
            bullets = self.parse_playbook(playbook)
            if not bullets:
                self._cache_key = key
                self._cached_bullets = []
                self._cached_embeddings = None
                return [], None
            texts = [b["content"] for b in bullets]
            embs = self._model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            self._cache_key = key
            self._cached_bullets = bullets
            self._cached_embeddings = np.asarray(embs, dtype=np.float32)
            return self._cached_bullets, self._cached_embeddings

    def retrieve(self, playbook: str, question: str, context: str = "") -> str:
        """Return a filtered playbook string containing up to top_k bullets."""
        if not playbook or not playbook.strip():
            return playbook

        bullets, embs = self._ensure_index(playbook)
        if not bullets or embs is None:
            return playbook
        if self.mode != "adaptive" and len(bullets) <= self.top_k:
            return playbook

        # Prefer context (e.g. actual financial sentence in FiNER) to avoid
        # long boilerplate tag lists drowning out query semantics.
        query_text = context.strip() if context and context.strip() else question.strip()
        with self._lock:
            q_emb = self._model.encode(
                [query_text],
                normalize_embeddings=True,
                show_progress_bar=False,
            )[0]
        q_emb = np.asarray(q_emb, dtype=np.float32)
        sims = embs @ q_emb  # cosine similarity since normalized

        pinned_indices: List[int] = []
        pool_indices: List[int] = []
        for i, b in enumerate(bullets):
            sec_norm = b["section"].lstrip("#").strip().upper()
            if self.pinned_sections and sec_norm in self.pinned_sections:
                pinned_indices.append(i)
            else:
                pool_indices.append(i)

        if self.mode == "adaptive":
            if not pool_indices:
                selected_indices = pinned_indices
            else:
                pool_sims = np.array([sims[i] for i in pool_indices], dtype=np.float32)
                s_max = float(pool_sims.max())
                dyn_thresh = max(self.min_similarity, s_max - self.sim_margin)
                order = np.argsort(-pool_sims)[: min(self.candidate_k, len(pool_indices))]
                scored = []
                fallback = []
                for pos in order:
                    idx = pool_indices[int(pos)]
                    sim = float(pool_sims[int(pos)])
                    if sim < self.min_similarity:
                        continue
                    b = bullets[idx]
                    h, hm = b["helpful"], b["harmful"]
                    q_val = (h - hm) / (h + hm + 1.0)
                    score = sim + self.q_weight * q_val
                    if sim >= dyn_thresh:
                        scored.append((score, idx))
                    else:
                        fallback.append((score, idx))
                scored.sort(key=lambda x: -x[0])
                if len(scored) < self.min_k and fallback:
                    fallback.sort(key=lambda x: -x[0])
                    scored.extend(fallback[: self.min_k - len(scored)])
                selected_indices = pinned_indices + [idx for _, idx in scored[: self.top_k]]
        else:
            # Stage 1: Semantic candidate pool
            cand_n = min(self.candidate_k if self.mode == "hybrid" else self.top_k, len(bullets))
            top_cand_idx = np.argsort(-sims)[:cand_n]

            scored = []
            for idx in top_cand_idx:
                sim = float(sims[idx])
                if sim < self.min_similarity:
                    continue
                b = bullets[idx]
                if self.mode == "hybrid":
                    h, hm = b["helpful"], b["harmful"]
                    q_val = (h - hm) / (h + hm + 1.0)
                    score = sim + self.q_weight * q_val
                else:
                    score = sim
                scored.append((score, idx))

            scored.sort(key=lambda x: -x[0])
            selected_indices = [idx for _, idx in scored[: self.top_k]]
        if not selected_indices:
            return "(No relevant playbook strategies found for this query.)"

        # Group selected bullets by original section
        by_section: Dict[str, List[str]] = {}
        for idx in selected_indices:
            b = bullets[idx]
            by_section.setdefault(b["section"], []).append(b["raw_line"])

        parts = []
        for sec, lines in by_section.items():
            parts.append(sec)
            parts.extend(lines)
        return "\n".join(parts)
