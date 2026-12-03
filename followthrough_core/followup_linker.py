"""Semantic Follow-up Linking and Conservative Update Detection for FollowThrough.

Combines:
1. Dense bi-encoder semantic similarity via sentence-transformers/all-MiniLM-L6-v2
   to rank stored candidate tasks against incoming follow-up messages.
2. Transparent rule-based update detector to catch explicit deadline revisions,
   reassignments, cancellations, and reported completions with exact evidence.
"""

import datetime
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from followthrough_core.temporal_normalizer import normalize_deadline

# Rule patterns detecting explicit deadline revisions (e.g., postponed to Friday)
DEADLINE_REVISION_PATTERNS = [
    re.compile(
        r"\b(?:push(?:ed)?(?:\s+back)?|mov(?:ed)?|postpon(?:ed)?|reschedul(?:ed)?|delay(?:ed)?|extend(?:ed)?|bump(?:ed)?)(?:\s+[\w\s,#./'-]{0,80}?)?\s+(?:to|until|for)\s+(next\s+[A-Za-z]+|[A-Z][a-z]+(?:\s+\d{1,2})?|\d{1,2}/\d{1,2}(?:/\d{2,4})?|tomorrow|today|EOD|COB)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:new\s+deadline(?:\s+is)?|due\s+date\s+is\s+now|now\s+due|extended\s+to)\s+(next\s+[A-Za-z]+|[A-Z][a-z]+(?:\s+\d{1,2})?|\d{1,2}/\d{1,2}(?:/\d{2,4})?|tomorrow|today|EOD|COB)\b",
        re.I,
    ),
]

# Rule patterns detecting task reassignment / owner changes
OWNER_REVISION_PATTERNS = [
    re.compile(r"\b(?:reassigned\s+to|handing\s+(?:this\s+)?over\s+to|giving\s+this\s+to|assigned\s+to)\s+@?([A-Z][a-z]+)\b", re.I),
    re.compile(r"\b([A-Z][a-z]+)\s+will\s+(?:take\s+over|lead|handle\s+this)\b", re.I),
    re.compile(r"\b([A-Z][a-z]+)\s+will\s+(?!be\b|not\b)[a-z]+(?:\s+[^.!?\n]{1,60})?\s+instead\b", re.I),
    re.compile(r"\b(?:instead\s+of\s+@?[A-Z][a-z]+[,]?\s+)([A-Z][a-z]+)\s+(?:will|is\s+going\s+to)\b", re.I),
    re.compile(r"\b([A-Z][a-z]+)\s+is\s+(?:now\s+)?(?:taking\s+over|handling|leading|covering)\b", re.I),
]

# Rule patterns detecting task cancellation
CANCELLATION_PATTERNS = [
    re.compile(r"\b(cancel(?:led|ed)?|calling\s+off|no\s+longer\s+needed|please\s+disregard|drop\s+this|scratch\s+this)\b", re.I),
]

# Rule patterns detecting reported completion
COMPLETION_PATTERNS = [
    re.compile(
        r"\b((?:i|we|[A-Z][a-z]+)\s+(?:have|has|'ve)\s+(?:submitted|completed|finished|sent|filed|reviewed|merged|deployed|resolved|fixed|closed|shipped|pushed|stabilized)|"
        r"(?:have|has)\s+been\s+(?:submitted|completed|finished|resolved|fixed|merged|deployed|stabilized)|"
        r"(?:task|pr|pull\s+request|issue|review|work|item)\s+(?:is|has\s+been)\s+(?:done|complete|completed|merged|resolved|fixed|closed)|"
        r"finished\s+(?:the\s+)?(?:review|investigating|preparing|updating|draft|report)|"
        r"all\s+(?:done|checks\s+green))\b",
        re.I,
    ),
]

# Conversational pleasantries explicitly excluded from completion detection
COURTESY_ONLY = re.compile(r"^(?:thanks|thank\s+you|thx|great|appreciated|looks\s+good)[\s.!,]*$", re.I)


class FollowupLinker:
    """Computes semantic similarity embeddings and manages task ranking."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        """Lazy-load the SentenceTransformer model on first usage."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def compute_similarity(self, query: str, candidate_texts: List[str]) -> np.ndarray:
        """Compute cosine similarity between query text and a list of stored candidate descriptions."""
        if not candidate_texts:
            return np.array([])
        try:
            q_emb = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
            c_embs = self.model.encode(candidate_texts, convert_to_numpy=True, normalize_embeddings=True)
            sims = np.dot(c_embs, q_emb.T).squeeze(axis=1)
            return sims
        except (ImportError, ModuleNotFoundError, Exception):
            # Graceful lexical/TF-IDF fallback when sentence_transformers is not installed
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            vec = TfidfVectorizer(stop_words="english")
            X = vec.fit_transform([query] + candidate_texts)
            sims = cosine_similarity(X[0:1], X[1:]).flatten()
            q_tokens = set(re.findall(r"\w+", query.lower())) - {"any", "updates", "on", "the", "a", "an", "is", "in", "for"}
            overlap_scores = []
            for ct in candidate_texts:
                c_tokens = set(re.findall(r"\w+", ct.lower()))
                inter = q_tokens & c_tokens
                overlap_scores.append(len(inter) / max(len(q_tokens), 1))
            combined = np.maximum(sims * 1.5, np.array(overlap_scores) * 0.9)
            return np.clip(combined, 0.0, 1.0)

    def rank_candidates(
        self,
        followup_text: str,
        saved_tasks: List[Dict[str, Any]],
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """Rank stored tasks against follow-up message using semantic similarity scores.
        
        Returns top_k candidates with similarity scores (0.0 to 1.0).
        Note: High similarity indicates semantic proximity, but is not proof of a relationship.
        """
        if not saved_tasks:
            return []

        # Include owner and thread context when available so semantic retrieval
        # matches follow-ups referencing either the action, assignee, or thread.
        descriptions = []
        for t in saved_tasks:
            parts = [t.get("action_description", "")]
            owner = (t.get("owner") or "").strip()
            if owner and owner.lower() not in ("unspecified", "unassigned"):
                parts.append(owner)
            thread = (t.get("thread_title") or "").strip()
            if thread and thread not in ("Email Thread", "Custom Message Thread"):
                parts.append(thread)
            descriptions.append(" | ".join(p for p in parts if p))
        sims = self.compute_similarity(followup_text, descriptions)

        ranked = []
        for task, score in zip(saved_tasks, sims):
            ranked.append({
                "task": task,
                "similarity_score": round(float(score), 4),
            })

        ranked.sort(key=lambda x: x["similarity_score"], reverse=True)
        return ranked[:top_k]

    @staticmethod
    def detect_updates(
        followup_text: str,
        reference_date: Optional[datetime.date] = None,
    ) -> List[Dict[str, Any]]:
        """Conservatively detect proposed updates from follow-up messages with exact evidence.

        Rejects pure courtesy messages (e.g. 'Thanks!') so they are never marked as completed.
        Returns candidate revisions for user review before database commit.
        """
        proposals: List[Dict[str, Any]] = []
        clean = followup_text.strip()
        ref_date = reference_date or datetime.date.today()

        # Reject pure courtesies
        if COURTESY_ONLY.match(clean):
            return proposals

        # 1. Deadline Revision Detection
        for pat in DEADLINE_REVISION_PATTERNS:
            m = pat.search(clean)
            if m:
                raw_val = m.group(1)
                norm_res = normalize_deadline(raw_val, anchor_date=ref_date)
                proposals.append({
                    "update_type": "deadline_revised",
                    "new_value": raw_val,
                    "new_value_normalized": norm_res["display_date"],
                    "new_value_iso": norm_res["iso_date"],
                    "evidence_text": m.group(0),
                    "confidence": "rule_detected",
                    "description": f"Proposed deadline revision to: '{norm_res['display_date']}' (from '{raw_val}')",
                })
                break

        # 2. Owner Reassignment Detection
        non_person_tokens = {"i", "we", "you", "they", "he", "she", "it", "this", "that", "someone", "team"}
        for pat in OWNER_REVISION_PATTERNS:
            m = pat.search(clean)
            if m:
                new_owner = m.group(1)
                if new_owner.lower() in non_person_tokens:
                    continue
                proposals.append({
                    "update_type": "owner_revised",
                    "new_value": new_owner,
                    "evidence_text": m.group(0),
                    "confidence": "rule_detected",
                    "description": f"Proposed owner reassignment to: '{new_owner}'",
                })
                break

        # 3. Task Cancellation Detection
        for pat in CANCELLATION_PATTERNS:
            m = pat.search(clean)
            if m:
                proposals.append({
                    "update_type": "cancelled",
                    "new_value": "cancelled",
                    "evidence_text": m.group(0),
                    "confidence": "rule_detected",
                    "description": "Proposed task cancellation",
                })
                break

        # 4. Reported Completion Detection
        for pat in COMPLETION_PATTERNS:
            m = pat.search(clean)
            if m:
                proposals.append({
                    "update_type": "completed",
                    "new_value": "completed",
                    "evidence_text": m.group(0),
                    "confidence": "rule_detected",
                    "description": "Proposed task completion",
                })
                break

        return proposals
