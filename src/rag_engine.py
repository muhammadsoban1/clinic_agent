"""
MediCare Clinic Agentic RAG Pipeline Implementation.
Conforms strictly to Section C (Q5, Q6) of Assignment 2.
"""

import os
import re
import math
from typing import List, Dict, Any, Optional, Tuple


class ClinicChunk:
    def __init__(self, chunk_id: str, doc_id: str, title: str, section: str, content: str):
        self.chunk_id = chunk_id
        self.doc_id = doc_id
        self.title = title
        self.section = section
        self.content = content
        self.vector: Dict[str, float] = {}
        self.norm: float = 0.0


class ClinicRAGPipeline:
    """Agentic RAG pipeline specialized for medical clinic operations, guidelines, and policies."""

    def __init__(
        self,
        docs_dir: str = "knowledge_base",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        weak_evidence_threshold: float = 0.18
    ):
        self.docs_dir = docs_dir
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.weak_evidence_threshold = weak_evidence_threshold

        self.documents: Dict[str, Dict[str, str]] = {}
        self.chunks: List[ClinicChunk] = []
        self.vocabulary: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}

        self.ingest_and_index()

    def ingest_documents(self) -> Dict[str, Dict[str, str]]:
        docs = {}
        if not os.path.exists(self.docs_dir):
            return docs

        for fname in sorted(os.listdir(self.docs_dir)):
            if fname.endswith(".md"):
                filepath = os.path.join(self.docs_dir, fname)
                with open(filepath, "r", encoding="utf-8") as f:
                    text = f.read()

                title_match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
                title = title_match.group(1).strip() if title_match else fname

                docs[fname] = {
                    "doc_id": fname,
                    "title": title,
                    "text": text
                }
        self.documents = docs
        return docs

    def chunk_documents(self) -> List[ClinicChunk]:
        chunks: List[ClinicChunk] = []
        chunk_counter = 0

        for doc_id, doc_data in self.documents.items():
            text = doc_data["text"]
            title = doc_data["title"]

            sections = re.split(r"(^##\s+.+$)", text, flags=re.MULTILINE)
            current_section = "Overview"

            for part in sections:
                part = part.strip()
                if not part:
                    continue
                if part.startswith("## "):
                    current_section = part.replace("## ", "").strip()
                    continue

                start = 0
                part_len = len(part)

                while start < part_len:
                    end = min(start + self.chunk_size, part_len)
                    chunk_text = part[start:end].strip()

                    if len(chunk_text) > 30:
                        chunk_counter += 1
                        chunk_id = f"{doc_id}_c{chunk_counter}"
                        chunk_obj = ClinicChunk(
                            chunk_id=chunk_id,
                            doc_id=doc_id,
                            title=title,
                            section=current_section,
                            content=chunk_text
                        )
                        chunks.append(chunk_obj)

                    if end >= part_len:
                        break
                    start += (self.chunk_size - self.chunk_overlap)

        self.chunks = chunks
        return chunks

    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        return re.findall(r"\b[a-z0-9]{2,}\b", text)

    def build_index(self):
        doc_count = len(self.chunks)
        if doc_count == 0:
            return

        doc_frequencies: Dict[str, int] = {}
        chunk_tfs: List[Dict[str, float]] = []

        for chunk in self.chunks:
            tokens = self._tokenize(chunk.content + " " + chunk.title + " " + chunk.section)
            tf_counts: Dict[str, int] = {}
            for t in tokens:
                tf_counts[t] = tf_counts.get(t, 0) + 1

            tf_weights: Dict[str, float] = {}
            for t, count in tf_counts.items():
                tf_weights[t] = 1.0 + math.log(count)
                doc_frequencies[t] = doc_frequencies.get(t, 0) + 1

            chunk_tfs.append(tf_weights)

        self.idf = {}
        for term, df in doc_frequencies.items():
            self.idf[term] = math.log(1.0 + (doc_count / df))

        for idx, chunk in enumerate(self.chunks):
            tf_weights = chunk_tfs[idx]
            vector: Dict[str, float] = {}
            norm_sq = 0.0

            for term, tf in tf_weights.items():
                tfidf = tf * self.idf[term]
                vector[term] = tfidf
                norm_sq += tfidf * tfidf

            chunk.vector = vector
            chunk.norm = math.sqrt(norm_sq) if norm_sq > 0 else 1.0

    def ingest_and_index(self):
        self.ingest_documents()
        self.chunk_documents()
        self.build_index()

    def _vectorize_query(self, query: str) -> Tuple[Dict[str, float], float]:
        tokens = self._tokenize(query)
        tf_counts: Dict[str, int] = {}
        for t in tokens:
            tf_counts[t] = tf_counts.get(t, 0) + 1

        vector: Dict[str, float] = {}
        norm_sq = 0.0
        for t, count in tf_counts.items():
            if t in self.idf:
                tf = 1.0 + math.log(count)
                tfidf = tf * self.idf[t]
                vector[t] = tfidf
                norm_sq += tfidf * tfidf

        norm = math.sqrt(norm_sq) if norm_sq > 0 else 1.0
        return vector, norm

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        q_vec, q_norm = self._vectorize_query(query)
        if not q_vec:
            return []

        scored_chunks = []
        for chunk in self.chunks:
            dot_product = 0.0
            for term, q_val in q_vec.items():
                if term in chunk.vector:
                    dot_product += q_val * chunk.vector[term]

            score = dot_product / (q_norm * chunk.norm)
            if score > 0.02:
                scored_chunks.append({
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "title": chunk.title,
                    "section": chunk.section,
                    "score": float(score),
                    "content": chunk.content
                })

        scored_chunks.sort(key=lambda x: x["score"], reverse=True)
        return scored_chunks[:top_k]

    def _rewrite_query(self, query: str, round_num: int) -> str:
        lower = query.lower()
        if round_num == 2:
            expansions = [
                (r"\bfasting\b", "fasting blood glucose lipid sugar preparation hours water"),
                (r"\bultrasound\b", "pelvic ultrasound water intake bladder full distended"),
                (r"\bmri\b", "mri metal screening pacemaker contrast creatinine"),
                (r"\bcancel\b", "appointment cancellation notice hours fee penalty refund"),
                (r"\bco-pay\b", "insurance co-pay consultation tariff coverage sehat efu"),
                (r"\btelemedicine\b", "telehealth video consultation prescription controlled substances")
            ]
            rewritten = lower
            for pattern, replacement in expansions:
                rewritten = re.sub(pattern, replacement, rewritten)
            rewritten = re.sub(r"\b(please|tell|me|about|what|is|the|are|how|do)\b", "", rewritten)
            return re.sub(r"\s+", " ", rewritten).strip()

        elif round_num == 3:
            keywords = []
            if "fasting" in lower or "sugar" in lower or "blood" in lower:
                keywords.extend(["fasting", "blood", "test", "preparation", "water"])
            if "ultrasound" in lower or "scan" in lower:
                keywords.extend(["ultrasound", "bladder", "preparation", "water"])
            if "insurance" in lower or "bill" in lower:
                keywords.extend(["billing", "tariff", "insurance", "co-pay", "coverage"])
            if "cancel" in lower or "reschedule" in lower:
                keywords.extend(["cancellation", "appointment", "notice", "hours"])
            if keywords:
                return " ".join(list(set(keywords)))
            return lower

        return query

    def agentic_retrieve(
        self,
        query: str,
        top_k: int = 3,
        max_rounds: int = 3
    ) -> Dict[str, Any]:
        history = []
        current_query = query
        final_results = []
        found = False

        for round_idx in range(1, max_rounds + 1):
            results = self.retrieve(current_query, top_k=top_k)
            top_score = results[0]["score"] if results else 0.0

            round_record = {
                "round": round_idx,
                "queried_string": current_query,
                "top_score": round(top_score, 4),
                "hits_returned": len(results),
                "verdict": "STRONG_EVIDENCE" if top_score >= self.weak_evidence_threshold else "WEAK_EVIDENCE"
            }
            history.append(round_record)

            if top_score >= self.weak_evidence_threshold:
                final_results = results
                found = True
                break

            if round_idx < max_rounds:
                current_query = self._rewrite_query(query, round_idx + 1)
            else:
                final_results = results if top_score > 0.08 else []
                found = len(final_results) > 0 and top_score >= 0.12

        return {
            "initial_query": query,
            "rounds_executed": len(history),
            "retrieval_history": history,
            "evidence_found": found,
            "results": final_results if found else [],
            "citations": [
                {
                    "doc_id": r["doc_id"],
                    "title": r["title"],
                    "section": r["section"],
                    "score": round(r["score"], 4)
                }
                for r in (final_results if found else [])
            ],
            "fallback_status": "FOUND" if found else "NOT_FOUND"
        }
