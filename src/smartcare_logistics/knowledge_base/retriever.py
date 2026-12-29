"""
Modul Unified Knowledge Base Retriever.
Menyediakan antarmuka pencarian terpadu (Dense, BM25, Hybrid RRF),
lengkap dengan deteksi dan penanganan query ambigu serta Out-of-Domain (OOD).
"""

import time
from typing import Any, Dict, List, Optional

from .config import (
    DEFAULT_TOP_K,
    EVIDENCE_SIMILARITY_THRESHOLD,
    OOD_SIMILARITY_THRESHOLD,
)
from .embedding import EmbeddingPipeline
from .hybrid_search import HybridSearchEngine
from .lexical_search import BM25SearchEngine
from .vector_store import ChromaVectorStore


class KnowledgeBaseRetriever:
    """
    Search engine terpadu untuk Enterprise Knowledge Base SmartCare Logistics.
    Menjamin penolakan deterministik untuk query OUT_OF_DOMAIN dan NO_EVIDENCE
    agar tidak ada bukti tidak relevan yang diteruskan ke LLM.
    """

    def __init__(
        self,
        embedding_pipeline: Optional[EmbeddingPipeline] = None,
        vector_store: Optional[ChromaVectorStore] = None,
        bm25_engine: Optional[BM25SearchEngine] = None,
        hybrid_engine: Optional[HybridSearchEngine] = None,
        ood_similarity_threshold: float = OOD_SIMILARITY_THRESHOLD,
        evidence_similarity_threshold: float = EVIDENCE_SIMILARITY_THRESHOLD,
    ):
        self.embedding_pipeline = embedding_pipeline or EmbeddingPipeline()
        self.vector_store = vector_store or ChromaVectorStore()
        self.bm25_engine = bm25_engine or BM25SearchEngine()
        self.hybrid_engine = hybrid_engine or HybridSearchEngine()
        self.ood_similarity_threshold = ood_similarity_threshold
        self.evidence_similarity_threshold = max(
            ood_similarity_threshold, evidence_similarity_threshold
        )

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = DEFAULT_TOP_K,
        where_filter: Optional[Dict[str, Any]] = None,
        enable_substance_gate: bool = True,
    ) -> Dict[str, Any]:
        """
        Mengeksekusi pencarian pada basis pengetahuan dengan penolakan deterministik.

        Status yang dikembalikan:
            - "OK": Query valid dan bukti korpus mencukupi (results terisi).
            - "OUT_OF_DOMAIN": Query berada di luar domain korpus (results=[]).
            - "NO_EVIDENCE": Query terkait domain kesehatan/logistik, tetapi bukti
              yang relevan tidak cukup atau tidak ditemukan pada korpus (results=[]).
        """
        start_time = time.time()
        if mode not in ("hybrid", "dense", "bm25"):
            raise ValueError(
                f"Mode pencarian '{mode}' tidak dikenal. Pilih 'hybrid', 'dense', atau 'bm25'."
            )

        query_clean = query.strip()
        if not query_clean:
            return {
                "query": query,
                "mode": mode,
                "status": "OUT_OF_DOMAIN",
                "is_out_of_domain": True,
                "rejected": True,
                "has_sufficient_evidence": False,
                "rejection_reason": "Query kosong tidak dapat diproses.",
                "warning": "Query kosong tidak dapat diproses.",
                "top_similarity": 0.0,
                "top_distance": 1.0,
                "latency_ms": 0.0,
                "total_results": 0,
                "results": [],
            }

        # 1. Jalankan Dense Retrieval untuk mengukur kedekatan semantik terhadap korpus
        query_embedding = self.embedding_pipeline.embed_query(query_clean)
        candidate_k = max(top_k * 3, 20)
        dense_results = self.vector_store.query_similarity(
            query_embedding=query_embedding,
            top_k=candidate_k,
            where_filter=where_filter,
        )

        # Jika where_filter aktif tetapi tidak ada chunk yang cocok, cek apakah query-nya sendiri in-domain
        if where_filter is not None and not dense_results:
            unfiltered = self.vector_store.query_similarity(
                query_embedding=query_embedding,
                top_k=1,
                where_filter=None,
            )
            unfiltered_sim = unfiltered[0]["similarity"] if unfiltered else 0.0
            unfiltered_dist = unfiltered[0]["distance"] if unfiltered else 1.0
            latency_ms = (time.time() - start_time) * 1000.0
            if unfiltered_sim < self.ood_similarity_threshold:
                reason = (
                    f"Query terdeteksi di luar cakupan domain korpus logistik kesehatan "
                    f"(Cosine Similarity tertinggi: {unfiltered_sim:.4f} < ambang batas {self.ood_similarity_threshold:.4f})."
                )
                return {
                    "query": query,
                    "mode": mode,
                    "status": "OUT_OF_DOMAIN",
                    "is_out_of_domain": True,
                    "rejected": True,
                    "has_sufficient_evidence": False,
                    "rejection_reason": reason,
                    "warning": reason,
                    "top_similarity": float(unfiltered_sim),
                    "top_distance": float(unfiltered_dist),
                    "latency_ms": round(latency_ms, 2),
                    "total_results": 0,
                    "results": [],
                }
            reason = "Tidak ditemukan dokumen yang cocok dengan filter metadata yang diminta."
            return {
                "query": query,
                "mode": mode,
                "status": "NO_EVIDENCE",
                "is_out_of_domain": False,
                "rejected": True,
                "has_sufficient_evidence": False,
                "rejection_reason": reason,
                "warning": reason,
                "top_similarity": float(unfiltered_sim),
                "top_distance": float(unfiltered_dist),
                "latency_ms": round(latency_ms, 2),
                "total_results": 0,
                "results": [],
            }

        top_dense_sim = dense_results[0]["similarity"] if dense_results else 0.0
        top_dense_dist = dense_results[0]["distance"] if dense_results else 1.0

        # 2. Penolakan deterministik OUT_OF_DOMAIN (results dikosongkan)
        if top_dense_sim < self.ood_similarity_threshold:
            latency_ms = (time.time() - start_time) * 1000.0
            reason = (
                f"Query ditolak karena berada di luar cakupan domain korpus logistik kesehatan "
                f"(Cosine Similarity tertinggi: {top_dense_sim:.4f} < ambang batas OOD {self.ood_similarity_threshold:.4f})."
            )
            return {
                "query": query,
                "mode": mode,
                "status": "OUT_OF_DOMAIN",
                "is_out_of_domain": True,
                "rejected": True,
                "has_sufficient_evidence": False,
                "rejection_reason": reason,
                "warning": reason,
                "top_similarity": float(top_dense_sim),
                "top_distance": float(top_dense_dist),
                "latency_ms": round(latency_ms, 2),
                "total_results": 0,
                "results": [],
            }

        # 3. Penolakan deterministik NO_EVIDENCE jika kemiripan berada di zona lemah/near-OOD
        if top_dense_sim < self.evidence_similarity_threshold:
            latency_ms = (time.time() - start_time) * 1000.0
            reason = (
                f"Query berada di sekitar topik kesehatan, namun bukti yang relevan tidak cukup ditemukan dalam korpus "
                f"(Cosine Similarity: {top_dense_sim:.4f} < ambang batas bukti {self.evidence_similarity_threshold:.4f})."
            )
            return {
                "query": query,
                "mode": mode,
                "status": "NO_EVIDENCE",
                "is_out_of_domain": False,
                "rejected": True,
                "has_sufficient_evidence": False,
                "rejection_reason": reason,
                "warning": reason,
                "top_similarity": float(top_dense_sim),
                "top_distance": float(top_dense_dist),
                "latency_ms": round(latency_ms, 2),
                "total_results": 0,
                "results": [],
            }

        # 4. Jalankan retrieval sesuai mode yang dipilih
        final_results: List[Dict[str, Any]] = []

        if mode == "dense":
            final_results = dense_results[:top_k]
        elif mode == "bm25":
            final_results = self.bm25_engine.search(
                query_clean, top_k=top_k, where_filter=where_filter
            )
        elif mode == "hybrid":
            bm25_candidates = self.bm25_engine.search(
                query_clean, top_k=candidate_k, where_filter=where_filter
            )
            final_results = self.hybrid_engine.fuse(
                dense_results=dense_results,
                bm25_results=bm25_candidates,
                top_k=top_k,
            )

        latency_ms = (time.time() - start_time) * 1000.0

        # Jika retrieval (mis. mode bm25 tanpa kecocokan kata kunci) menghasilkan list kosong -> NO_EVIDENCE
        if not final_results:
            reason = "Tidak ada potongan dokumen dengan bukti leksikal/semantik yang cocok untuk menjawab query ini."
            return {
                "query": query,
                "mode": mode,
                "status": "NO_EVIDENCE",
                "is_out_of_domain": False,
                "rejected": True,
                "has_sufficient_evidence": False,
                "rejection_reason": reason,
                "warning": reason,
                "top_similarity": float(top_dense_sim),
                "top_distance": float(top_dense_dist),
                "latency_ms": round(latency_ms, 2),
                "total_results": 0,
                "results": [],
            }

        # 5. Gerbang kecukupan substansi & aspek gap near-OOD deterministik (Fase 3)
        if enable_substance_gate:
            from ..grounding import GroundingVerifier, VerifiedEvidence

            candidates: List[VerifiedEvidence] = []
            for idx, item in enumerate(final_results):
                meta = (
                    item.get("metadata")
                    if isinstance(item.get("metadata"), dict)
                    else {}
                )
                excerpt = str(item.get("excerpt") or item.get("text") or "").strip()
                if not excerpt:
                    continue
                candidates.append(
                    VerifiedEvidence(
                        session_id="m3_retrieval_gate",
                        chunk_id=str(item.get("chunk_id") or f"M3_C{idx}"),
                        document_id=str(
                            meta.get("document_id")
                            or item.get("document_id")
                            or "M3_DOC"
                        ),
                        document_name=str(
                            meta.get("file_name")
                            or meta.get("source")
                            or "m3_corpus.pdf"
                        ),
                        document_title=str(meta.get("title") or ""),
                        page_number=int(
                            meta.get("page_start") or meta.get("page_number") or 1
                        ),
                        excerpt=excerpt,
                    )
                )
            sufficient, suff_reason, _ = GroundingVerifier.check_evidence_sufficiency(
                query_clean,
                candidates,
            )
            if not sufficient:
                return {
                    "query": query,
                    "mode": mode,
                    "status": "NO_EVIDENCE",
                    "is_out_of_domain": False,
                    "rejected": True,
                    "has_sufficient_evidence": False,
                    "rejection_reason": suff_reason,
                    "warning": suff_reason,
                    "top_similarity": float(top_dense_sim),
                    "top_distance": float(top_dense_dist),
                    "latency_ms": round(latency_ms, 2),
                    "total_results": 0,
                    "results": [],
                }

        return {
            "query": query,
            "mode": mode,
            "status": "OK",
            "is_out_of_domain": False,
            "rejected": False,
            "has_sufficient_evidence": True,
            "rejection_reason": None,
            "warning": None,
            "top_similarity": float(top_dense_sim),
            "top_distance": float(top_dense_dist),
            "latency_ms": round(latency_ms, 2),
            "total_results": len(final_results),
            "results": final_results,
        }
