"""
Skrip Eksperimen Perbandingan Konfigurasi Chunk Size & Overlap.
Mengevaluasi 3 konfigurasi pemotongan teks:
- Konfigurasi A: 200 kata, overlap 30 kata
- Konfigurasi B: 300 kata, overlap 50 kata (Optimal/Default)
- Konfigurasi C: 400 kata, overlap 75 kata

Menyimpan perbandingan hasil implementasi terbaru (baik mode hierarkis natural maupun
mode token-safe <= 512 token) sambil mempertahankan catatan baseline M3 sebelum perbaikan.
"""

import json
import time
from typing import Any, Dict

from .chunker import RecursiveWordChunker
from .config import (
    CHUNKING_EXPERIMENTS,
    CHUNKS_DIR,
    DOCUMENTS_DIR,
    MAX_TOKEN_LENGTH,
    PASSAGE_PREFIX,
    PROCESSED_DIR,
)
from .embedding import EmbeddingPipeline
from .pdf_extractor import PDFExtractor
from .text_cleaner import TextCleaner

# Baseline M3 sebelum perbaikan cleaner/chunker (tercatat pada commit e42971a)
HISTORICAL_BASELINE_M3: Dict[str, Any] = {
    "Config_A_200_30": {
        "name": "Config_A_200_30",
        "chunk_size_words": 200,
        "overlap_words": 30,
        "total_chunks": 1025,
        "chunking_time_seconds": 0.02,
        "token_stats": {
            "avg_tokens": 230.59,
            "max_tokens": 575,
            "min_tokens": 3,
            "max_allowed": 512,
            "truncated_chunks_count": 7,
            "truncation_risk_percent": 0.68,
        },
    },
    "Config_B_300_50": {
        "name": "Config_B_300_50",
        "chunk_size_words": 300,
        "overlap_words": 50,
        "total_chunks": 747,
        "chunking_time_seconds": 0.03,
        "token_stats": {
            "avg_tokens": 305.53,
            "max_tokens": 841,
            "min_tokens": 3,
            "max_allowed": 512,
            "truncated_chunks_count": 18,
            "truncation_risk_percent": 2.41,
        },
    },
    "Config_C_400_75": {
        "name": "Config_C_400_75",
        "chunk_size_words": 400,
        "overlap_words": 75,
        "total_chunks": 639,
        "chunking_time_seconds": 0.02,
        "token_stats": {
            "avg_tokens": 347.89,
            "max_tokens": 1041,
            "min_tokens": 3,
            "max_allowed": 512,
            "truncated_chunks_count": 113,
            "truncation_risk_percent": 17.68,
        },
    },
}


def _evaluate_configs(
    cleaned_corpus: Dict[str, Any],
    embedding_pipeline: EmbeddingPipeline,
    enforce_token_limit: bool,
) -> Dict[str, Any]:
    token_counter = (
        (lambda txt: embedding_pipeline.count_tokens(f"{PASSAGE_PREFIX}{txt}"))
        if enforce_token_limit
        else None
    )
    max_tokens = MAX_TOKEN_LENGTH if enforce_token_limit else None
    results: Dict[str, Any] = {}

    for exp in CHUNKING_EXPERIMENTS:
        name = exp["name"]
        size = exp["chunk_size"]
        overlap = exp["overlap"]
        label = "token-safe <= 512" if enforce_token_limit else "hierarkis natural"
        print(
            f"\n--- Menguji {name} ({label}): Size={size} kata, Overlap={overlap} kata ---"
        )

        chunker = RecursiveWordChunker(
            chunk_size=size,
            chunk_overlap=overlap,
            max_tokens=max_tokens,
            token_counter=token_counter,
        )
        t0 = time.time()
        chunks = chunker.chunk_corpus(cleaned_corpus)
        chunking_time = time.time() - t0

        token_counts = []
        truncated_count = 0
        for c in chunks:
            tc = embedding_pipeline.count_tokens(f"{PASSAGE_PREFIX}{c['text']}")
            c["metadata"]["token_count"] = tc
            token_counts.append(tc)
            if tc > MAX_TOKEN_LENGTH:
                truncated_count += 1

        avg_tokens = sum(token_counts) / len(token_counts) if token_counts else 0
        max_tokens_found = max(token_counts) if token_counts else 0
        min_tokens_found = min(token_counts) if token_counts else 0

        exp_data = {
            "name": name,
            "chunk_size_words": size,
            "overlap_words": overlap,
            "enforce_token_limit": enforce_token_limit,
            "total_chunks": len(chunks),
            "chunking_time_seconds": round(chunking_time, 2),
            "token_stats": {
                "avg_tokens": round(avg_tokens, 2),
                "max_tokens": max_tokens_found,
                "min_tokens": min_tokens_found,
                "max_allowed": MAX_TOKEN_LENGTH,
                "truncated_chunks_count": truncated_count,
                "truncation_risk_percent": round(
                    (truncated_count / len(chunks)) * 100, 2
                )
                if chunks
                else 0.0,
            },
        }
        results[name] = exp_data
        print(
            f"Hasil {name} ({label}): Total Chunk = {len(chunks)}, "
            f"Rata-rata Token = {avg_tokens:.1f}, Max Token = {max_tokens_found}, Truncated = {truncated_count}"
        )

        # Simpan chunk eksperimen ke nama file terpisah yang sesuai pola .gitignore (chunks_*.json)
        # agar tidak menimpa indeks produksi chunks_300_50.json
        prefix = "chunks_tokensafe" if enforce_token_limit else "chunks_natural"
        with open(
            CHUNKS_DIR / f"{prefix}_{size}_{overlap}.json", "w", encoding="utf-8"
        ) as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)

    return results


def run_chunking_experiments() -> Dict[str, Any]:
    print("=== MEMULAI EKSPERIMEN PERBANDINGAN CHUNKING (POST-FIX) ===")
    extractor = PDFExtractor(DOCUMENTS_DIR)
    cleaner = TextCleaner()
    embedding_pipeline = EmbeddingPipeline()

    print("Mengekstrak dan membersihkan teks dari 10 dokumen PDF...")
    raw_corpus = extractor.extract_all_documents()
    cleaned_corpus = {}
    for doc_id, pages in raw_corpus.items():
        cleaned_pages = []
        for p in pages:
            clean_text = cleaner.clean_text(p["raw_text"])
            p_copy = dict(p)
            p_copy["clean_text"] = clean_text
            cleaned_pages.append(p_copy)
        cleaned_corpus[doc_id] = cleaned_pages

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    natural_results = _evaluate_configs(
        cleaned_corpus, embedding_pipeline, enforce_token_limit=False
    )
    token_safe_results = _evaluate_configs(
        cleaned_corpus, embedding_pipeline, enforce_token_limit=True
    )

    report = {
        "notes": (
            "Laporan membandingkan baseline M3 sebelum perbaikan (commit e42971a), "
            "hasil implementasi terbaru tanpa batas token paksa (hierarkis + dot-leader cleaner), "
            "dan hasil mode produksi token-safe (<= 512 token termasuk prefix 'passage: ')."
        ),
        "baseline_m3_pre_fix": HISTORICAL_BASELINE_M3,
        "post_fix_hierarchical_natural": natural_results,
        "post_fix_token_safe_512": token_safe_results,
    }

    output_path = CHUNKS_DIR / "chunking_experiments_report.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\nLaporan eksperimen berhasil disimpan ke: {output_path}")
    return report


if __name__ == "__main__":
    run_chunking_experiments()
