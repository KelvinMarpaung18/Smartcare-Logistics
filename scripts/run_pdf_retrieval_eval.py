"""
Evaluasi Retrieval (Hit@1, Hit@3, MRR) untuk 15 pertanyaan uji berbasis isi PDF asli.

Skrip ini TIDAK mengubah kode pencarian, pertanyaan, maupun kunci jawaban.
Seluruh kueri dijalankan apa adanya melalui `KnowledgeBaseRetriever` (mode='hybrid', top_k=5).
Hasil lengkap disimpan ke `knowledge_base/benchmark/pdf_15q_retrieval_eval.json`.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcare_logistics.knowledge_base.config import (  # noqa: E402
    BENCHMARK_DIR,
    CHROMA_DB_DIR,
    LEXICAL_INDEX_DIR,
)
from smartcare_logistics.knowledge_base.lexical_search import (  # noqa: E402
    BM25SearchEngine,
)
from smartcare_logistics.knowledge_base.retriever import (  # noqa: E402
    KnowledgeBaseRetriever,
)
from smartcare_logistics.knowledge_base.vector_store import (  # noqa: E402
    ChromaVectorStore,
)

# 15 pertanyaan dan kunci (document_id, page_number PDF fisik) yang telah ditetapkan
# dari isi PDF asli — TIDAK diubah saat evaluasi.
EVAL_QUESTIONS: List[Dict[str, Any]] = [
    {
        "id": "Q01",
        "expected_doc": "DOC01",
        "expected_page": 15,
        "question": "Berapa masa kedaluwarsa minimal sediaan farmasi yang diterima di Puskesmas menurut Permenkes 74 Tahun 2016?",
        "pdf_note": "Hal. 15: periode pengelolaan di Puskesmas ditambah satu bulan.",
    },
    {
        "id": "Q02",
        "expected_doc": "DOC02",
        "expected_page": 3,
        "question": "Siapa yang memimpin dan menjadi penanggung jawab ruang farmasi di Puskesmas menurut perubahan Pasal 6 Permenkes 26 Tahun 2020?",
        "pdf_note": "Hal. 3: seorang Apoteker sebagai penanggung jawab.",
    },
    {
        "id": "Q03",
        "expected_doc": "DOC03",
        "expected_page": 18,
        "question": "Berapa masa kedaluwarsa minimal sediaan farmasi, alat kesehatan, dan BMHP yang diadakan di rumah sakit menurut Permenkes 72 Tahun 2016, serta apa pengecualiannya?",
        "pdf_note": "Hal. 18: minimal 2 (dua) tahun kecuali vaksin, reagensia, dan lain-lain.",
    },
    {
        "id": "Q04",
        "expected_doc": "DOC04",
        "expected_page": 14,
        "question": "Apa saja data minimal yang wajib dimuat pada kartu stok pengendalian persediaan obat di apotek?",
        "pdf_note": "Hal. 14: nama Obat, tanggal kadaluwarsa, jumlah pemasukan, jumlah pengeluaran dan sisa persediaan.",
    },
    {
        "id": "Q05",
        "expected_doc": "DOC05",
        "expected_page": 40,
        "question": "Apa syarat suplai listrik untuk fasilitas pendingin penyimpanan sediaan farmasi di Puskesmas menurut Permenkes 19 Tahun 2024?",
        "pdf_note": "Hal. 40: suplai listrik yang tidak boleh terputus.",
    },
    {
        "id": "Q06",
        "expected_doc": "DOC06",
        "expected_page": 112,
        "question": "Berapa kapasitas minimal dan rentang suhu cold room serta freeze room untuk penyimpanan vaksin?",
        "pdf_note": "Hal. 112: minimal 5.000 liter (5 m3); cold room 2°C s.d 8°C; freeze room -25°C s.d -15°C.",
    },
    {
        "id": "Q07",
        "expected_doc": "DOC06",
        "expected_page": 117,
        "question": "Mengapa ice pack tidak lagi direkomendasikan di tingkat kabupaten/kota dan Puskesmas, dan kapan penggunaannya masih diperbolehkan?",
        "pdf_note": "Hal. 117: berisiko merusak vaksin sensitif beku; boleh untuk OPV dan rotavirus pusat->provinsi/kabupaten.",
    },
    {
        "id": "Q08",
        "expected_doc": "DOC06",
        "expected_page": 137,
        "question": "Berapa lama masa simpan vaksin di tingkat Pusat, Provinsi, Kabupaten/Kota, dan PKM/Pustu berdasarkan Tabel 4.5?",
        "pdf_note": "Hal. 137 (gambar Tabel 4.5 / OCR): Pusat 6 Bulan, Provinsi 3 Bulan, Kab/Kota 2 Bulan, PKM/Pustu 1 Bulan + 1 Minggu.",
    },
    {
        "id": "Q09",
        "expected_doc": "DOC06",
        "expected_page": 139,
        "question": "Berapa lama masa pemakaian vial terbuka vaksin BCG, Campak-Rubella, dan polio tetes (bOPV) pada pelayanan statis dalam gedung?",
        "pdf_note": "Hal. 139 (Tabel 4.6): BCG 3 jam, Campak-Rubella 6 jam, bOPV 2 minggu. Hal. 138 memuat sebagian (BCG & Campak-Rubella saja).",
    },
    {
        "id": "Q10",
        "expected_doc": "DOC06",
        "expected_page": 144,
        "question": "Berapa lama batas waktu tindakan pendinginan sementara menggunakan cool pack/cold pack saat listrik padam dan tidak tersedia generator?",
        "pdf_note": "Hal. 144: hanya berlaku selama 2 x 24 jam.",
    },
    {
        "id": "Q11",
        "expected_doc": "DOC06",
        "expected_page": 145,
        "question": "Apa langkah penyelamatan vaksin jika perbaikan vaccine refrigerator atau pengadaan bahan bakar membutuhkan waktu lebih dari atau sama dengan 5 hari?",
        "pdf_note": "Hal. 145 (gambar bagan alur Gambar 4.17 / OCR): cabang Tidak, >= 5 hari.",
    },
    {
        "id": "Q12",
        "expected_doc": "DOC07",
        "expected_page": 8,
        "question": "Berapa capaian persentase kabupaten/kota yang mencapai target imunisasi rutin tahun 2024 dibanding targetnya dalam RAK Direktorat Imunisasi 2025–2029?",
        "pdf_note": "Hal. 8: 70,6% dari target 85%.",
    },
    {
        "id": "Q13",
        "expected_doc": "DOC08",
        "expected_page": 15,
        "question": "Apa saja pemeriksaan yang wajib dilakukan saat menerima kiriman produk medis di area penerimaan menurut WHO Good Storage and Distribution Practices?",
        "pdf_note": "Hal. 15 (12.10–12.12): dokumen, wadah, label, batch, expiry date, kontaminasi/kerusakan, karantina.",
    },
    {
        "id": "Q14",
        "expected_doc": "DOC09",
        "expected_page": 18,
        "question": "Apa perbedaan gross volume, shelf volume, dan net storage capacity pada peralatan rantai dingin menurut WHO Vaccine Management Handbook?",
        "pdf_note": "Hal. 18 (3.1 Figures 3-5): ketiga definisi sekaligus. Glossary hal. 9 (gross & net) dan hal. 10 (shelf) memuat definisi terpisah.",
    },
    {
        "id": "Q15",
        "expected_doc": "DOC10",
        "expected_page": 26,
        "question": "Berapa batas tinggi maksimal insulated pallet shipper untuk pengiriman vaksin melalui UNICEF, PAHO, atau badan pengadaan PBB menurut pedoman WHO?",
        "pdf_note": "Hal. 26 (2.7): should not exceed 1600mm.",
    },
]


def _extract_page(item: Dict[str, Any]) -> Optional[int]:
    meta = item.get("metadata") or {}
    val = meta.get("page_number", meta.get("page_start"))
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def main() -> None:
    if not (CHROMA_DB_DIR.exists() and (LEXICAL_INDEX_DIR / "bm25_index.pkl").exists()):
        raise SystemExit(
            "Indeks ChromaDB/BM25 lokal belum tersedia. Jalankan run_pipeline terlebih dahulu."
        )

    vs = ChromaVectorStore()
    bm25 = BM25SearchEngine()
    retriever = KnowledgeBaseRetriever()

    per_question: List[Dict[str, Any]] = []
    strict_hit1 = 0
    strict_hit3 = 0
    strict_rr_sum = 0.0

    doc_hit1 = 0
    doc_hit3 = 0
    doc_rr_sum = 0.0

    for q in EVAL_QUESTIONS:
        res = retriever.search(q["question"], mode="hybrid", top_k=5)
        results = res.get("results") or []

        strict_rank: Optional[int] = None
        doc_rank: Optional[int] = None
        top_items: List[Dict[str, Any]] = []

        for rank, item in enumerate(results, start=1):
            meta = item.get("metadata") or {}
            doc_id = str(meta.get("document_id") or "")
            page_num = _extract_page(item)
            if doc_rank is None and doc_id == q["expected_doc"]:
                doc_rank = rank
            if (
                strict_rank is None
                and doc_id == q["expected_doc"]
                and page_num == q["expected_page"]
            ):
                strict_rank = rank

            top_items.append(
                {
                    "rank": rank,
                    "chunk_id": item.get("chunk_id"),
                    "document_id": doc_id,
                    "page_number": page_num,
                    "ocr_applied": bool(meta.get("ocr_applied", False)),
                    "rrf_score": round(float(item.get("rrf_score", 0.0)), 4),
                    "dense_similarity": round(
                        float(item.get("dense_similarity", 0.0)), 4
                    ),
                    "bm25_score": round(float(item.get("bm25_score", 0.0)), 4),
                }
            )

        s_h1 = 1 if strict_rank == 1 else 0
        s_h3 = 1 if (strict_rank is not None and strict_rank <= 3) else 0
        s_rr = (1.0 / strict_rank) if strict_rank is not None else 0.0

        d_h1 = 1 if doc_rank == 1 else 0
        d_h3 = 1 if (doc_rank is not None and doc_rank <= 3) else 0
        d_rr = (1.0 / doc_rank) if doc_rank is not None else 0.0

        strict_hit1 += s_h1
        strict_hit3 += s_h3
        strict_rr_sum += s_rr
        doc_hit1 += d_h1
        doc_hit3 += d_h3
        doc_rr_sum += d_rr

        per_question.append(
            {
                "id": q["id"],
                "question": q["question"],
                "expected_doc": q["expected_doc"],
                "expected_page": q["expected_page"],
                "pdf_note": q["pdf_note"],
                "retrieval_status": res.get("status"),
                "top_similarity": round(float(res.get("top_similarity", 0.0)), 4),
                "strict_doc_page_rank": strict_rank,
                "strict_hit_at_1": bool(s_h1),
                "strict_hit_at_3": bool(s_h3),
                "strict_rr": round(s_rr, 4),
                "doc_only_rank": doc_rank,
                "doc_only_hit_at_1": bool(d_h1),
                "doc_only_hit_at_3": bool(d_h3),
                "doc_only_rr": round(d_rr, 4),
                "top_5": top_items,
            }
        )

    n = len(EVAL_QUESTIONS)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "hybrid",
        "top_k": 5,
        "corpus_chunk_count_chromadb": vs.count(),
        "corpus_chunk_count_bm25": len(bm25.chunks),
        "total_questions": n,
        "metrics_strict_doc_and_page": {
            "hit_at_1": round(strict_hit1 / n, 4),
            "hit_at_1_count": strict_hit1,
            "hit_at_3": round(strict_hit3 / n, 4),
            "hit_at_3_count": strict_hit3,
            "mrr": round(strict_rr_sum / n, 4),
        },
        "metrics_doc_only_supplementary": {
            "hit_at_1": round(doc_hit1 / n, 4),
            "hit_at_1_count": doc_hit1,
            "hit_at_3": round(doc_hit3 / n, 4),
            "hit_at_3_count": doc_hit3,
            "mrr": round(doc_rr_sum / n, 4),
        },
        "results": per_question,
    }

    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    out_path = BENCHMARK_DIR / "pdf_15q_retrieval_eval.json"
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Tersimpan: {out_path}")
    print(f"Indeks: ChromaDB={vs.count()}, BM25={len(bm25.chunks)}")
    print(
        f"STRICT (doc+page): Hit@1={strict_hit1}/{n} ({strict_hit1 / n:.4f}) | "
        f"Hit@3={strict_hit3}/{n} ({strict_hit3 / n:.4f}) | "
        f"MRR={strict_rr_sum / n:.4f}"
    )
    print(
        f"DOC-ONLY (info):   Hit@1={doc_hit1}/{n} ({doc_hit1 / n:.4f}) | "
        f"Hit@3={doc_hit3}/{n} ({doc_hit3 / n:.4f}) | "
        f"MRR={doc_rr_sum / n:.4f}"
    )
    print("\nDetail per pertanyaan:")
    for r in per_question:
        top3_str = (
            ", ".join(f"{t['document_id']}:p{t['page_number']}" for t in r["top_5"][:3])
            or "(kosong)"
        )
        print(
            f"  {r['id']} target={r['expected_doc']}:p{r['expected_page']} | "
            f"status={r['retrieval_status']} | sim={r['top_similarity']:.4f} | "
            f"strict_rank={r['strict_doc_page_rank']} (RR={r['strict_rr']:.4f}) | "
            f"top3=[{top3_str}]"
        )


if __name__ == "__main__":
    main()
