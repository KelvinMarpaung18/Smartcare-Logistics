"""
Unit Tests untuk Milestone 3 — Vector Knowledge Base & Search SmartCare Logistics.
Memverifikasi ekstraksi dokumen, pembersihan teks, chunking word-aware,
pembuatan embedding 768 dimensi, ChromaDB vector store, BM25, Hybrid RRF,
serta deteksi dan penolakan query Out-of-Domain (OOD).
"""

import json

import pytest

from smartcare_logistics.knowledge_base.chunker import RecursiveWordChunker
from smartcare_logistics.knowledge_base.config import (
    CHROMA_DB_DIR,
    CHUNKS_DIR,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    EVIDENCE_SIMILARITY_THRESHOLD,
    LEXICAL_INDEX_DIR,
    MAX_TOKEN_LENGTH,
    OOD_SIMILARITY_THRESHOLD,
)
from smartcare_logistics.knowledge_base.document_metadata import (
    OFFICIAL_DOCUMENTS_REGISTRY,
    get_document_metadata,
)
from smartcare_logistics.knowledge_base.hybrid_search import HybridSearchEngine
from smartcare_logistics.knowledge_base.lexical_search import BM25SearchEngine
from smartcare_logistics.knowledge_base.retriever import KnowledgeBaseRetriever
from smartcare_logistics.knowledge_base.text_cleaner import TextCleaner
from smartcare_logistics.knowledge_base.vector_store import ChromaVectorStore


def test_official_documents_registry_completeness():
    """Memastikan seluruh 10 dokumen resmi terdaftar dengan atribut wajib."""
    assert len(OFFICIAL_DOCUMENTS_REGISTRY) == 10
    required_keys = [
        "document_id",
        "file_name",
        "title",
        "publisher",
        "publication_year",
        "document_type",
        "category",
    ]
    for doc_id, meta in OFFICIAL_DOCUMENTS_REGISTRY.items():
        for k in required_keys:
            assert k in meta, f"Metadata key '{k}' hilang pada {doc_id}"


def test_doc02_relation_to_doc01():
    """Memastikan DOC02 (Permenkes 26/2020) terhubung secara eksplisit ke DOC01."""
    doc02 = get_document_metadata("DOC02")
    assert doc02 is not None
    assert "DOC01_Permenkes_74_2016.pdf" in doc02.get("related_documents", [])


def test_doc07_category_policy():
    """Memastikan DOC07 dikategorikan sebagai Policy and Regulation / Kebijakan, bukan SOP teknis."""
    doc07 = get_document_metadata("DOC07")
    assert doc07 is not None
    assert "Policy" in doc07["category"]


def test_doc06_page_filter():
    """Memastikan DOC06 memfilter Modul 4 pada halaman PDF 108–150."""
    doc06 = get_document_metadata("DOC06")
    assert doc06 is not None
    assert doc06.get("page_filter") == (108, 150)


def test_text_cleaner_temperature_preservation():
    """Memastikan text cleaner mempertahankan rentang suhu cold chain dan perbaikan hyphen."""
    cleaner = TextCleaner()
    raw = "Penyim-\npanan vaksin pada suhu 2°C s/d 8°C harus ter-\njaga."
    cleaned = cleaner.clean_text(raw)
    assert "Penyimpanan" in cleaned
    assert "terjaga" in cleaned
    assert "2°C" in cleaned
    assert "8°C" in cleaned


def test_recursive_chunker_basic():
    """Memverifikasi pembagian teks berbasis kata dan overlap terukur."""
    chunker = RecursiveWordChunker(chunk_size=50, chunk_overlap=10)
    # Buat teks dengan 120 kata
    words = [f"kata{i}" for i in range(120)]
    sample_text = " ".join(words)
    page_data = {
        "doc_id": "TEST_DOC",
        "page_number": 1,
        "clean_text": sample_text,
        "metadata": {"title": "Test Title", "document_id": "TEST_DOC"},
    }
    chunks = chunker.chunk_page(page_data)
    assert len(chunks) > 1
    for c in chunks:
        assert c["word_count"] <= 50
        assert "page_start" in c["metadata"]
        assert (
            c["metadata"].get("document_id") == "TEST_DOC"
            or c["metadata"].get("title") == "Test Title"
        )


def test_hybrid_search_rrf_ranking():
    """Memverifikasi algoritma Reciprocal Rank Fusion menggabungkan dense dan leksikal."""
    hybrid = HybridSearchEngine(rrf_k=60, weight_dense=0.6, weight_bm25=0.4)

    dense_results = [
        {
            "chunk_id": "C1",
            "text": "Cold chain vaksin Puskesmas",
            "similarity": 0.88,
            "distance": 0.12,
            "metadata": {},
        },
        {
            "chunk_id": "C2",
            "text": "Distribusi farmasi Rumah Sakit",
            "similarity": 0.82,
            "distance": 0.18,
            "metadata": {},
        },
    ]
    bm25_results = [
        {
            "chunk_id": "C2",
            "text": "Distribusi farmasi Rumah Sakit",
            "bm25_score": 12.5,
            "metadata": {},
        },
        {
            "chunk_id": "C3",
            "text": "Pengelolaan logistik Balige",
            "bm25_score": 8.0,
            "metadata": {},
        },
    ]

    fused = hybrid.fuse(dense_results, bm25_results, top_k=3)
    assert len(fused) <= 3
    # C2 ada di kedua retriever, sehingga memiliki skor RRF yang solid
    cids = [item["chunk_id"] for item in fused]
    assert "C1" in cids
    assert "C2" in cids
    for item in fused:
        assert "rrf_score" in item
        assert 0.0 <= item["rrf_score"] <= 1.0


def test_bm25_tokenizer_and_search(tmp_path):
    """Memverifikasi pembuatan indeks leksikal BM25 dan pencarian kata kunci."""
    bm25 = BM25SearchEngine(index_dir=tmp_path)
    sample_chunks = [
        {
            "chunk_id": "C_VAKSIN",
            "text": "Suhu vaksin campak disimpan pada 2°C sampai 8°C di Puskesmas Balige.",
            "metadata": {},
        },
        {
            "chunk_id": "C_RS",
            "text": "Penerimaan sediaan farmasi di RSUD Porsea harus diverifikasi apoteker.",
            "metadata": {},
        },
        {
            "chunk_id": "C_TOBA",
            "text": "Distribusi logistik ambulans mencakup wilayah Toba dan Balige.",
            "metadata": {},
        },
        {
            "chunk_id": "C_DOK",
            "text": "Peraturan kefarmasian mengatur standar mutu fasilitas kesehatan.",
            "metadata": {},
        },
    ]
    bm25.build_index(sample_chunks)
    res = bm25.search("campak", top_k=1)
    assert len(res) == 1
    assert res[0]["chunk_id"] == "C_VAKSIN"


def test_ood_threshold_logic():
    """Memverifikasi logika ambang batas cosine similarity untuk menolak query out-of-domain."""
    assert OOD_SIMILARITY_THRESHOLD == 0.80
    assert EVIDENCE_SIMILARITY_THRESHOLD >= OOD_SIMILARITY_THRESHOLD
    sim_ood = 0.75
    assert sim_ood < OOD_SIMILARITY_THRESHOLD  # OOD harus tertolak
    sim_in_domain = 0.86
    assert sim_in_domain >= EVIDENCE_SIMILARITY_THRESHOLD  # In-domain diterima


def test_text_cleaner_dot_leaders_and_temperature():
    """Memastikan dot-leader daftar isi diringkas tanpa merusak rentang suhu cold chain."""
    cleaner = TextCleaner()
    raw = "Daftar Isi ................................................ 12\nSuhu 2°C s/d 8°C."
    cleaned = cleaner.clean_text(raw)
    assert "........" not in cleaned
    assert "2°C" in cleaned
    assert "8°C" in cleaned


def test_recursive_chunker_no_lost_trailing_words():
    """Memastikan tidak ada kata di bagian akhir halaman yang terbuang saat chunking."""
    chunker = RecursiveWordChunker(chunk_size=50, chunk_overlap=10)
    words = [f"kata{i}" for i in range(105)]
    page_data = {
        "doc_id": "DOC_TRAIL",
        "page_number": 7,
        "clean_text": " ".join(words),
        "metadata": {"document_id": "DOC_TRAIL", "file_name": "trail.pdf"},
    }
    chunks = chunker.chunk_page(page_data)
    combined_words = set(" ".join(c["text"] for c in chunks).split())
    assert "kata0" in combined_words
    assert "kata104" in combined_words
    assert len(combined_words) == 105
    for idx, c in enumerate(chunks, start=1):
        assert c["metadata"]["page_start"] == 7
        assert c["metadata"]["page_end"] == 7
        assert c["metadata"]["chunk_index"] == idx
        assert c["metadata"]["total_page_chunks"] == len(chunks)


def test_recursive_chunker_token_limit():
    """Memastikan token_counter dan max_tokens mencegah chunk melebihi batas token."""
    chunker = RecursiveWordChunker(
        chunk_size=100,
        chunk_overlap=10,
        max_tokens=30,
        token_counter=lambda txt: len(txt.split()) * 3,
    )
    words = [f"token{i}" for i in range(40)]
    page_data = {
        "doc_id": "DOC_TOK",
        "page_number": 2,
        "clean_text": " ".join(words),
        "metadata": {"document_id": "DOC_TOK"},
    }
    chunks = chunker.chunk_page(page_data)
    assert len(chunks) >= 4
    for c in chunks:
        assert len(c["text"].split()) * 3 <= 30


def test_bm25_excludes_zero_score_and_supports_filter(tmp_path):
    """Memastikan BM25 tidak mengembalikan hasil berskor 0.0 dan mendukung where_filter."""
    bm25 = BM25SearchEngine(index_dir=tmp_path)
    sample_chunks = [
        {
            "chunk_id": "C1",
            "text": "Vaksin campak disimpan pada suhu dingin.",
            "metadata": {"document_id": "DOC06"},
        },
        {
            "chunk_id": "C2",
            "text": "Distribusi sediaan farmasi rumah sakit.",
            "metadata": {"document_id": "DOC03"},
        },
        {
            "chunk_id": "C3",
            "text": "Suhu penyimpanan vaksin polio di puskesmas.",
            "metadata": {"document_id": "DOC01"},
        },
    ]
    bm25.build_index(sample_chunks)

    # Kata tidak ada sama sekali -> harus [] (bukan dokumen berskor 0.0)
    assert bm25.search("rendangpadang", top_k=5) == []

    # Filter metadata hanya ke DOC01
    filtered = bm25.search("vaksin", top_k=5, where_filter={"document_id": "DOC01"})
    assert len(filtered) == 1
    assert filtered[0]["chunk_id"] == "C3"


def test_retriever_ood_vs_no_evidence_deterministic(tmp_path):
    """Menguji pemisahan deterministik OUT_OF_DOMAIN, NO_EVIDENCE, dan OK dengan results=[]."""

    class FakeEmbedder:
        def embed_query(self, q):
            return [0.1, 0.2]

    class FakeVectorStore:
        def __init__(self, sim):
            self.sim = sim

        def query_similarity(self, query_embedding, top_k=5, where_filter=None):
            if where_filter == {"document_id": "EMPTY"}:
                return []
            return [
                {
                    "chunk_id": "DOC06_P110_C001",
                    "text": "Suhu penyimpanan vaksin 2°C - 8°C.",
                    "metadata": {
                        "document_id": "DOC06",
                        "file_name": "DOC06.pdf",
                        "page_start": 110,
                    },
                    "distance": 1.0 - self.sim,
                    "similarity": self.sim,
                }
            ]

    bm25 = BM25SearchEngine(index_dir=tmp_path)
    bm25.build_index(
        [
            {
                "chunk_id": "DOC06_P110_C001",
                "text": "Suhu penyimpanan vaksin 2°C - 8°C.",
                "metadata": {"document_id": "DOC06"},
            },
        ]
    )

    # 1. OUT_OF_DOMAIN (sim < 0.80) -> results harus []
    r_ood = KnowledgeBaseRetriever(
        embedding_pipeline=FakeEmbedder(),
        vector_store=FakeVectorStore(0.75),
        bm25_engine=bm25,
    )
    res_ood = r_ood.search("resep rendang", mode="hybrid")
    assert res_ood["status"] == "OUT_OF_DOMAIN"
    assert res_ood["is_out_of_domain"] is True
    assert res_ood["rejected"] is True
    assert res_ood["has_sufficient_evidence"] is False
    assert res_ood["results"] == []

    # 2. NO_EVIDENCE (0.80 <= sim < 0.84) -> results harus []
    r_no_ev = KnowledgeBaseRetriever(
        embedding_pipeline=FakeEmbedder(),
        vector_store=FakeVectorStore(0.83),
        bm25_engine=bm25,
    )
    res_no_ev = r_no_ev.search("dosis parasetamol anak di puskesmas", mode="hybrid")
    assert res_no_ev["status"] == "NO_EVIDENCE"
    assert res_no_ev["is_out_of_domain"] is False
    assert res_no_ev["rejected"] is True
    assert res_no_ev["has_sufficient_evidence"] is False
    assert res_no_ev["results"] == []

    # 3. NO_EVIDENCE saat mode bm25 tidak menemukan kecocokan kata kunci -> results=[]
    r_ok_dense = KnowledgeBaseRetriever(
        embedding_pipeline=FakeEmbedder(),
        vector_store=FakeVectorStore(0.88),
        bm25_engine=bm25,
    )
    res_bm25_empty = r_ok_dense.search("istilahuniktanpakecocokan", mode="bm25")
    assert res_bm25_empty["status"] == "NO_EVIDENCE"
    assert res_bm25_empty["rejected"] is True
    assert res_bm25_empty["results"] == []

    # 4. OK (sim >= 0.84 dan hasil ada)
    res_ok = r_ok_dense.search("suhu vaksin", mode="hybrid")
    assert res_ok["status"] == "OK"
    assert res_ok["rejected"] is False
    assert res_ok["has_sufficient_evidence"] is True
    assert len(res_ok["results"]) == 1


@pytest.fixture(scope="module")
def real_retriever():
    """Memuat KnowledgeBaseRetriever nyata dari persistent ChromaDB & BM25."""
    if not (CHROMA_DB_DIR.exists() and (LEXICAL_INDEX_DIR / "bm25_index.pkl").exists()):
        pytest.skip("Indeks ChromaDB/BM25 lokal belum dibangun.")
    return KnowledgeBaseRetriever()


def test_e2e_persistent_storage_and_token_safety():
    """Memastikan persistent ChromaDB & BM25 dimuat ulang dari disk dan semua chunk <= 512 token."""
    if not (CHROMA_DB_DIR.exists() and (LEXICAL_INDEX_DIR / "bm25_index.pkl").exists()):
        pytest.skip("Indeks ChromaDB/BM25 lokal belum dibangun.")

    vs = ChromaVectorStore()
    bm25 = BM25SearchEngine()
    assert vs.count() >= 700
    assert len(bm25.chunks) == vs.count()

    chunks_file = (
        CHUNKS_DIR / f"chunks_{DEFAULT_CHUNK_SIZE}_{DEFAULT_CHUNK_OVERLAP}.json"
    )
    assert chunks_file.exists()
    chunks = json.loads(chunks_file.read_text(encoding="utf-8"))
    assert len(chunks) == vs.count()
    oversized = [
        c["chunk_id"]
        for c in chunks
        if c["metadata"].get("token_count", 0) > MAX_TOKEN_LENGTH
    ]
    assert oversized == [], (
        f"Terdapat chunk melebihi batas {MAX_TOKEN_LENGTH} token: {oversized}"
    )


def test_e2e_relevant_query_returns_expected_docs(real_retriever):
    """E2E: Kueri relevan istilah asli menghasilkan dokumen target beserta sitasi halaman."""
    res_q01 = real_retriever.search(
        "Berapa standar suhu penyimpanan cold chain vaksin sensitif beku di Puskesmas dan cold box?",
        mode="hybrid",
        top_k=5,
    )
    assert res_q01["status"] == "OK"
    assert res_q01["rejected"] is False
    assert res_q01["has_sufficient_evidence"] is True
    assert len(res_q01["results"]) == 5
    doc_ids = {r["metadata"]["document_id"] for r in res_q01["results"]}
    assert "DOC06" in doc_ids
    for r in res_q01["results"]:
        assert r["metadata"].get("file_name")
        assert r["metadata"].get("page_start", 0) >= 1

    res_q03 = real_retriever.search(
        "Apa saja perubahan regulasi standar pelayanan kefarmasian di Puskesmas menurut Permenkes 26 Tahun 2020?",
        mode="hybrid",
        top_k=5,
    )
    assert res_q03["status"] == "OK"
    assert "DOC02" in {r["metadata"]["document_id"] for r in res_q03["results"]}


def test_e2e_synonym_query_finds_target_docs(real_retriever):
    """E2E: Kueri sinonim tetap menemukan dokumen target yang sesuai."""
    res_syn1 = real_retriever.search(
        "Berapa rentang temperatur ideal lemari es penyimpanan imunisasi yang rentan pembekuan pada fasilitas kesehatan tingkat pertama?",
        mode="hybrid",
        top_k=5,
    )
    assert res_syn1["status"] == "OK"
    assert "DOC06" in {r["metadata"]["document_id"] for r in res_syn1["results"]}

    res_syn2 = real_retriever.search(
        "Bagaimana aturan penyiapan kantong pendingin dan pengepakan kotak insulasi termal sebelum pengiriman imunisasi?",
        mode="hybrid",
        top_k=5,
    )
    assert res_syn2["status"] == "OK"
    assert "DOC06" in {r["metadata"]["document_id"] for r in res_syn2["results"]}


@pytest.mark.parametrize(
    "ood_query",
    [
        "Bagaimana resep bumbu memasak ikan mas arsik khas Balige Danau Toba?",
        "Siapa pencetak gol terbanyak pada Piala Dunia FIFA tahun 2022?",
        "Bagaimana cara membuat REST API menggunakan FastAPI dan Docker di Python?",
        "Berapa tarif penyeberangan kapal feri dari Ajibata ke Ambarita di Danau Toba?",
    ],
)
def test_e2e_ood_queries_return_empty_results(real_retriever, ood_query):
    """E2E: Kueri OOD benar-benar ditolak dengan status OUT_OF_DOMAIN dan results=[]."""
    for mode in ("hybrid", "dense", "bm25"):
        res = real_retriever.search(ood_query, mode=mode, top_k=5)
        assert res["status"] == "OUT_OF_DOMAIN"
        assert res["is_out_of_domain"] is True
        assert res["rejected"] is True
        assert res["has_sufficient_evidence"] is False
        assert res["results"] == []
        assert res["total_results"] == 0


@pytest.mark.parametrize(
    "insufficient_query",
    [
        "Bagaimana standar penyimpanannya?",
        "Bagaimana aturan prosedurnya untuk fasilitas tersebut?",
        "Berapa dosis parasetamol yang aman untuk anak usia 5 tahun yang mengalami demam tinggi?",
        "Bagaimana cara mendiagnosis penyakit demam berdarah dengue pada pasien IGD di RSUD Porsea?",
        "Kapan jadwal praktik dokter spesialis penyakit dalam di RSUD dr. Hadrianus Sinaga Pangururan?",
    ],
)
def test_e2e_no_evidence_queries_not_treated_as_valid(
    real_retriever, insufficient_query
):
    """E2E: Kueri ambigu/near-OOD tanpa bukti cukup ditolak dengan status NO_EVIDENCE dan results=[]."""
    res = real_retriever.search(insufficient_query, mode="hybrid", top_k=5)
    assert res["status"] == "NO_EVIDENCE"
    assert res["is_out_of_domain"] is False
    assert res["rejected"] is True
    assert res["has_sufficient_evidence"] is False
    assert res["results"] == []
    assert res["total_results"] == 0


def test_e2e_near_ood_above_threshold_demonstrates_false_acceptance_risk(
    real_retriever,
):
    """
    E2E: Mendemonstrasikan batas keterbatasan cosine similarity tunggal (false acceptance risk).
    Saat gerbang substansi dimatikan (layer retrieval cosine tunggal), kueri near-OOD yang memakai kata kunci
    regulasi resmi ('apoteker', 'Puskesmas', 'Permenkes 74/2016') melampaui ambang 0.84.
    """
    res = real_retriever.search(
        "Berapa gaji dan tunjangan apoteker penanggung jawab di Puskesmas menurut Permenkes 74 Tahun 2016?",
        mode="hybrid",
        top_k=3,
        enable_substance_gate=False,
    )
    assert res["top_similarity"] >= EVIDENCE_SIMILARITY_THRESHOLD
    assert (
        res["status"] == "OK"
    )  # Bukti empiris false acceptance pada layer retriever tunggal
    assert len(res["results"]) == 3


@pytest.mark.parametrize(
    "near_ood_query",
    [
        "Berapa gaji dan tunjangan apoteker penanggung jawab di Puskesmas menurut Permenkes 74 Tahun 2016?",
        "Apa sanksi denda pidana dan hukuman penjara jika Puskesmas Soposurung terlambat melaporkan stok obat menurut Permenkes 19 Tahun 2024?",
        "Bagaimana prosedur kalibrasi alat ventilator ICU dan mesin rontgen di RSU HKBP Balige?",
    ],
)
def test_e2e_fase3_three_near_ood_leaks_rejected_by_m3(real_retriever, near_ood_query):
    """Fase 3: Ketiga kueri near-OOD yang sebelumnya lolos harus ditolak M3 (status=NO_EVIDENCE, results=[])."""
    res = real_retriever.search(near_ood_query, mode="hybrid", top_k=5)
    assert res["status"] == "NO_EVIDENCE"
    assert res["rejected"] is True
    assert res["has_sufficient_evidence"] is False
    assert res["results"] == []
    assert res["total_results"] == 0


@pytest.mark.parametrize(
    "in_domain_query,expected_doc",
    [
        (
            "Berapa standar suhu penyimpanan cold chain vaksin sensitif beku di Puskesmas dan cold box?",
            "DOC06",
        ),
        (
            "Bagaimana prosedur penerimaan dan penyimpanan sediaan farmasi di Rumah Sakit menurut Permenkes 72 Tahun 2016?",
            "DOC03",
        ),
    ],
)
def test_e2e_fase3_in_domain_queries_remain_accepted(
    real_retriever, in_domain_query, expected_doc
):
    """Fase 3: Kueri in-domain sah (suhu vaksin & standar farmasi RS) tetap lolos di M3."""
    res = real_retriever.search(in_domain_query, mode="hybrid", top_k=5)
    assert res["status"] == "OK"
    assert res["rejected"] is False
    assert res["has_sufficient_evidence"] is True
    assert len(res["results"]) > 0
    assert expected_doc in {r["metadata"]["document_id"] for r in res["results"]}
