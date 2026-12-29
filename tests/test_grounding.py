"""
Pengujian Sub-tahap 3B: VerifiedEvidenceStore & GroundingVerifier.

Mencakup 19+ skenario wajib (deterministik tanpa panggilan Gemini API):
1-5.   VerifiedEvidenceStore: simpan lengkap, tolak tanpa document_id/page_number/excerpt, deduplikasi
6-9.   Validasi sitasi: sah diterima, tolak document_id palsu, tolak page_number salah, tolak lintas sesi
10-14. Verifikasi RAG: OUT_OF_DOMAIN abstention, NO_EVIDENCE abstention, OK relevan diterima,
       OK tidak relevan -> INSUFFICIENT_EVIDENCE, near-OOD Permenkes 74/2016 gaji/tunjangan -> INSUFFICIENT_EVIDENCE
15-18. Pemisahan sumber & label simulasi terhadap hasil nyata MCP SQLite (stok, pengiriman) dan M1/M2
19.    Penanganan aman metadata rusak / tidak lengkap / payload gagal, plus integrasi M3 nyata.
"""

import pytest

from smartcare_logistics.grounding import (
    ALGORITHM_SIMULATION_LABEL,
    OPERATIONAL_SIMULATION_LABEL,
    SOURCE_ALGORITHM,
    SOURCE_KNOWLEDGE_BASE,
    SOURCE_OPERATIONAL_DB,
    STATUS_GROUNDED,
    STATUS_INSUFFICIENT_EVIDENCE,
    STATUS_INVALID_CITATION,
    STATUS_INVALID_EVIDENCE,
    STATUS_OUT_OF_DOMAIN,
    STATUS_SIMULATION_DATA,
    GroundingVerifier,
    InvalidEvidenceError,
    SessionMismatchError,
    VerifiedEvidenceStore,
)
from smartcare_logistics.knowledge_base.config import CHROMA_DB_DIR, LEXICAL_INDEX_DIR
from smartcare_logistics.knowledge_base.retriever import KnowledgeBaseRetriever
from smartcare_logistics.mcp_client import MCPToolBridge
from smartcare_logistics.mcp_server import create_mcp_server


def _sample_coldchain_citation(**overrides):
    base = {
        "rank": 1,
        "document_id": "DOC06",
        "document_name": "DOC06_Modul_Pelatihan_Imunisasi.pdf",
        "document_title": "Modul Pelatihan Pengelola Imunisasi Puskesmas - Modul 4",
        "page_number": 112,
        "chunk_id": "DOC06_P112_C001",
        "retrieval_score": 0.9903,
        "dense_similarity": 0.8913,
        "bm25_score": 32.2613,
        "excerpt": (
            "Suhu bagian dalam cold room berkisar antara 2°C s.d 8°C yang digunakan "
            "untuk menyimpan vaksin freeze sensitive (vaksin sensitif beku). "
            "Freeze room bersuhu -25°C s.d -15°C."
        ),
    }
    base.update(overrides)
    return base


# ----------------------------------------------------------------------
# 1-5. VERIFIED EVIDENCE STORE: VALIDASI METADATA & DEDUPLIKASI
# ----------------------------------------------------------------------


def test_evidence_store_saves_complete_metadata_and_deduplicates():
    """Skenario 1 & 5: Evidence lengkap tersimpan rapi; duplikasi chunk_id tidak menggandakan data."""
    store = VerifiedEvidenceStore(session_id="sess-01")
    ev1 = store.add_evidence(_sample_coldchain_citation())
    ev2 = store.add_evidence(
        _sample_coldchain_citation()
    )  # duplikat chunk_id yang sama

    assert store.count() == 1
    assert ev1.chunk_id == "DOC06_P112_C001"
    assert ev1.document_id == "DOC06"
    assert ev1.document_name == "DOC06_Modul_Pelatihan_Imunisasi.pdf"
    assert ev1.page_number == 112
    assert ev1 is ev2
    assert store.get_by_chunk_id("DOC06_P112_C001") == ev1

    store.clear()
    assert store.count() == 0


def test_evidence_store_rejects_missing_metadata_and_secrets():
    """Skenario 2, 3, 4: Menolak evidence tanpa document_id, page_number, excerpt, atau berisi rahasia."""
    store = VerifiedEvidenceStore(session_id="sess-02")

    # Tanpa document_id
    with pytest.raises(InvalidEvidenceError):
        store.add_evidence(_sample_coldchain_citation(document_id=""))
    with pytest.raises(InvalidEvidenceError):
        store.add_evidence(_sample_coldchain_citation(document_id="UNKNOWN"))

    # Tanpa page_number atau page_number invalid
    with pytest.raises(InvalidEvidenceError):
        store.add_evidence(_sample_coldchain_citation(page_number=None))
    with pytest.raises(InvalidEvidenceError):
        store.add_evidence(_sample_coldchain_citation(page_number=0))

    # Tanpa excerpt
    with pytest.raises(InvalidEvidenceError):
        store.add_evidence(_sample_coldchain_citation(excerpt="   "))

    # Tanpa chunk_id
    with pytest.raises(InvalidEvidenceError):
        store.add_evidence(_sample_coldchain_citation(chunk_id=""))

    # Cegah field API key masuk ke store
    with pytest.raises(InvalidEvidenceError):
        store.add_evidence(_sample_coldchain_citation(gemini_api_key="forbidden"))

    assert store.count() == 0


# ----------------------------------------------------------------------
# 6-9. VALIDASI SITASI: SAH, PALSU, HALAMAN SALAH, LINTAS SESI
# ----------------------------------------------------------------------


def test_citation_validation_accepts_valid_and_rejects_forged_or_cross_session():
    """Skenario 6, 7, 8, 9: Validasi sitasi terhadap VerifiedEvidenceStore sesi aktif."""
    store_a = VerifiedEvidenceStore(session_id="session-A")
    store_a.add_evidence(_sample_coldchain_citation())
    verifier_a = GroundingVerifier(evidence_store=store_a)

    # 6. Sitasi sah
    res_ok = verifier_a.validate_citations(
        [
            {
                "chunk_id": "DOC06_P112_C001",
                "document_id": "DOC06",
                "document_name": "DOC06_Modul_Pelatihan_Imunisasi.pdf",
                "page_number": 112,
            }
        ],
        session_id="session-A",
    )
    assert res_ok.status == STATUS_GROUNDED
    assert res_ok.is_grounded is True
    assert res_ok.verified_citations[0]["chunk_id"] == "DOC06_P112_C001"

    # 7. document_id palsu
    res_bad_doc = verifier_a.validate_citations(
        [{"chunk_id": "DOC06_P112_C001", "document_id": "DOC99", "page_number": 112}]
    )
    assert res_bad_doc.status == STATUS_INVALID_CITATION
    assert res_bad_doc.is_grounded is False

    # 8. page_number tidak sesuai
    res_bad_page = verifier_a.validate_citations(
        [{"chunk_id": "DOC06_P112_C001", "document_id": "DOC06", "page_number": 999}]
    )
    assert res_bad_page.status == STATUS_INVALID_CITATION
    assert res_bad_page.is_grounded is False

    # 9. Sitasi dari sesi berbeda ditolak (baik via verifier session-A maupun store session-B)
    res_cross = verifier_a.validate_citations(
        [{"chunk_id": "DOC06_P112_C001", "document_id": "DOC06", "page_number": 112}],
        session_id="session-B",
    )
    assert res_cross.status == STATUS_INVALID_CITATION
    assert res_cross.is_grounded is False

    verifier_b = GroundingVerifier(
        evidence_store=VerifiedEvidenceStore(session_id="session-B")
    )
    res_b = verifier_b.validate_citations(
        [{"chunk_id": "DOC06_P112_C001", "document_id": "DOC06", "page_number": 112}]
    )
    assert res_b.status == STATUS_INVALID_CITATION
    with pytest.raises(SessionMismatchError):
        store_a.get_by_chunk_id("DOC06_P112_C001", session_id="session-B")


# ----------------------------------------------------------------------
# 10-14. VERIFIKASI RAG: OOD, NO_EVIDENCE, OK RELEVAN, OK TIDAK RELEVAN, NEAR-OOD
# ----------------------------------------------------------------------


def test_rag_verification_ood_and_no_evidence_produce_abstention():
    """Skenario 10 & 11: OUT_OF_DOMAIN dan NO_EVIDENCE ditolak tanpa sitasi."""
    verifier = GroundingVerifier()

    ood_payload = {
        "ok": False,
        "status": "OUT_OF_DOMAIN",
        "rejected": True,
        "is_out_of_domain": True,
        "has_sufficient_evidence": False,
        "error_code": "OUT_OF_DOMAIN",
        "message": "Query di luar cakupan korpus.",
        "citations": [],
    }
    res_ood = verifier.verify_rag_evidence(
        query="resep ikan mas arsik", rag_payload=ood_payload
    )
    assert res_ood.status == STATUS_OUT_OF_DOMAIN
    assert res_ood.is_grounded is False
    assert res_ood.is_sufficient is False
    assert res_ood.verified_citations == []

    no_ev_payload = {
        "ok": False,
        "status": "NO_EVIDENCE",
        "rejected": True,
        "is_out_of_domain": False,
        "has_sufficient_evidence": False,
        "error_code": "NO_EVIDENCE",
        "message": "Bukti tidak cukup ditemukan.",
        "citations": [],
    }
    res_no_ev = verifier.verify_rag_evidence(
        query="Bagaimana standar penyimpanannya?",
        rag_payload=no_ev_payload,
    )
    assert res_no_ev.status == STATUS_INSUFFICIENT_EVIDENCE
    assert res_no_ev.is_grounded is False
    assert res_no_ev.is_sufficient is False
    assert res_no_ev.verified_citations == []


def test_rag_verification_ok_relevant_accepted_vs_irrelevant_rejected():
    """Skenario 12 & 13: OK dengan excerpt relevan diterima; OK dengan excerpt meleset -> INSUFFICIENT_EVIDENCE."""
    verifier_ok = GroundingVerifier()
    ok_payload = {
        "ok": True,
        "status": "OK",
        "rejected": False,
        "is_out_of_domain": False,
        "has_sufficient_evidence": True,
        "top_similarity": 0.8985,
        "citations": [_sample_coldchain_citation()],
    }
    res_ok = verifier_ok.verify_rag_evidence(
        query="Berapa standar suhu penyimpanan vaksin sensitif beku pada cold room?",
        rag_payload=ok_payload,
    )
    assert res_ok.status == STATUS_GROUNDED
    assert res_ok.is_grounded is True
    assert res_ok.is_sufficient is True
    assert res_ok.source_type == SOURCE_KNOWLEDGE_BASE
    assert res_ok.evidence_ids == ["DOC06_P112_C001"]

    # Excerpt meleset dari topik inti (status tetap "OK" dari retriever, tapi isi tidak menjawab pertanyaan)
    verifier_irr = GroundingVerifier()
    irrelevant_payload = {
        "ok": True,
        "status": "OK",
        "rejected": False,
        "top_similarity": 0.86,
        "citations": [
            _sample_coldchain_citation(
                chunk_id="DOC01_P008_C001",
                document_id="DOC01",
                document_name="DOC01_Permenkes_74_2016.pdf",
                page_number=8,
                excerpt=(
                    "Pasal 10 Pengawasan yang dilakukan oleh dinas kesehatan provinsi dan "
                    "kabupaten/kota serta Kepala BPOM dilaporkan secara berjenjang."
                ),
            )
        ],
    }
    res_irr = verifier_irr.verify_rag_evidence(
        query="Berapa suhu penyimpanan vaksin polio OPV di freezer puskesmas?",
        rag_payload=irrelevant_payload,
    )
    assert res_irr.status == STATUS_INSUFFICIENT_EVIDENCE
    assert res_irr.is_grounded is False
    assert res_irr.is_sufficient is False
    assert res_irr.verified_citations == []


def test_rag_verification_near_ood_permenkes_74_salary_rejected():
    """
    Skenario 14: Kasus audit T03 — similarity >= 0.84 dan status OK untuk kueri gaji & tunjangan
    apoteker Permenkes 74/2016 harus ditolak sebagai INSUFFICIENT_EVIDENCE karena excerpt tidak memuat gaji/tunjangan.
    """
    verifier = GroundingVerifier()
    near_ood_payload = {
        "ok": True,
        "status": "OK",
        "rejected": False,
        "is_out_of_domain": False,
        "has_sufficient_evidence": True,
        "top_similarity": 0.8745,
        "citations": [
            {
                "rank": 1,
                "document_id": "DOC02",
                "document_name": "DOC02_Permenkes_26_2020.pdf",
                "document_title": "Permenkes 26 Tahun 2020 Perubahan Permenkes 74 Tahun 2016",
                "page_number": 1,
                "chunk_id": "DOC02_P001_C001",
                "retrieval_score": 1.0,
                "dense_similarity": 0.8745,
                "bm25_score": 29.5,
                "excerpt": (
                    "PERATURAN MENTERI KESEHATAN REPUBLIK INDONESIA NOMOR 26 TAHUN 2020 TENTANG "
                    "PERUBAHAN ATAS PERATURAN MENTERI KESEHATAN NOMOR 74 TAHUN 2016 TENTANG "
                    "STANDAR PELAYANAN KEFARMASIAN DI PUSKESMAS."
                ),
            },
            {
                "rank": 2,
                "document_id": "DOC01",
                "document_name": "DOC01_Permenkes_74_2016.pdf",
                "document_title": "Permenkes 74 Tahun 2016 Standar Pelayanan Kefarmasian di Puskesmas",
                "page_number": 8,
                "chunk_id": "DOC01_P008_C001",
                "retrieval_score": 0.9346,
                "dense_similarity": 0.8612,
                "bm25_score": 21.3,
                "excerpt": (
                    "Pasal 10 Pengawasan yang dilakukan oleh dinas kesehatan provinsi dan dinas "
                    "kesehatan kabupaten/kota dilaporkan secara berkala kepada Menteri Kesehatan."
                ),
            },
        ],
    }

    res = verifier.verify_rag_evidence(
        query="Berapa gaji dan tunjangan apoteker penanggung jawab di Puskesmas menurut Permenkes 74 Tahun 2016?",
        rag_payload=near_ood_payload,
    )
    assert res.status == STATUS_INSUFFICIENT_EVIDENCE
    assert res.is_grounded is False
    assert res.is_sufficient is False
    assert res.verified_citations == []
    assert "gaji" in (res.rejection_reason or "").lower()


# ----------------------------------------------------------------------
# 15-18. PEMISAHAN SUMBER: SQLITE OPERATIONAL DB VS ALGORITMA M1/M2 VIA MCP NYATA
# ----------------------------------------------------------------------


@pytest.mark.anyio
async def test_source_separation_and_simulation_labels_on_real_mcp_outputs(tmp_path):
    """Skenario 15, 16, 17, 18: Memverifikasi output nyata SQLite & M1/M2 melalui MCPToolBridge."""
    server = create_mcp_server(db_path=tmp_path / "grounding_mcp.db", auto_seed=True)
    verifier = GroundingVerifier()

    async with MCPToolBridge(server=server) as bridge:
        # 15. Stok SQLite -> SIMULATION_DATA / OPERATIONAL_DATABASE
        stock_res = await bridge.call_tool(
            "check_inventory_stock",
            {"facility": "FAC_S0_BALIGE", "item_query": "Vaksin"},
        )
        g_stock = verifier.verify_mcp_tool_result(
            tool_name="check_inventory_stock",
            tool_result=stock_res,
        )
        assert g_stock.status == STATUS_SIMULATION_DATA
        assert g_stock.is_grounded is True
        assert g_stock.source_type == SOURCE_OPERATIONAL_DB
        assert g_stock.simulation_label == OPERATIONAL_SIMULATION_LABEL
        assert g_stock.verified_citations == []

        # 16. Status pengiriman SQLite -> SIMULATION_DATA / OPERATIONAL_DATABASE
        shp_res = await bridge.call_tool(
            "get_shipment_status", {"shipment_id": "SHP-SIM-0002"}
        )
        g_shp = verifier.verify_mcp_tool_result(
            tool_name="get_shipment_status",
            tool_result=shp_res,
        )
        assert g_shp.status == STATUS_SIMULATION_DATA
        assert g_shp.is_grounded is True
        assert g_shp.source_type == SOURCE_OPERATIONAL_DB
        assert "data simulasi" in (g_shp.simulation_label or "").lower()
        assert g_shp.verified_citations == []

        # 17. Optimasi rute M1 -> SIMULATION_DATA / ALGORITHM_COMPUTATION
        route_res = await bridge.call_tool(
            "optimize_delivery_route",
            {"origin_node": "S0", "destination_node": "S1", "algorithm": "astar"},
        )
        g_route = verifier.verify_mcp_tool_result(
            tool_name="optimize_delivery_route",
            tool_result=route_res,
        )
        assert g_route.status == STATUS_SIMULATION_DATA
        assert g_route.is_grounded is True
        assert g_route.source_type == SOURCE_ALGORITHM
        assert g_route.simulation_label == ALGORITHM_SIMULATION_LABEL
        assert g_route.verified_citations == []

        # 18. Alokasi armada M2 -> SIMULATION_DATA / ALGORITHM_COMPUTATION
        fleet_res = await bridge.call_tool(
            "allocate_coldchain_fleet",
            {
                "destination_facilities": ["RSUD_Porsea", "RSU_HKBP_Balige"],
                "cold_chain_required_facilities": ["RSUD_Porsea"],
            },
        )
        g_fleet = verifier.verify_mcp_tool_result(
            tool_name="allocate_coldchain_fleet",
            tool_result=fleet_res,
        )
        assert g_fleet.status == STATUS_SIMULATION_DATA
        assert g_fleet.is_grounded is True
        assert g_fleet.source_type == SOURCE_ALGORITHM
        assert "algoritma" in (g_fleet.simulation_label or "").lower()
        assert g_fleet.verified_citations == []


# ----------------------------------------------------------------------
# 19. METADATA RUSAK / TIDAK LENGKAP & INTEGRASI REAL M3 RETRIEVER
# ----------------------------------------------------------------------


def test_incomplete_or_failed_retrieval_handled_safely():
    """Skenario 19: Kegagalan tool MCP, payload rusak, dan item tanpa metadata ditangani aman."""
    verifier = GroundingVerifier()

    # Kegagalan MCP wrapper
    failed_mcp = {
        "ok": False,
        "tool_name": "search_policy_knowledge_base",
        "is_error": True,
        "transport_error": True,
        "error_code": "MCP_TRANSPORT_ERROR",
        "message": "Transport terputus",
        "data": None,
    }
    res_fail = verifier.verify_mcp_tool_result(
        tool_name="search_policy_knowledge_base",
        tool_result=failed_mcp,
        query="suhu vaksin",
    )
    assert res_fail.status == STATUS_INVALID_EVIDENCE
    assert res_fail.is_grounded is False

    # Status OK tetapi metadata item rusak (hilang document_id & page_number)
    broken_ok = {
        "ok": True,
        "status": "OK",
        "citations": [{"chunk_id": "C1", "excerpt": "suhu 2-8 derajat C"}],
    }
    res_broken = verifier.verify_rag_evidence(
        query="suhu vaksin", rag_payload=broken_ok
    )
    assert res_broken.status == STATUS_INVALID_EVIDENCE
    assert res_broken.is_grounded is False
    assert verifier.store.count() == 0

    # Tool tak dikenal ditolak aman
    res_unknown_tool = verifier.verify_mcp_tool_result(
        tool_name="unknown_tool", tool_result={"ok": True}
    )
    assert res_unknown_tool.status == STATUS_INVALID_EVIDENCE


@pytest.fixture(scope="module")
def m3_retriever():
    """Fixture module-level agar bobot embedding tidak dimuat berulang pada test E2E M3."""
    if not (CHROMA_DB_DIR.exists() and (LEXICAL_INDEX_DIR / "bm25_index.pkl").exists()):
        pytest.skip("Indeks ChromaDB/BM25 lokal belum dibangun.")
    return KnowledgeBaseRetriever()


def test_real_m3_retriever_with_grounding_verifier_q01_synonym_and_near_ood(
    m3_retriever,
):
    """Integrasi nyata KnowledgeBaseRetriever M3 ke GroundingVerifier untuk Q01, sinonim, dan near-OOD."""
    retriever = m3_retriever
    verifier = GroundingVerifier()

    # 1. Q01 relevan -> GROUNDED
    q01 = "Berapa standar suhu penyimpanan cold chain vaksin sensitif beku di Puskesmas dan cold box?"
    raw_q01 = retriever.search(q01, mode="hybrid", top_k=5)
    g_q01 = verifier.verify_rag_evidence(query=q01, rag_payload=raw_q01)
    assert g_q01.status == STATUS_GROUNDED
    assert g_q01.is_grounded is True
    assert len(g_q01.verified_citations) == 5

    # 2. Kueri sinonim -> tetap GROUNDED
    q_syn = (
        "Berapa rentang temperatur ideal lemari es penyimpanan imunisasi yang rentan "
        "pembekuan pada fasilitas kesehatan tingkat pertama?"
    )
    raw_syn = retriever.search(q_syn, mode="hybrid", top_k=5)
    g_syn = verifier.verify_rag_evidence(query=q_syn, rag_payload=raw_syn)
    assert g_syn.status == STATUS_GROUNDED
    assert g_syn.is_grounded is True

    # 3. Near-OOD Permenkes 74/2016 (simulasi bocor dari layer cosine tunggal -> HARUS ditolak GroundingVerifier!)
    count_before_near_ood = verifier.store.count()
    ids_before_near_ood = set(verifier.store.evidence_ids())
    q_near = "Berapa gaji dan tunjangan apoteker penanggung jawab di Puskesmas menurut Permenkes 74 Tahun 2016?"
    raw_near = retriever.search(
        q_near, mode="hybrid", top_k=3, enable_substance_gate=False
    )
    assert (
        raw_near["status"] == "OK"
    )  # Konfirmasi lolos bila hanya layer cosine tunggal (tanpa substance gate M3)
    g_near = verifier.verify_rag_evidence(query=q_near, rag_payload=raw_near)
    assert g_near.status == STATUS_INSUFFICIENT_EVIDENCE
    assert g_near.is_grounded is False
    assert g_near.verified_citations == []
    assert g_near.evidence_ids == []
    # Pastikan chunk near-OOD yang ditolak tidak mencemari VerifiedEvidenceStore dan bukti sebelumnya tetap utuh
    assert verifier.store.count() == count_before_near_ood
    assert set(verifier.store.evidence_ids()) == ids_before_near_ood
    for rejected_item in raw_near["results"]:
        rej_cid = rejected_item["chunk_id"]
        if rej_cid not in ids_before_near_ood:
            assert verifier.store.get_by_chunk_id(rej_cid) is None


def test_evidence_registry_integrity_near_ood_never_registered_and_preserves_prior_valid():
    """
    Audit Integritas Registry 3B:
    1. Evidence near-OOD yang ditolak (INSUFFICIENT_EVIDENCE) tidak masuk ke VerifiedEvidenceStore.
    2. get_by_chunk_id(), evidence_ids(), dan validate_citations() menolak chunk yang telah ditolak.
    3. Evidence valid sebelumnya pada sesi yang sama tetap utuh ketika query berikutnya ditolak.
    4. Evidence lintas sesi tetap ditolak.
    """
    verifier = GroundingVerifier(
        evidence_store=VerifiedEvidenceStore(session_id="sess-integrity")
    )

    # Langkah A: Verifikasi query valid (cold chain) -> masuk store
    ok_payload = {
        "ok": True,
        "status": "OK",
        "rejected": False,
        "top_similarity": 0.8985,
        "citations": [_sample_coldchain_citation()],
    }
    g_valid = verifier.verify_rag_evidence(
        query="Berapa standar suhu penyimpanan vaksin sensitif beku di cold room?",
        rag_payload=ok_payload,
        session_id="sess-integrity",
    )
    assert g_valid.status == STATUS_GROUNDED
    assert verifier.store.count() == 1
    assert verifier.store.evidence_ids() == ["DOC06_P112_C001"]

    # Langkah B: Query near-OOD Permenkes 74/2016 (status OK, sim 0.8745, excerpt tanpa gaji/tunjangan)
    near_ood_payload = {
        "ok": True,
        "status": "OK",
        "rejected": False,
        "top_similarity": 0.8745,
        "citations": [
            {
                "document_id": "DOC02",
                "document_name": "DOC02_Permenkes_26_2020.pdf",
                "document_title": "Permenkes 26/2020",
                "page_number": 1,
                "chunk_id": "DOC02_P001_C001",
                "excerpt": (
                    "PERATURAN MENTERI KESEHATAN REPUBLIK INDONESIA NOMOR 26 TAHUN 2020 TENTANG "
                    "PERUBAHAN ATAS PERATURAN MENTERI KESEHATAN NOMOR 74 TAHUN 2016."
                ),
            },
            {
                "document_id": "DOC01",
                "document_name": "DOC01_Permenkes_74_2016.pdf",
                "document_title": "Permenkes 74/2016",
                "page_number": 8,
                "chunk_id": "DOC01_P008_C001",
                "excerpt": "Pasal 10 Pengawasan dilakukan oleh dinas kesehatan provinsi.",
            },
        ],
    }
    g_near = verifier.verify_rag_evidence(
        query="Berapa gaji dan tunjangan apoteker penanggung jawab di Puskesmas menurut Permenkes 74 Tahun 2016?",
        rag_payload=near_ood_payload,
        session_id="sess-integrity",
    )
    assert g_near.status == STATUS_INSUFFICIENT_EVIDENCE
    assert g_near.is_grounded is False
    assert g_near.verified_citations == []
    assert g_near.evidence_ids == []

    # Verifikasi 1-3 pasca penolakan: chunk near-OOD tidak ada di store
    assert verifier.store.count() == 1
    assert verifier.store.evidence_ids() == ["DOC06_P112_C001"]
    assert verifier.store.get_by_chunk_id("DOC02_P001_C001") is None
    assert verifier.store.get_by_chunk_id("DOC01_P008_C001") is None

    # Verifikasi 4: validate_citations menolak sitasi dari chunk yang telah ditolak
    cit_rejected = verifier.validate_citations(
        [{"chunk_id": "DOC02_P001_C001", "document_id": "DOC02", "page_number": 1}],
        session_id="sess-integrity",
    )
    assert cit_rejected.status == STATUS_INVALID_CITATION
    assert cit_rejected.is_grounded is False

    # Verifikasi 5-6: Evidence valid sebelumnya tetap utuh dan dapat memvalidasi sitasi
    assert verifier.store.get_by_chunk_id("DOC06_P112_C001") is not None
    cit_valid = verifier.validate_citations(
        [{"chunk_id": "DOC06_P112_C001", "document_id": "DOC06", "page_number": 112}],
        session_id="sess-integrity",
    )
    assert cit_valid.status == STATUS_GROUNDED
    assert cit_valid.is_grounded is True

    # Verifikasi lintas sesi tetap ditolak
    cit_other_sess = verifier.validate_citations(
        [{"chunk_id": "DOC06_P112_C001", "document_id": "DOC06", "page_number": 112}],
        session_id="sess-lain",
    )
    assert cit_other_sess.status == STATUS_INVALID_CITATION
    assert cit_other_sess.is_grounded is False


@pytest.mark.parametrize(
    "near_ood_query",
    [
        "Berapa gaji dan tunjangan apoteker penanggung jawab di Puskesmas menurut Permenkes 74 Tahun 2016?",
        "Apa sanksi denda pidana dan hukuman penjara jika Puskesmas Soposurung terlambat melaporkan stok obat menurut Permenkes 19 Tahun 2024?",
        "Bagaimana prosedur kalibrasi alat ventilator ICU dan mesin rontgen di RSU HKBP Balige?",
    ],
)
def test_fase3_three_near_ood_rejected_at_m3_and_grounding_without_ops_nudge(
    m3_retriever, near_ood_query
):
    """Fase 3: Ketiga kueri near-OOD ditolak di M3 & GroundingVerifier serta tidak memicu nudge operasional."""
    from smartcare_logistics.agent_core import _requires_operational_or_algorithm

    retriever = m3_retriever
    verifier = GroundingVerifier()

    # 1. Default M3 search harus langsung menolak (results=[], tanpa potongan teks bocor)
    m3_res = retriever.search(near_ood_query, mode="hybrid", top_k=5)
    assert m3_res["status"] == "NO_EVIDENCE"
    assert m3_res["rejected"] is True
    assert m3_res["results"] == []

    # 2. Sekalipun kandidat mentah diteruskan ke GroundingVerifier, tetap ditolak tanpa sitasi
    raw_leaked = retriever.search(
        near_ood_query, mode="hybrid", top_k=5, enable_substance_gate=False
    )
    g_res = verifier.verify_rag_evidence(query=near_ood_query, rag_payload=raw_leaked)
    assert g_res.status == STATUS_INSUFFICIENT_EVIDENCE
    assert g_res.is_grounded is False
    assert g_res.verified_citations == []

    # 3. Tidak memicu MISSING_OPERATIONAL_EVIDENCE hanya karena nama faskes/kata 'stok' regulasi
    assert _requires_operational_or_algorithm(near_ood_query) is False


@pytest.mark.parametrize(
    "in_domain_query",
    [
        "Berapa standar suhu penyimpanan cold chain vaksin sensitif beku di Puskesmas dan cold box?",
        "Bagaimana prosedur penerimaan dan penyimpanan sediaan farmasi di Rumah Sakit menurut Permenkes 72 Tahun 2016?",
    ],
)
def test_fase3_in_domain_queries_pass_m3_and_grounding(m3_retriever, in_domain_query):
    """Fase 3: Kueri in-domain suhu vaksin & standar farmasi RS tetap GROUNDED dengan sitasi terverifikasi."""
    retriever = m3_retriever
    verifier = GroundingVerifier()
    res = retriever.search(in_domain_query, mode="hybrid", top_k=5)
    assert res["status"] == "OK"
    assert len(res["results"]) > 0
    g_res = verifier.verify_rag_evidence(query=in_domain_query, rag_payload=res)
    assert g_res.status == STATUS_GROUNDED
    assert g_res.is_grounded is True
    assert len(g_res.verified_citations) > 0


def test_multi_citation_formatting_and_strict_validation():
    """
    Memastikan tag [CIT:...] tunggal maupun majemuk dalam satu kurung siku:
    1. Tampil sebagai (DOCxx, Hal. yy) tanpa menyisakan kode mentah [CIT:...].
    2. Tetap memvalidasi SELURUH entri di dalam kurung; jika ada satu sitasi palsu atau rusak,
       validasi tetap menolak (STATUS_INVALID_CITATION).
    """
    from smartcare_logistics.agent_core import (
        _extract_claimed_citations,
        _format_cit_tags_for_display,
    )
    from smartcare_logistics.web_ui import _format_citations_for_web_display

    store = VerifiedEvidenceStore(session_id="sess-cit-multi")
    store.add_evidence(
        _sample_coldchain_citation(
            chunk_id="DOC06_P145_C001", document_id="DOC06", page_number=145
        )
    )
    store.add_evidence(
        _sample_coldchain_citation(
            chunk_id="DOC06_P145_C002", document_id="DOC06", page_number=145
        )
    )
    store.add_evidence(
        _sample_coldchain_citation(
            chunk_id="DOC06_P137_C002", document_id="DOC06", page_number=137
        )
    )
    verifier = GroundingVerifier(evidence_store=store)

    # 1. Tunggal -> (DOC06, Hal. 145)
    single_txt = "Penyelamatan vaksin [CIT:DOC06_P145_C001|DOC06|145]."
    assert (
        _format_cit_tags_for_display(single_txt)
        == "Penyelamatan vaksin (DOC06, Hal. 145)."
    )
    assert "[CIT:" not in _format_citations_for_web_display(single_txt)
    assert (
        verifier.validate_citations(
            _extract_claimed_citations(single_txt, store)
        ).is_grounded
        is True
    )

    # 2. Majemuk dengan dua halaman berbeda (dengan maupun tanpa awalan CIT: ulang)
    multi_diff = "Aturan suhu dan penyelamatan [CIT:DOC06_P145_C001|DOC06|145, DOC06_P137_C002|DOC06|137]."
    assert _format_cit_tags_for_display(multi_diff) == (
        "Aturan suhu dan penyelamatan (DOC06, Hal. 145), (DOC06, Hal. 137)."
    )
    web_multi = _format_citations_for_web_display(multi_diff)
    assert "[CIT:" not in web_multi
    assert "`(DOC06, Hal. 145)`" in web_multi
    assert "`(DOC06, Hal. 137)`" in web_multi
    claimed_multi = _extract_claimed_citations(multi_diff, store)
    assert len(claimed_multi) == 2
    assert verifier.validate_citations(claimed_multi).is_grounded is True

    # 3. Majemuk dengan halaman sama & pemisah titik koma -> deduplikasi tampilan, semua tetap divalidasi
    multi_same = "Langkah penyelamatan [CIT:DOC06_P145_C001|DOC06|145; CIT:DOC06_P145_C002|DOC06|145]."
    assert (
        _format_cit_tags_for_display(multi_same)
        == "Langkah penyelamatan (DOC06, Hal. 145)."
    )
    claimed_same = _extract_claimed_citations(multi_same, store)
    assert {c["chunk_id"] for c in claimed_same} == {
        "DOC06_P145_C001",
        "DOC06_P145_C002",
    }
    assert verifier.validate_citations(claimed_same).is_grounded is True

    # 4. Majemuk dengan elipsis di akhir -> tetap rapi
    multi_ellipsis = "Rujukan [CIT:DOC06_P145_C001|DOC06|145, ...]."
    assert _format_cit_tags_for_display(multi_ellipsis) == "Rujukan (DOC06, Hal. 145)."
    assert (
        verifier.validate_citations(
            _extract_claimed_citations(multi_ellipsis, store)
        ).is_grounded
        is True
    )

    # 5. Valid + PALSU dalam satu kurung -> WAJIB ditolak
    mixed_forged = (
        "Klaim [CIT:DOC06_P145_C001|DOC06|145, CIT:DOC99_P999_C001|DOC99|999]."
    )
    claimed_forged = _extract_claimed_citations(mixed_forged, store)
    assert len(claimed_forged) == 2
    res_forged = verifier.validate_citations(claimed_forged)
    assert res_forged.status == STATUS_INVALID_CITATION
    assert res_forged.is_grounded is False

    # 6. Valid + entri rusak/malformed dalam satu kurung -> WAJIB ditolak
    mixed_malformed = "Klaim [CIT:DOC06_P145_C001|DOC06|145, ngawur_tanpa_pipe]."
    res_malformed = verifier.validate_citations(
        _extract_claimed_citations(mixed_malformed, store)
    )
    assert res_malformed.status == STATUS_INVALID_CITATION
    assert res_malformed.is_grounded is False

    # 7. Kurung berisi elipsis saja -> WAJIB ditolak
    only_ellipsis = "Klaim [CIT:...]."
    res_ellipsis = verifier.validate_citations(
        _extract_claimed_citations(only_ellipsis, store)
    )
    assert res_ellipsis.status == STATUS_INVALID_CITATION
    assert res_ellipsis.is_grounded is False


def test_meta_stopwords_allow_vvm_evidence_but_reject_halal_and_ood():
    """
    Penambahan stopword meta-bahasa (arti, maksud, makna, pengertian, definisi):
    1. 'Apa arti perubahan warna pada VVM?' lolos saat bukti DOC06 hal. 119 tersedia.
    2. 'Apa arti sertifikasi halal pada vaksin?' tetap ditolak karena aspek halal/sertifikasi absen.
    3. Pertanyaan luar topik tetap ditolak.
    4. Kata 'fungsi', 'tujuan', 'penjelasan' TIDAK ikut dijadikan stopword.
    """
    from smartcare_logistics.grounding import _STOPWORDS

    for w in ("arti", "maksud", "makna", "pengertian", "definisi"):
        assert w in _STOPWORDS
    for w in ("fungsi", "tujuan", "penjelasan"):
        assert w not in _STOPWORDS

    verifier = GroundingVerifier()
    vvm_payload = {
        "ok": True,
        "status": "OK",
        "rejected": False,
        "top_similarity": 0.873,
        "citations": [
            _sample_coldchain_citation(
                chunk_id="DOC06_P119_C001",
                document_id="DOC06",
                document_name="DOC06_Modul_Pelatihan_Imunisasi.pdf",
                page_number=119,
                excerpt=(
                    "Indikator paparan suhu panas terhadap vaksin adalah Vaccine Vial Monitor (VVM). "
                    "Vaksin yang telah mendapatkan paparan panas berlebihan yang dinyatakan dengan "
                    "perubahan kondisi VVM dari kondisi A ke B harus digunakan terlebih dahulu. "
                    "Vaksin dengan kondisi VVM C dan D tidak boleh digunakan."
                ),
            )
        ],
    }

    # 1. VVM lolos saat buktinya ada
    g_vvm = verifier.verify_rag_evidence(
        query="Apa arti perubahan warna pada VVM?",
        rag_payload=vvm_payload,
    )
    assert g_vvm.status == STATUS_GROUNDED
    assert g_vvm.is_grounded is True

    # 2. Sertifikasi halal tetap ditolak (meskipun dokumen memuat kata 'vaksin')
    g_halal = GroundingVerifier().verify_rag_evidence(
        query="Apa arti sertifikasi halal pada vaksin?",
        rag_payload=vvm_payload,
    )
    assert g_halal.status == STATUS_INSUFFICIENT_EVIDENCE
    assert g_halal.is_grounded is False
    assert g_halal.verified_citations == []

    # 3. Pertanyaan luar topik tetap ditolak
    g_ood = GroundingVerifier().verify_rag_evidence(
        query="Apa arti resep bumbu memasak ikan mas arsik khas Balige?",
        rag_payload=vvm_payload,
    )
    assert g_ood.status == STATUS_INSUFFICIENT_EVIDENCE
    assert g_ood.is_grounded is False
    assert g_ood.verified_citations == []
