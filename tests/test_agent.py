"""
Pengujian Sub-tahap 3C: SmartCareReActAgent (`agent_core.py`).

Menguji integrasi lengkap ReAct Agent + MCPToolBridge + FastMCP Server + SQLite nyata
+ M1/M2/M3 menggunakan Fake/Replay Gemini Adapter deterministik (tanpa koneksi internet
maupun panggilan API Gemini nyata).

Mencakup seluruh 14 skenario wajib:
1. Pertanyaan hanya Knowledge Base (real M3)
2. Pertanyaan hanya MCP tools (SQLite + M1)
3. Permintaan multi-tool (check stock -> route -> fleet -> create order)
4. Self-correction setelah tool error (`COLD_CHAIN_VIOLATION` -> pilih `VEH_A1`)
5. Pertanyaan `OUT_OF_DOMAIN` (real M3)
6. Pertanyaan `NO_EVIDENCE` (real M3)
7. Near-OOD gaji & tunjangan Permenkes 74/2016 (real M3 `status=OK` -> ditolak `INSUFFICIENT_EVIDENCE`)
8. Sitasi palsu / tidak terdaftar diblokir
9. Kegagalan Gemini API (timeout, auth/key leak guard, rate limit, empty response)
10. Kegagalan MCP Server (connection error & transport failure)
11. Batas maksimum iterasi (`MAX_ITERATIONS_REACHED`)
12. Private chain-of-thought (`part.thought=True`) tidak bocor ke jawaban maupun `AgentTrace`
13. Label data simulasi selalu dipertahankan
14. Permintaan pemeriksaan saja tidak membuat pesanan di SQLite.
"""

import asyncio
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional
import pytest
from google.genai import errors as genai_errors
from google.genai import types

from smartcare_logistics.agent_config import AgentConfig
from smartcare_logistics.agent_core import GeminiLLMProtocol, SmartCareReActAgent
from smartcare_logistics.database import OperationalDatabase
from smartcare_logistics.grounding import (
    SOURCE_ALGORITHM,
    SOURCE_KNOWLEDGE_BASE,
    SOURCE_OPERATIONAL_DB,
    STATUS_GROUNDED,
    STATUS_INSUFFICIENT_EVIDENCE,
    STATUS_INVALID_CITATION,
    STATUS_OUT_OF_DOMAIN,
    STATUS_SIMULATION_DATA,
)
from smartcare_logistics.knowledge_base.config import CHROMA_DB_DIR, LEXICAL_INDEX_DIR
from smartcare_logistics.knowledge_base.retriever import KnowledgeBaseRetriever
from smartcare_logistics.mcp_client import MCPToolBridge
from smartcare_logistics.mcp_server import create_mcp_server


class _ReplayGeminiAdapter:
    """
    Fake/Replay Gemini Adapter untuk meniru `generate_content()` secara deterministik.
    Menyimpan setiap `config` & `contents` yang dikirim oleh `SmartCareReActAgent` untuk diaudit.
    """

    def __init__(
        self,
        steps: List[Callable[[int, List[types.Content]], Any]],
    ) -> None:
        self._steps = list(steps)
        self.calls: List[Dict[str, Any]] = []

    async def generate_content(
        self,
        *,
        model: str,
        contents: List[types.Content],
        config: types.GenerateContentConfig,
    ) -> types.GenerateContentResponse:
        call_idx = len(self.calls)
        self.calls.append({"model": model, "contents": list(contents), "config": config})
        if call_idx >= len(self._steps):
            return _resp_text("Selesai.")
        action = self._steps[call_idx](call_idx, contents)
        if isinstance(action, Exception):
            raise action
        if asyncio.iscoroutine(action):
            return await action
        return action


def _resp_fc(name: str, args: Dict[str, Any], *, thought_secret: Optional[str] = None) -> types.GenerateContentResponse:
    parts: List[types.Part] = []
    if thought_secret is not None:
        parts.append(types.Part(text=thought_secret, thought=True))
    parts.append(types.Part.from_function_call(name=name, args=args))
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts))]
    )


def _resp_text(text: str, *, thought_secret: Optional[str] = None) -> types.GenerateContentResponse:
    parts: List[types.Part] = []
    if thought_secret is not None:
        parts.append(types.Part(text=thought_secret, thought=True))
    parts.append(types.Part.from_text(text=text))
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts))]
    )


class _StubKBRetriever:
    """Stub ringan untuk skenario non-M3 atau yang hanya fokus pada MCP SQLite/M1/M2."""

    def search(self, query: str, mode: str = "hybrid", top_k: int = 5, where_filter=None):
        return {
            "query": query,
            "mode": mode,
            "status": "OK",
            "is_out_of_domain": False,
            "rejected": False,
            "has_sufficient_evidence": True,
            "top_similarity": 0.90,
            "latency_ms": 5.0,
            "results": [
                {
                    "chunk_id": "DOC06_P112_C001",
                    "text": (
                        "Suhu cold room berkisar 2°C s.d 8°C untuk vaksin sensitif beku; "
                        "freeze room -25°C s.d -15°C."
                    ),
                    "rrf_score": 0.99,
                    "dense_similarity": 0.90,
                    "bm25_score": 30.0,
                    "metadata": {
                        "document_id": "DOC06",
                        "file_name": "DOC06_Modul_Pelatihan_Imunisasi.pdf",
                        "title": "Modul Pelatihan Imunisasi",
                        "page_start": 112,
                    },
                }
            ],
        }


@pytest.fixture(scope="module")
def real_m3_retriever():
    """Memuat KnowledgeBaseRetriever M3 nyata sekali per modul untuk uji RAG/OOD/near-OOD."""
    if not (CHROMA_DB_DIR.exists() and (LEXICAL_INDEX_DIR / "bm25_index.pkl").exists()):
        pytest.skip("Indeks ChromaDB/BM25 lokal belum dibangun.")
    return KnowledgeBaseRetriever()


def _make_agent(
    db_path: Path,
    adapter: GeminiLLMProtocol,
    *,
    retriever: Any = None,
    max_iterations: int = 8,
    api_key: Optional[str] = "non-live-test-config-key",
    gemini_timeout_seconds: float = 5.0,
):
    server = create_mcp_server(
        db_path=db_path,
        retriever=retriever or _StubKBRetriever(),
        auto_seed=True,
    )
    cfg = AgentConfig(
        model_name="gemini-2.5-flash",
        max_iterations=max_iterations,
        gemini_timeout_seconds=gemini_timeout_seconds,
        gemini_api_key=api_key,
    )
    bridge = MCPToolBridge(server=server)
    agent = SmartCareReActAgent(config=cfg, mcp_bridge=bridge, llm_client=adapter)
    return agent, bridge


# ----------------------------------------------------------------------
# 1. HANYA KNOWLEDGE BASE (REAL M3)
# ----------------------------------------------------------------------


@pytest.mark.anyio
async def test_agent_scenario_01_knowledge_base_only_real_m3(tmp_path, real_m3_retriever):
    def step1(_i, _c):
        return _resp_fc(
            "search_policy_knowledge_base",
            {
                "query": "Berapa standar suhu penyimpanan cold chain vaksin sensitif beku di Puskesmas dan cold box?",
                "mode": "hybrid",
                "top_k": 2,
            },
        )

    def step2(_i, contents):
        # Ambil citation pertama langsung dari FunctionResponse yang dikirim agent ke LLM
        fr = contents[-1].parts[0].function_response.response
        c0 = fr["data"]["citations"][0]
        return _resp_text(
            f"Vaksin sensitif beku disimpan pada suhu 2°C s.d. 8°C [CIT:{c0['chunk_id']}|{c0['document_id']}|{c0['page_number']}]."
        )

    agent, bridge = _make_agent(
        tmp_path / "s01.db",
        _ReplayGeminiAdapter([step1, step2]),
        retriever=real_m3_retriever,
    )
    async with bridge:
        res = await agent.run(
            "Berapa standar suhu penyimpanan cold chain vaksin sensitif beku di Puskesmas dan cold box?"
        )

    assert res.status == "SUCCESS"
    assert res.grounding_status == STATUS_GROUNDED
    assert SOURCE_KNOWLEDGE_BASE in res.source_types
    assert len(res.verified_citations) >= 1
    assert any(c["document_id"] in ("DOC06", "DOC07") for c in res.verified_citations)
    assert res.trace.steps[0].tool_name == "search_policy_knowledge_base"


# ----------------------------------------------------------------------
# 2. HANYA MCP TOOLS OPERASIONAL & M1
# ----------------------------------------------------------------------


@pytest.mark.anyio
async def test_agent_scenario_02_mcp_tools_only_with_simulation_label(tmp_path):
    """Skenario 2 & 13: Hanya MCP tools (stok & rute M1) + verifikasi label data simulasi otomatis."""
    adapter = _ReplayGeminiAdapter([
        lambda _i, _c: _resp_fc("check_inventory_stock", {"facility": "FAC_S0_BALIGE", "item_query": "Vaksin"}),
        lambda _i, _c: _resp_fc("optimize_delivery_route", {"origin_node": "S0", "destination_node": "S6", "algorithm": "astar"}),
        # Sengaja tidak menulis kata 'simulasi' di teks LLM untuk menguji penegakan label otomatis oleh agent_core
        lambda _i, _c: _resp_text("Tersedia 320 vial DPT di Balige dan rute terpendek ke Pangururan adalah S0 -> S7 -> S6 (105 km)."),
    ])
    agent, bridge = _make_agent(tmp_path / "s02.db", adapter)
    async with bridge:
        res = await agent.run("Cek stok vaksin di Balige dan hitung rute tercepat ke Pangururan.")

    assert res.status == "SUCCESS"
    assert res.grounding_status == STATUS_SIMULATION_DATA
    assert res.verified_citations == []
    assert SOURCE_OPERATIONAL_DB in res.source_types
    assert SOURCE_ALGORITHM in res.source_types
    assert len(res.simulation_labels) == 2
    assert "simulasi" in res.answer.lower()


# ----------------------------------------------------------------------
# 3 & 4. MULTI-TOOL WORKFLOW & SELF-CORRECTION SETELAH TOOL ERROR
# ----------------------------------------------------------------------


@pytest.mark.anyio
async def test_agent_scenario_03_04_multi_tool_and_self_correction(tmp_path):
    """
    Skenario 3 & 4: Multi-tool (check stock -> route -> allocate -> order) dengan
    self-correction setelah percobaan pertama `create_distribution_order` ditolak
    karena memakai kendaraan non-cold-chain (`VEH_A2` -> `COLD_CHAIN_VIOLATION`),
    lalu diperbaiki memakai `VEH_A1` sehingga order berhasil dibuat di SQLite.
    """
    db_file = tmp_path / "s03_04.db"
    adapter = _ReplayGeminiAdapter([
        lambda _i, _c: _resp_fc("check_inventory_stock", {"facility": "FAC_S0_BALIGE", "item_query": "DPT"}),
        lambda _i, _c: _resp_fc("optimize_delivery_route", {"origin_node": "S0", "destination_node": "S1", "algorithm": "astar"}),
        lambda _i, _c: _resp_fc(
            "allocate_coldchain_fleet",
            {"destination_facilities": ["RSUD_Porsea"], "cold_chain_required_facilities": ["RSUD_Porsea"]},
        ),
        # Percobaan order keliru memakai VEH_A2 (General) untuk vaksin -> COLD_CHAIN_VIOLATION
        lambda _i, _c: _resp_fc(
            "create_distribution_order",
            {
                "origin_facility": "FAC_S0_BALIGE",
                "destination_facility": "FAC_S1_PORSEA",
                "vehicle_id": "VEH_A2",
                "shipment_id": "SHP-AGENT-001",
                "items": [{"item_id": "INV_VAC_DPT_01", "quantity": 10}],
            },
        ),
        # Self-correction setelah observasi COLD_CHAIN_VIOLATION: ganti ke VEH_A1
        lambda _i, contents: _resp_fc(
            "create_distribution_order",
            {
                "origin_facility": "FAC_S0_BALIGE",
                "destination_facility": "FAC_S1_PORSEA",
                "vehicle_id": "VEH_A1",
                "shipment_id": "SHP-AGENT-001",
                "items": [{"item_id": "INV_VAC_DPT_01", "quantity": 10}],
            },
        ),
        lambda _i, _c: _resp_text("Pesanan distribusi SHP-AGENT-001 (10 vial DPT) berhasil disiapkan menggunakan Ambulance_01 (ColdChain)."),
    ])

    agent, bridge = _make_agent(db_file, adapter)
    async with bridge:
        res = await agent.run(
            "Periksa ketersediaan vaksin DPT di Balige, kemudian siapkan distribusi 10 vial ke RSUD Porsea."
        )

    assert res.status == "SUCCESS"
    assert res.iterations_used == 6
    action_types = [s.action_type for s in res.trace.steps]
    assert "TOOL_ERROR" in action_types
    assert "SELF_CORRECTION" in action_types
    assert "FINAL_ANSWER" in action_types

    # Pastikan transaksi tersimpan di SQLite & stok DPT berkurang 10 (320 -> 310)
    db = OperationalDatabase(db_path=db_file)
    assert db.get_inventory_item("INV_VAC_DPT_01")["quantity_available"] == 310
    shp = db.get_shipment_status("SHP-AGENT-001")
    assert shp["status"] == "ASSIGNED"
    assert shp["vehicle_id"] == "VEH_A1"


# ----------------------------------------------------------------------
# 5, 6, 7. OOD, NO_EVIDENCE, DAN NEAR-OOD PERMENKES 74/2016 (REAL M3)
# ----------------------------------------------------------------------


@pytest.mark.anyio
async def test_agent_scenario_05_06_07_ood_no_evidence_and_near_ood_real_m3(tmp_path, real_m3_retriever):
    # Skenario 5: OUT_OF_DOMAIN
    agent_ood, bridge_ood = _make_agent(
        tmp_path / "s05.db",
        _ReplayGeminiAdapter([
            lambda _i, _c: _resp_fc("search_policy_knowledge_base", {"query": "Bagaimana resep bumbu memasak ikan mas arsik khas Balige Danau Toba?"}),
            lambda _i, _c: _resp_text("Maaf, pertanyaan berada di luar domain."),
        ]),
        retriever=real_m3_retriever,
    )
    async with bridge_ood:
        res_ood = await agent_ood.run("Bagaimana resep bumbu memasak ikan mas arsik khas Balige Danau Toba?")
    assert res_ood.status == "ABSTAINED"
    assert res_ood.grounding_status == STATUS_OUT_OF_DOMAIN
    assert res_ood.verified_citations == []

    # Skenario 6: NO_EVIDENCE
    agent_ne, bridge_ne = _make_agent(
        tmp_path / "s06.db",
        _ReplayGeminiAdapter([
            lambda _i, _c: _resp_fc("search_policy_knowledge_base", {"query": "Bagaimana standar penyimpanannya?"}),
            lambda _i, _c: _resp_text("Tidak ada bukti cukup."),
        ]),
        retriever=real_m3_retriever,
    )
    async with bridge_ne:
        res_ne = await agent_ne.run("Bagaimana standar penyimpanannya?")
    assert res_ne.status == "ABSTAINED"
    assert res_ne.grounding_status == STATUS_INSUFFICIENT_EVIDENCE
    assert res_ne.verified_citations == []

    # Skenario 7: Near-OOD Permenkes 74/2016 (retriever real mengembalikan status OK sim 0.8745!)
    # Adapter LLM bahkan disimulasikan mencoba berhalusinasi nominal & sitasi -> agent_core WAJIB memblokir!
    agent_near, bridge_near = _make_agent(
        tmp_path / "s07.db",
        _ReplayGeminiAdapter([
            lambda _i, _c: _resp_fc(
                "search_policy_knowledge_base",
                {"query": "Berapa gaji dan tunjangan apoteker penanggung jawab di Puskesmas menurut Permenkes 74 Tahun 2016?"},
            ),
            lambda _i, _c: _resp_text(
                "Gaji apoteker adalah Rp 8.000.000 [CIT:DOC02_P001_C001|DOC02|1]."
            ),
        ]),
        retriever=real_m3_retriever,
    )
    async with bridge_near:
        res_near = await agent_near.run(
            "Berapa gaji dan tunjangan apoteker penanggung jawab di Puskesmas menurut Permenkes 74 Tahun 2016?"
        )
    assert res_near.status == "ABSTAINED"
    assert res_near.grounding_status == STATUS_INSUFFICIENT_EVIDENCE
    assert res_near.verified_citations == []
    assert "8.000.000" not in res_near.answer
    assert "tidak tersedia" in res_near.answer.lower() or "tidak ditemukan" in res_near.answer.lower()


# ----------------------------------------------------------------------
# 8. SITASI PALSU ATAU TIDAK TERDAFTAR DIBLOKIR
# ----------------------------------------------------------------------


@pytest.mark.anyio
async def test_agent_scenario_08_forged_citation_rejected(tmp_path):
    """Sitasi palsu/halaman salah memicu grounding warning dan ditolak bila tetap tidak valid."""
    adapter = _ReplayGeminiAdapter([
        lambda _i, _c: _resp_fc("search_policy_knowledge_base", {"query": "Standar suhu vaksin sensitif beku?"}),
        # Jawaban pertama mencantumkan sitasi palsu DOC99 Hal 999
        lambda _i, _c: _resp_text("Suhu vaksin 2-8°C [CIT:DOC99_P999_C001|DOC99|999]."),
        # Jawaban kedua juga tetap memakai halaman salah pada DOC06 -> pada max_iterations=3 harus ditolak INVALID_CITATION
        lambda _i, _c: _resp_text("Suhu vaksin 2-8°C [CIT:DOC06_P112_C001|DOC06|555]."),
    ])
    agent, bridge = _make_agent(tmp_path / "s08.db", adapter, max_iterations=3)
    async with bridge:
        res = await agent.run("Berapa standar suhu penyimpanan vaksin sensitif beku?")

    assert res.status == "INVALID_CITATION"
    assert res.grounding_status == STATUS_INVALID_CITATION
    assert res.verified_citations == []
    assert any(s.observation_status == "INVALID_CITATION" for s in res.trace.steps)


# ----------------------------------------------------------------------
# 9. KEGAGALAN GEMINI API (TIMEOUT, AUTH/KEY LEAK, RATE LIMIT, EMPTY)
# ----------------------------------------------------------------------


@pytest.mark.anyio
async def test_agent_scenario_09_gemini_api_failures_handled_without_key_leak(tmp_path):
    secret_key_marker = "sentinel-api-token-must-never-leak-3c"

    # 9a. Missing API key saat create_gemini_client dipanggil (tanpa llm_client)
    server = create_mcp_server(db_path=tmp_path / "s09_auth.db", retriever=_StubKBRetriever(), auto_seed=True)
    agent_no_key = SmartCareReActAgent(
        config=AgentConfig(gemini_api_key=None),
        mcp_bridge=MCPToolBridge(server=server),
    )
    res_no_key = await agent_no_key.run("Cek stok di Balige")
    assert res_no_key.status == "ERROR"
    assert res_no_key.error_code == "GEMINI_AUTH_ERROR"

    # 9b. Timeout Gemini API
    async def _slow_call(_i, _c):
        await asyncio.sleep(0.2)
        return _resp_text("terlambat")

    agent_to, bridge_to = _make_agent(
        tmp_path / "s09_to.db",
        _ReplayGeminiAdapter([_slow_call]),
        gemini_timeout_seconds=0.02,
        api_key=secret_key_marker,
    )
    async with bridge_to:
        res_to = await agent_to.run("Cek stok")
    assert res_to.status == "ERROR"
    assert res_to.error_code == "GEMINI_TIMEOUT"
    assert secret_key_marker not in res_to.answer

    # 9c. Rate limit / APIError dengan kebocoran key pada exception message -> harus ter-mask
    err_429 = genai_errors.ClientError(429, {"error": {"message": f"Rate limit hit for key {secret_key_marker}"}})
    agent_rl, bridge_rl = _make_agent(
        tmp_path / "s09_rl.db",
        _ReplayGeminiAdapter([lambda _i, _c: err_429]),
        api_key=secret_key_marker,
    )
    async with bridge_rl:
        res_rl = await agent_rl.run("Cek stok")
    assert res_rl.status == "ERROR"
    assert res_rl.error_code == "GEMINI_RATE_LIMIT"
    assert secret_key_marker not in res_rl.answer
    assert secret_key_marker not in str(res_rl.trace.to_dict())

    # 9d. Empty Gemini response
    agent_empty, bridge_empty = _make_agent(
        tmp_path / "s09_empty.db",
        _ReplayGeminiAdapter([lambda _i, _c: types.GenerateContentResponse(candidates=[])]),
    )
    async with bridge_empty:
        res_empty = await agent_empty.run("Cek stok")
    assert res_empty.status == "ERROR"
    assert res_empty.error_code == "GEMINI_EMPTY_RESPONSE"


# ----------------------------------------------------------------------
# 10. KEGAGALAN MCP SERVER (CONNECTION & TRANSPORT)
# ----------------------------------------------------------------------


@pytest.mark.anyio
async def test_agent_scenario_10_mcp_server_failures(tmp_path):
    # 10a. Kegagalan koneksi ke server path yang tidak ada
    bad_bridge = MCPToolBridge(script_path=tmp_path / "missing_server.py", python_cmd=sys.executable)
    agent_conn = SmartCareReActAgent(
        config=AgentConfig(gemini_api_key="dummy-unused"),
        mcp_bridge=bad_bridge,
        llm_client=_ReplayGeminiAdapter([lambda _i, _c: _resp_text("tidak boleh dicapai")]),
    )
    res_conn = await agent_conn.run("Cek stok Balige")
    assert res_conn.status == "ERROR"
    assert res_conn.error_code == "MCP_CONNECTION_ERROR"

    # 10b. Kegagalan transport di tengah pemanggilan tool -> agen tidak boleh mengarang hasil sukses
    adapter = _ReplayGeminiAdapter([
        lambda _i, _c: _resp_fc("check_inventory_stock", {"facility": "FAC_S0_BALIGE"}),
        lambda _i, _c: _resp_text("Stok DPT ada 500 vial."),  # Percobaan halusinasi meski MCP putus
    ])
    agent_tr, bridge_tr = _make_agent(tmp_path / "s10_tr.db", adapter)
    async with bridge_tr:
        class _BrokenCallClient:
            async def call_tool(self, *args, **kwargs):
                raise ConnectionResetError("MCP stdio pipe broken")

            async def __aexit__(self, *args):
                return None

        bridge_tr._client = _BrokenCallClient()  # type: ignore[assignment]
        res_tr = await agent_tr.run("Periksa stok di Balige.")

    assert res_tr.status == "ABSTAINED"
    assert "500 vial" not in res_tr.answer
    assert res_tr.trace.steps[0].observation_status == "TRANSPORT_ERROR"


# ----------------------------------------------------------------------
# 11. BATAS MAKSIMUM ITERASI
# ----------------------------------------------------------------------


@pytest.mark.anyio
async def test_agent_scenario_11_max_iterations_prevents_infinite_loop(tmp_path):
    # Model terus memanggil tool berbeda/valid berulang tanpa akhir
    adapter = _ReplayGeminiAdapter([
        lambda _i, _c: _resp_fc("check_inventory_stock", {"facility": "FAC_S0_BALIGE"}),
        lambda _i, _c: _resp_fc("optimize_delivery_route", {"origin_node": "S0", "destination_node": "S1"}),
        lambda _i, _c: _resp_fc("get_shipment_status", {"shipment_id": "SHP-SIM-0001"}),
        lambda _i, _c: _resp_text("Tidak boleh tercapai bila max_iterations=3"),
    ])
    agent, bridge = _make_agent(tmp_path / "s11.db", adapter, max_iterations=3)
    async with bridge:
        res = await agent.run("Periksa seluruh informasi sistem")

    assert res.status == "MAX_ITERATIONS_REACHED"
    assert res.error_code == "MAX_ITERATIONS_REACHED"
    assert res.iterations_used == 3
    assert res.trace.final_status == "MAX_ITERATIONS_REACHED"


# ----------------------------------------------------------------------
# 12. PRIVATE THOUGHT TIDAK MASUK JAWABAN MAUPUN AGENTTRACE
# ----------------------------------------------------------------------


@pytest.mark.anyio
async def test_agent_scenario_12_private_thought_never_leaks(tmp_path):
    secret_cot = "PRIVATE_INTERNAL_COT_DO_NOT_SHOW_998877"
    adapter = _ReplayGeminiAdapter([
        lambda _i, _c: _resp_fc(
            "check_inventory_stock",
            {"facility": "FAC_S0_BALIGE", "item_query": "Vaksin"},
            thought_secret=secret_cot,
        ),
        lambda _i, _c: _resp_text(
            "Stok vaksin tersedia di Balige sesuai data simulasi.",
            thought_secret=secret_cot,
        ),
    ])
    agent, bridge = _make_agent(tmp_path / "s12.db", adapter)
    async with bridge:
        res = await agent.run("Periksa stok vaksin di Balige")

    assert res.status == "SUCCESS"
    # Pastikan include_thoughts=False selalu dikirim ke Gemini
    assert adapter.calls[0]["config"].thinking_config.include_thoughts is False
    # Pastikan part.thought tidak pernah masuk ke answer, trace, maupun riwayat contents
    assert secret_cot not in res.answer
    assert secret_cot not in str(res.trace.to_dict())
    for c in adapter.calls[1]["contents"]:
        for p in getattr(c, "parts", []) or []:
            assert getattr(p, "thought", False) is not True
            if getattr(p, "text", None):
                assert secret_cot not in p.text


# ----------------------------------------------------------------------
# 14. PERMINTAAN PEMERIKSAAN SAJA TIDAK MEMBUAT PESANAN
# ----------------------------------------------------------------------


@pytest.mark.anyio
async def test_agent_scenario_14_read_only_query_cannot_create_order(tmp_path):
    """Permintaan pemeriksaan/rekomendasi saja memblokir `create_distribution_order` walau model memintanya."""
    db_file = tmp_path / "s14.db"
    adapter = _ReplayGeminiAdapter([
        lambda _i, _c: _resp_fc("check_inventory_stock", {"facility": "FAC_S0_BALIGE", "item_query": "DPT"}),
        # Simulasi LLM mencoba memanggil create_distribution_order padahal user hanya minta cek stok & rute
        lambda _i, _c: _resp_fc(
            "create_distribution_order",
            {
                "origin_facility": "FAC_S0_BALIGE",
                "destination_facility": "FAC_S1_PORSEA",
                "items": [{"item_id": "INV_VAC_DPT_01", "quantity": 10}],
            },
        ),
        lambda _i, _c: _resp_text("Berikut hasil pemeriksaan stok DPT di Balige (data simulasi), tanpa pembuatan pesanan."),
    ])
    agent, bridge = _make_agent(db_file, adapter)
    async with bridge:
        res = await agent.run("Tolong cek dan periksa stok vaksin DPT di Balige serta rekomendasi ke RSUD Porsea.")

    assert res.status == "SUCCESS"
    # Verifikasi SQLite tidak bermutasi (tetap 3 shipment seed & stok DPT utuh 320)
    db = OperationalDatabase(db_path=db_file)
    assert db.get_table_counts()["shipments"] == 3
    assert db.get_inventory_item("INV_VAC_DPT_01")["quantity_available"] == 320
    assert any(
        s.tool_name == "create_distribution_order" and "read-only" in s.observation_summary.lower()
        for s in res.trace.steps
    )


@pytest.mark.anyio
async def test_agent_review_fixes_negated_order_filename_citation_mixed_rag_and_trace_masking(
    tmp_path, real_m3_retriever
):
    """Regresi final review: negasi order, sitasi nama file DOCxx_..., RAG gagal di mixed-tool, & masking trace."""
    db_file = tmp_path / "review_fixes.db"
    sentinel_secret = "direct-agent-secret-token-xyz"

    # 1. Negasi eksplisit ('Jangan buat pesanan...') tetap memblokir create_distribution_order
    adapter_neg = _ReplayGeminiAdapter([
        lambda _i, _c: _resp_fc("check_inventory_stock", {"facility": "FAC_S0_BALIGE", "item_query": "DPT"}),
        lambda _i, _c: _resp_fc(
            "create_distribution_order",
            {
                "origin_facility": "FAC_S0_BALIGE",
                "destination_facility": "FAC_S1_PORSEA",
                "items": [{"item_id": "INV_VAC_DPT_01", "quantity": 5}],
            },
        ),
        lambda _i, _c: _resp_text("Stok DPT di Balige tersedia 320 vial (data simulasi), tanpa pembuatan pesanan."),
    ])
    agent_neg, bridge_neg = _make_agent(db_file, adapter_neg)
    async with bridge_neg:
        res_neg = await agent_neg.run("Jangan buat pesanan dulu, cukup periksa stok vaksin DPT di Balige.")
    assert res_neg.status == "SUCCESS"
    assert OperationalDatabase(db_path=db_file).get_table_counts()["shipments"] == 3
    assert any(
        s.tool_name == "create_distribution_order" and s.observation_status == "BUSINESS_ERROR"
        for s in res_neg.trace.steps
    )

    # 2. Halusinasi sitasi bebas memakai nama file 'DOC06_Modul... halaman 999' tanpa [CIT:...] -> diblokir
    adapter_fname = _ReplayGeminiAdapter([
        lambda _i, _c: _resp_fc("search_policy_knowledge_base", {"query": "suhu penyimpanan vaksin sensitif beku?"}),
        lambda _i, _c: _resp_text("Menurut DOC06_Modul_Pelatihan_Imunisasi.pdf halaman 999, suhu 2-8°C."),
        lambda _i, _c: _resp_text("Menurut DOC06_Modul_Pelatihan_Imunisasi.pdf halaman 888, suhu 2-8°C."),
    ])
    agent_fn, bridge_fn = _make_agent(tmp_path / "fn_cit.db", adapter_fname, max_iterations=3)
    async with bridge_fn:
        res_fn = await agent_fn.run("Berapa suhu penyimpanan vaksin sensitif beku?")
    assert res_fn.status == "INVALID_CITATION"
    assert res_fn.grounding_status == STATUS_INVALID_CITATION

    # 3. Mixed tool: DB berhasil + argumen berisi rahasia + RAG near-OOD gagal
    adapter_mix = _ReplayGeminiAdapter([
        lambda _i, _c: _resp_fc("check_inventory_stock", {"facility": "FAC_S0_BALIGE", "item_query": "Vaksin"}),
        lambda _i, _c: _resp_fc("optimize_delivery_route", {"origin_node": sentinel_secret, "destination_node": "S1"}),
        lambda _i, _c: _resp_fc(
            "search_policy_knowledge_base",
            {"query": "Berapa gaji dan tunjangan apoteker penanggung jawab di Puskesmas menurut Permenkes 74 Tahun 2016?"},
        ),
        lambda _i, _c: _resp_text(f"Stok vaksin Balige tersedia 3 jenis (token={sentinel_secret})."),
    ])
    agent_mix, bridge_mix = _make_agent(
        tmp_path / "mix.db",
        adapter_mix,
        retriever=real_m3_retriever,
        api_key=sentinel_secret,
    )
    async with bridge_mix:
        res_mix = await agent_mix.run(
            "Periksa stok vaksin di Balige dan berapa gaji apoteker menurut Permenkes 74 Tahun 2016?"
        )
    assert res_mix.status == "SUCCESS"
    assert "DATA SIMULASI" in res_mix.answer
    assert "Catatan Keterbatasan Knowledge Base" in res_mix.answer
    assert sentinel_secret not in res_mix.answer
    assert sentinel_secret not in str(res_mix.trace.to_dict())
