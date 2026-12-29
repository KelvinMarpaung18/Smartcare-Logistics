"""
Pengujian Protokol MCP Client <-> FastMCP Server (Tahap 2 - Bagian D).

Menguji seluruh 6 MCP tools melalui `fastmcp.Client` (baik in-memory MCP transport
maupun subprocess `PythonStdioTransport` nyata), mencakup:
A. Discovery & Schema (`list_tools`)
B. Kasus berhasil & gagal seluruh 6 tools
C. Integrasi nyata dengan M1 (`search.py`), M2 (`solver.py`), dan M3 (`retriever.py`)
D. Integritas database, rollback transaksi, foreign key, dan persistensi
E. Error handling (parameter hilang, tipe salah, ID tidak ditemukan, stok kurang,
   pelanggaran cold-chain, kelebihan kapasitas muatan, query OOD/NO_EVIDENCE, dan masking error)
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastmcp import Client
from fastmcp.client.transports import PythonStdioTransport

from smartcare_logistics.database import OperationalDatabase
from smartcare_logistics.knowledge_base.config import CHROMA_DB_DIR, LEXICAL_INDEX_DIR
from smartcare_logistics.knowledge_base.retriever import KnowledgeBaseRetriever
from smartcare_logistics.mcp_server import MCPToolErrorPayload, create_mcp_server
from smartcare_logistics.search import (
    GRAPH,
    a_star_search,
    compute_admissible_heuristic,
    uniform_cost_search,
)

EXPECTED_TOOLS = {
    "check_inventory_stock",
    "get_shipment_status",
    "create_distribution_order",
    "optimize_delivery_route",
    "allocate_coldchain_fleet",
    "search_policy_knowledge_base",
}


class _StubKnowledgeRetriever:
    """Stub retriever ringan untuk unit test MCP agar tidak selalu memuat bobot 1.1 GB pada kasus non-M3."""

    def search(
        self, query: str, mode: str = "hybrid", top_k: int = 5, where_filter=None
    ):
        q_low = query.lower()
        if "ikan mas" in q_low or "piala dunia" in q_low:
            return {
                "query": query,
                "mode": mode,
                "status": "OUT_OF_DOMAIN",
                "is_out_of_domain": True,
                "rejected": True,
                "has_sufficient_evidence": False,
                "rejection_reason": "Di luar domain korpus logistik kesehatan.",
                "top_similarity": 0.78,
                "latency_ms": 5.0,
                "results": [],
            }
        if "standar penyimpanannya" in q_low:
            return {
                "query": query,
                "mode": mode,
                "status": "NO_EVIDENCE",
                "is_out_of_domain": False,
                "rejected": True,
                "has_sufficient_evidence": False,
                "rejection_reason": "Bukti tidak cukup.",
                "top_similarity": 0.81,
                "latency_ms": 5.0,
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
            "top_similarity": 0.90,
            "latency_ms": 10.0,
            "results": [
                {
                    "chunk_id": "DOC06_P137_C001",
                    "text": "Penyimpanan vaksin sensitif beku pada suhu 2°C - 8°C.",
                    "rrf_score": 0.98,
                    "dense_similarity": 0.90,
                    "bm25_score": 25.0,
                    "metadata": {
                        "document_id": "DOC06",
                        "file_name": "DOC06_Modul_Pelatihan_Imunisasi.pdf",
                        "title": "Modul Pelatihan Imunisasi",
                        "page_start": 137,
                    },
                }
            ],
        }


@pytest.fixture
def mcp_env(tmp_path):
    """Membangun FastMCP Server terisolasi dengan database SQLite di tmp_path."""
    db_file = tmp_path / "mcp_test.db"
    server = create_mcp_server(
        db_path=db_file, retriever=_StubKnowledgeRetriever(), auto_seed=True
    )
    return server, db_file


@pytest.fixture(scope="module")
def real_kb_retriever():
    """Memuat KnowledgeBaseRetriever M3 nyata sekali per modul untuk pengujian integrasi penuh."""
    if not (CHROMA_DB_DIR.exists() and (LEXICAL_INDEX_DIR / "bm25_index.pkl").exists()):
        pytest.skip("Indeks ChromaDB/BM25 lokal belum dibangun.")
    return KnowledgeBaseRetriever()


# ----------------------------------------------------------------------
# A. PENGUJIAN DISCOVERY & SCHEMA TOOLS MELALUI MCP CLIENT
# ----------------------------------------------------------------------


@pytest.mark.anyio
async def test_mcp_client_tool_discovery_and_schemas(mcp_env):
    server, _ = mcp_env
    async with Client(server) as client:
        tools = await client.list_tools()
        discovered_names = {t.name for t in tools}
        assert discovered_names == EXPECTED_TOOLS

        for t in tools:
            assert t.description and len(t.description.strip()) > 20
            schema = t.input_schema
            assert isinstance(schema, dict)
            assert schema.get("type") == "object"
            assert "properties" in schema

        by_name = {t.name: t for t in tools}
        assert "shipment_id" in by_name["get_shipment_status"].input_schema.get(
            "required", []
        )
        assert set(
            by_name["create_distribution_order"].input_schema.get("required", [])
        ) >= {
            "origin_facility",
            "destination_facility",
            "items",
        }
        assert set(
            by_name["optimize_delivery_route"].input_schema.get("required", [])
        ) >= {
            "origin_node",
            "destination_node",
        }
        assert "destination_facilities" in by_name[
            "allocate_coldchain_fleet"
        ].input_schema.get("required", [])
        assert "query" in by_name["search_policy_knowledge_base"].input_schema.get(
            "required", []
        )


# ----------------------------------------------------------------------
# B. PENGUJIAN FUNGSIONAL & ERROR HANDLING 6 TOOLS VIA MCP CLIENT
# ----------------------------------------------------------------------


@pytest.mark.anyio
async def test_mcp_check_inventory_stock_success_and_failures(mcp_env):
    server, _ = mcp_env
    async with Client(server) as client:
        # Sukses: cek vaksin di Balige
        res = await client.call_tool(
            "check_inventory_stock",
            {
                "facility": "FAC_S0_BALIGE",
                "item_query": "Vaksin",
                "cold_chain_only": True,
            },
        )
        assert not res.is_error
        data = res.data
        assert data["ok"] is True
        assert data["is_simulation_data"] is True
        assert data["total_items"] >= 3
        for item in data["items"]:
            assert item["facility_id"] == "FAC_S0_BALIGE"
            assert item["requires_cold_chain"] is True
            assert "batch_number" in item and "expiry_date" in item

        # Isolasi fasilitas: cek di Porsea hanya mengembalikan stok Porsea
        res_porsea = await client.call_tool(
            "check_inventory_stock",
            {"facility": "RSUD_Porsea"},
        )
        assert res_porsea.data["ok"] is True
        assert all(
            i["facility_id"] == "FAC_S1_PORSEA" for i in res_porsea.data["items"]
        )

        # Gagal: fasilitas tidak ditemukan
        res_bad_fac = await client.call_tool(
            "check_inventory_stock",
            {"facility": "FAC_TIDAK_ADA"},
        )
        assert res_bad_fac.data["ok"] is False
        assert res_bad_fac.data["error_code"] == "FACILITY_NOT_FOUND"

        # Sukses: pencarian parsial SKU 'VAC-DPT' menemukan 'VAC-DPT-HB'
        res_partial_sku = await client.call_tool(
            "check_inventory_stock",
            {"facility": "FAC_S0_BALIGE", "item_query": "VAC-DPT"},
        )
        assert not res_partial_sku.is_error
        assert res_partial_sku.data["ok"] is True
        assert res_partial_sku.data["total_items"] == 1
        assert res_partial_sku.data["items"][0]["item_id"] == "INV_VAC_DPT_01"
        assert res_partial_sku.data["items"][0]["sku"] == "VAC-DPT-HB"

        # Gagal: item tidak tersedia di fasilitas yang diminta (stok Balige tidak bocor ke Porsea)
        res_bad_item = await client.call_tool(
            "check_inventory_stock",
            {"facility": "RSUD_Porsea", "item_query": "VAC-OPV-01"},
        )
        assert res_bad_item.data["ok"] is False
        assert res_bad_item.data["error_code"] == "ITEM_NOT_FOUND"


@pytest.mark.anyio
async def test_mcp_get_shipment_status_success_and_failures(mcp_env):
    server, _ = mcp_env
    async with Client(server) as client:
        res_ok = await client.call_tool(
            "get_shipment_status", {"shipment_id": "SHP-SIM-0002"}
        )
        assert not res_ok.is_error
        data = res_ok.data
        assert data["ok"] is True
        shp = data["shipment"]
        assert shp["shipment_id"] == "SHP-SIM-0002"
        assert shp["shipment_status"] == "DELIVERED"
        assert shp["origin"]["facility_id"] == "FAC_S0_BALIGE"
        assert shp["destination"]["facility_id"] == "FAC_HKBP_BALIGE"
        assert shp["vehicle"]["vehicle_id"] == "VEH_A1"
        assert shp["has_temp_excursion"] is True
        assert len(shp["items"]) == 2

        # Gagal: shipment ID tidak ada
        res_nf = await client.call_tool(
            "get_shipment_status", {"shipment_id": "SHP-NONEXISTENT"}
        )
        assert res_nf.data["ok"] is False
        assert res_nf.data["error_code"] == "SHIPMENT_NOT_FOUND"

        # Gagal schema: parameter wajib tidak diberikan
        res_missing = await client.call_tool(
            "get_shipment_status", {}, raise_on_error=False
        )
        assert res_missing.is_error is True


@pytest.mark.anyio
async def test_mcp_create_distribution_order_integrity_and_validations(mcp_env):
    server, db_file = mcp_env
    async with Client(server) as client:
        # 1. Kasus berhasil: multi-item (1 cold-chain + 1 reguler) ke RSUD Porsea memakai VEH_VB
        res_ok = await client.call_tool(
            "create_distribution_order",
            {
                "origin_facility": "FAC_S0_BALIGE",
                "destination_facility": "FAC_S1_PORSEA",
                "vehicle_id": "VEH_VB",
                "priority_level": "URGENT",
                "shipment_id": "SHP-MCP-001",
                "items": [
                    {"item_id": "INV_VAC_DPT_01", "quantity": 20},
                    {"item_id": "INV_MED_RL_01", "quantity": 10},
                ],
                "notes": "Uji order MCP",
            },
        )
        assert not res_ok.is_error
        payload = res_ok.data
        assert payload["ok"] is True
        assert payload["shipment"]["shipment_id"] == "SHP-MCP-001"
        assert payload["shipment"]["status"] == "ASSIGNED"
        assert payload["shipment"]["planned_route"] == "S0 -> S1"
        assert payload["shipment"]["total_distance_km"] == 19.0
        assert payload["total_estimated_weight_kg"] == pytest.approx(
            20 * 0.08 + 10 * 0.55
        )

        # Verifikasi persistensi setelah koneksi dibuka ulang dari disk
        reopened_db = OperationalDatabase(db_path=db_file)
        assert (
            reopened_db.get_inventory_item("INV_VAC_DPT_01")["quantity_available"]
            == 300
        )
        assert (
            reopened_db.get_inventory_item("INV_MED_RL_01")["quantity_available"] == 590
        )
        assert reopened_db.get_vehicle("VEH_VB")["status"] == "ASSIGNED"
        conn = reopened_db.get_connection()
        try:
            assert conn.execute("PRAGMA foreign_keys;").fetchone()[0] == 1
        finally:
            conn.close()

        # 2. Gagal: pelanggaran cold-chain (vaksin di Ambulance_02 General VEH_A2)
        res_cc = await client.call_tool(
            "create_distribution_order",
            {
                "origin_facility": "FAC_S0_BALIGE",
                "destination_facility": "FAC_S1_PORSEA",
                "vehicle_id": "VEH_A2",
                "items": [{"item_id": "INV_VAC_CAMPAK_01", "quantity": 5}],
            },
        )
        assert res_cc.data["ok"] is False
        assert res_cc.data["error_code"] == "COLD_CHAIN_VIOLATION"
        assert (
            reopened_db.get_inventory_item("INV_VAC_CAMPAK_01")["quantity_available"]
            == 240
        )

        # 3. Gagal: rentang suhu tidak kompatibel (OPV -25..-15C di VEH_A1 +2..+8C)
        res_temp = await client.call_tool(
            "create_distribution_order",
            {
                "origin_facility": "FAC_S0_BALIGE",
                "destination_facility": "FAC_S1_PORSEA",
                "vehicle_id": "VEH_A1",
                "items": [{"item_id": "INV_VAC_OPV_01", "quantity": 5}],
            },
        )
        assert res_temp.data["ok"] is False
        assert res_temp.data["error_code"] == "TEMPERATURE_RANGE_INCOMPATIBLE"

        # 4. Gagal: melebihi kapasitas muatan (500 kg > max_payload_kg 450 kg pada VEH_A1)
        res_cap = await client.call_tool(
            "create_distribution_order",
            {
                "origin_facility": "FAC_S0_BALIGE",
                "destination_facility": "FAC_S1_PORSEA",
                "vehicle_id": "VEH_A1",
                "items": [
                    {
                        "item_id": "INV_MED_EPI_01",
                        "quantity": 10,
                        "estimated_unit_weight_kg": 50.0,
                    }
                ],
            },
        )
        assert res_cap.data["ok"] is False
        assert res_cap.data["error_code"] == "PAYLOAD_CAPACITY_EXCEEDED"
        assert (
            reopened_db.get_inventory_item("INV_MED_EPI_01")["quantity_available"]
            == 150
        )
        assert reopened_db.get_vehicle("VEH_A1")["status"] == "AVAILABLE"

        # 5. Gagal stok kurang pada item ke-2 -> rollback penuh (item ke-1 tidak berkurang)
        res_stock = await client.call_tool(
            "create_distribution_order",
            {
                "origin_facility": "FAC_S0_BALIGE",
                "destination_facility": "FAC_PKM_LAGUBOTI",
                "vehicle_id": "VEH_A1",
                "items": [
                    {"item_id": "INV_VAC_CAMPAK_01", "quantity": 10},
                    {"item_id": "INV_VAC_DPT_01", "quantity": 999},
                ],
            },
        )
        assert res_stock.data["ok"] is False
        assert res_stock.data["error_code"] == "INSUFFICIENT_STOCK"
        assert (
            reopened_db.get_inventory_item("INV_VAC_CAMPAK_01")["quantity_available"]
            == 240
        )
        assert reopened_db.get_vehicle("VEH_A1")["status"] == "AVAILABLE"

        # 6. Gagal asal == tujuan
        res_same = await client.call_tool(
            "create_distribution_order",
            {
                "origin_facility": "FAC_S0_BALIGE",
                "destination_facility": "FAC_S0_BALIGE",
                "items": [{"item_id": "INV_MED_EPI_01", "quantity": 1}],
            },
        )
        assert res_same.data["ok"] is False
        assert res_same.data["error_code"] == "SAME_ORIGIN_DESTINATION"

        # 7. Gagal validasi schema: items kosong & tipe data quantity salah
        res_empty_items = await client.call_tool(
            "create_distribution_order",
            {
                "origin_facility": "FAC_S0_BALIGE",
                "destination_facility": "FAC_S1_PORSEA",
                "items": [],
            },
            raise_on_error=False,
        )
        assert res_empty_items.is_error is True

        res_bad_type = await client.call_tool(
            "create_distribution_order",
            {
                "origin_facility": "FAC_S0_BALIGE",
                "destination_facility": "FAC_S1_PORSEA",
                "items": [{"item_id": "INV_MED_EPI_01", "quantity": "sepuluh"}],
            },
            raise_on_error=False,
        )
        assert res_bad_type.is_error is True

        # 8. Gagal: shipment_id whitespace-only atau string kosong ditolak
        for bad_shp_id in ("", "   "):
            res_ws = await client.call_tool(
                "create_distribution_order",
                {
                    "origin_facility": "FAC_S0_BALIGE",
                    "destination_facility": "FAC_S1_PORSEA",
                    "shipment_id": bad_shp_id,
                    "items": [{"item_id": "INV_MED_EPI_01", "quantity": 1}],
                },
            )
            assert res_ws.data["ok"] is False
            assert res_ws.data["error_code"] == "INVALID_SHIPMENT_ID"

        # 9. Gagal: item vaksin/cold-chain tanpa vehicle_id (baik dry_run=True maupun False)
        for bad_vehicle in (None, "", "   "):
            for dry_flag in (True, False):
                res_no_veh = await client.call_tool(
                    "create_distribution_order",
                    {
                        "origin_facility": "FAC_S0_BALIGE",
                        "destination_facility": "FAC_S1_PORSEA",
                        "vehicle_id": bad_vehicle,
                        "dry_run": dry_flag,
                        "items": [{"item_id": "INV_VAC_DPT_01", "quantity": 5}],
                    },
                )
                assert res_no_veh.data["ok"] is False
                assert res_no_veh.data["error_code"] == "COLD_CHAIN_VEHICLE_REQUIRED"
        assert (
            reopened_db.get_inventory_item("INV_VAC_DPT_01")["quantity_available"]
            == 300
        )


# ----------------------------------------------------------------------
# C. PENGUJIAN INTEGRASI M1, M2, DAN M3 MELALUI MCP CLIENT
# ----------------------------------------------------------------------


@pytest.mark.anyio
async def test_mcp_optimize_delivery_route_reuses_m1(mcp_env):
    server, _ = mcp_env
    async with Client(server) as client:
        res = await client.call_tool(
            "optimize_delivery_route",
            {"origin_node": "S0", "destination_node": "S6", "algorithm": "both"},
        )
        assert not res.is_error
        data = res.data
        assert data["ok"] is True

        # Cocokkan langsung dengan pemanggilan algoritma M1 sumber
        ucs_path, ucs_cost, ucs_exp = uniform_cost_search(GRAPH, "S0", "S6")
        astar_path, astar_cost, astar_exp = a_star_search(
            GRAPH, "S0", "S6", compute_admissible_heuristic(GRAPH, "S6")
        )
        assert data["details"]["ucs"]["path"] == ucs_path
        assert data["details"]["ucs"]["total_distance_km"] == round(ucs_cost, 2)
        assert data["details"]["ucs"]["nodes_explored"] == ucs_exp
        assert data["details"]["astar"]["path"] == astar_path
        assert data["details"]["astar"]["total_distance_km"] == round(astar_cost, 2)
        assert data["details"]["astar"]["nodes_explored"] == astar_exp
        assert data["comparison"]["cost_identical"] is True

        # Resolusi melalui facility_code SQLite
        res_fac = await client.call_tool(
            "optimize_delivery_route",
            {
                "origin_node": "S0_Balige_Hub",
                "destination_node": "RSUD_Porsea",
                "algorithm": "astar",
            },
        )
        assert res_fac.data["ok"] is True
        assert res_fac.data["recommended_route"]["path"] == ["S0", "S1"]
        assert res_fac.data["recommended_route"]["total_distance_km"] == 19.0

        # Node tidak valid
        res_bad = await client.call_tool(
            "optimize_delivery_route",
            {"origin_node": "S0", "destination_node": "S99"},
        )
        assert res_bad.data["ok"] is False
        assert res_bad.data["error_code"] == "INVALID_NODE"


@pytest.mark.anyio
async def test_mcp_allocate_coldchain_fleet_reuses_m2(mcp_env):
    server, _ = mcp_env
    async with Client(server) as client:
        # Sesi 1: 4 Faskes Toba (RSUD Porsea 2-8C 350kg, RSU HKBP Balige 2-8C 300kg,
        # PKM Tandang Buhit OPV beku 180kg, PKM Laguboti suhu ruang 220kg)
        res_s1 = await client.call_tool(
            "allocate_coldchain_fleet",
            {
                "destination_facilities": [
                    "RSUD_Porsea",
                    "RSU_HKBP_Balige",
                    "Puskesmas_Tandang_Buhit",
                    "Puskesmas_Laguboti",
                ],
                "cold_chain_required_facilities": ["RSUD_Porsea", "RSU_HKBP_Balige"],
                "deep_freeze_required_facilities": ["Puskesmas_Tandang_Buhit"],
                "required_payload_kg": {
                    "RSUD_Porsea": 350.0,
                    "RSU_HKBP_Balige": 300.0,
                    "Puskesmas_Tandang_Buhit": 180.0,
                    "Puskesmas_Laguboti": 220.0,
                },
            },
        )
        assert not res_s1.is_error
        data_s1 = res_s1.data
        assert data_s1["ok"] is True
        assert data_s1["allocated"] is True
        amap1 = data_s1["assignments_map"]
        assert len(amap1) == 4
        assert len(set(amap1.values())) == 4
        # ColdChain_Van_A hanya untuk muatan beku; Ambulance_02 tidak boleh membawa cold-chain
        assert amap1["Puskesmas_Tandang_Buhit"] == "ColdChain_Van_A (DeepFreezer)"
        assert amap1["Puskesmas_Laguboti"] == "Ambulance_02 (General)"
        assert amap1["RSUD_Porsea"] in (
            "Ambulance_01 (ColdChain)",
            "ColdChain_Van_B (StandardCold)",
        )
        assert amap1["RSU_HKBP_Balige"] in (
            "Ambulance_01 (ColdChain)",
            "ColdChain_Van_B (StandardCold)",
        )
        assert data_s1["solver_stats"]["nodes_expanded"] >= 1

        # Sesi 2: 3 Puskesmas Toba (PKM Porsea 2-8C 180kg, PKM Soposurung 2-8C 160kg, PKM Parsoburan suhu ruang 240kg)
        res_s2 = await client.call_tool(
            "allocate_coldchain_fleet",
            {
                "destination_facilities": [
                    "Puskesmas_Porsea",
                    "Puskesmas_Soposurung",
                    "Puskesmas_Parsoburan",
                ],
                "cold_chain_required_facilities": [
                    "Puskesmas_Porsea",
                    "Puskesmas_Soposurung",
                ],
                "required_payload_kg": {
                    "Puskesmas_Porsea": 180.0,
                    "Puskesmas_Soposurung": 160.0,
                    "Puskesmas_Parsoburan": 240.0,
                },
            },
        )
        assert not res_s2.is_error
        data_s2 = res_s2.data
        assert data_s2["ok"] is True
        assert data_s2["allocated"] is True
        amap2 = data_s2["assignments_map"]
        assert len(amap2) == 3
        assert len(set(amap2.values())) == 3
        assert amap2["Puskesmas_Porsea"] in (
            "Ambulance_01 (ColdChain)",
            "ColdChain_Van_B (StandardCold)",
        )
        assert amap2["Puskesmas_Soposurung"] in (
            "Ambulance_01 (ColdChain)",
            "ColdChain_Van_B (StandardCold)",
        )

        # Kasus gagal: over-constrained (4 fasilitas tetapi hanya 2 armada kandidat)
        res_unsat = await client.call_tool(
            "allocate_coldchain_fleet",
            {
                "destination_facilities": [
                    "RSUD_Porsea",
                    "RSU_HKBP_Balige",
                    "Puskesmas_Tandang_Buhit",
                    "Puskesmas_Laguboti",
                ],
                "candidate_vehicles": [
                    "Ambulance_01 (ColdChain)",
                    "Ambulance_02 (General)",
                ],
            },
        )
        assert res_unsat.data["ok"] is False
        assert res_unsat.data["allocated"] is False
        assert res_unsat.data["status"] == "UNSATISFIABLE"


@pytest.mark.anyio
async def test_mcp_allocate_coldchain_fleet_remediation_validations(mcp_env):
    """Memastikan remedi validasi pada allocate_coldchain_fleet berjalan ketat dengan armada T02."""
    server, db_file = mcp_env
    db = OperationalDatabase(db_path=db_file)
    # Set VEH_A1 ke MAINTENANCE dan VEH_VA ke IN_TRANSIT untuk menguji penyaringan status
    with db.transaction() as conn:
        conn.execute(
            "UPDATE vehicles SET status = 'MAINTENANCE' WHERE vehicle_id = 'VEH_A1'"
        )
        conn.execute(
            "UPDATE vehicles SET status = 'IN_TRANSIT' WHERE vehicle_id = 'VEH_VA'"
        )

    async with Client(server) as client:
        # 1. Kendaraan tidak dikenal di candidate_vehicles ditolak (tanpa kendaraan dummy)
        res_unknown = await client.call_tool(
            "allocate_coldchain_fleet",
            {
                "destination_facilities": ["RSUD_Porsea"],
                "candidate_vehicles": ["Armada_Fiktif_99"],
            },
        )
        assert res_unknown.data["ok"] is False
        assert res_unknown.data["error_code"] == "UNKNOWN_VEHICLE"

        # 2. Kendaraan IN_TRANSIT (VEH_VA) & MAINTENANCE (VEH_A1) tidak boleh dipakai walau disebut di candidate_vehicles
        res_unavail = await client.call_tool(
            "allocate_coldchain_fleet",
            {
                "destination_facilities": ["RSUD_Porsea"],
                "candidate_vehicles": ["VEH_VA", "VEH_A1"],
                "only_available_vehicles": True,
            },
        )
        assert res_unavail.data["ok"] is False
        assert res_unavail.data["status"] == "UNSATISFIABLE"
        assert res_unavail.data["error_code"] == "NO_AVAILABLE_VEHICLES"
        assert (
            "ColdChain_Van_A (DeepFreezer) (IN_TRANSIT)"
            in res_unavail.data["excluded_unavailable_vehicles"]
        )
        assert (
            "Ambulance_01 (ColdChain)"
            in res_unavail.data["excluded_maintenance_vehicles"]
        )

        # 3. Campuran 1 available + 1 IN_TRANSIT untuk 2 faskes -> VEH_VA disaring, CSP mengembalikan UNSATISFIABLE
        res_partial_unavail = await client.call_tool(
            "allocate_coldchain_fleet",
            {
                "destination_facilities": ["RSUD_Porsea", "RSU_HKBP_Balige"],
                "candidate_vehicles": ["VEH_VB", "VEH_VA"],
                "only_available_vehicles": True,
            },
        )
        assert res_partial_unavail.data["ok"] is False
        assert res_partial_unavail.data["status"] == "UNSATISFIABLE"
        assert res_partial_unavail.data["error_code"] == "NO_LEGAL_ALLOCATION"

        # 4. Normalisasi fasilitas lintas format (facility_code, facility_id, graph_node) & forbidden_assignments
        res_norm = await client.call_tool(
            "allocate_coldchain_fleet",
            {
                "destination_facilities": ["RSUD_Porsea", "FAC_PKM_LAGUBOTI"],
                "cold_chain_required_facilities": ["FAC_S1_PORSEA"],
                "required_payload_kg": {"S1": 600.0},
                "forbidden_assignments": {"S5": ["VEH_A2"]},
                "only_available_vehicles": True,
            },
        )
        # VEH_A1=MAINTENANCE, VEH_VA=IN_TRANSIT, VEH_A2 dilarang di Laguboti (S5) & Porsea (cold-chain) -> hanya VEH_VB -> UNSATISFIABLE!
        assert res_norm.data["ok"] is False
        assert res_norm.data["status"] == "UNSATISFIABLE"

        # Tanpa larangan VEH_A2 di S5: Porsea mendapat VEH_VB (850kg >= 600kg), Laguboti mendapat VEH_A2
        res_norm_ok = await client.call_tool(
            "allocate_coldchain_fleet",
            {
                "destination_facilities": ["RSUD_Porsea", "FAC_PKM_LAGUBOTI"],
                "cold_chain_required_facilities": ["FAC_S1_PORSEA"],
                "required_payload_kg": {"S1": 600.0},
                "only_available_vehicles": True,
            },
        )
        assert res_norm_ok.data["ok"] is True
        assert res_norm_ok.data["allocated"] is True
        assert (
            res_norm_ok.data["assignments_map"]["RSUD_Porsea"]
            == "ColdChain_Van_B (StandardCold)"
        )
        assert (
            res_norm_ok.data["assignments_map"]["FAC_PKM_LAGUBOTI"]
            == "Ambulance_02 (General)"
        )

        # 5. Fasilitas tidak terdaftar atau alias duplikat di destination_facilities ditolak terstruktur
        res_bad_fac = await client.call_tool(
            "allocate_coldchain_fleet",
            {"destination_facilities": ["FAC_TIDAK_ADA"]},
        )
        assert res_bad_fac.data["ok"] is False
        assert res_bad_fac.data["error_code"] == "FACILITY_NOT_FOUND"

        res_dup_alias = await client.call_tool(
            "allocate_coldchain_fleet",
            {"destination_facilities": ["FAC_S1_PORSEA", "RSUD_Porsea"]},
        )
        assert res_dup_alias.data["ok"] is False
        assert res_dup_alias.data["error_code"] == "DUPLICATE_FACILITIES"

        res_not_in_dest = await client.call_tool(
            "allocate_coldchain_fleet",
            {
                "destination_facilities": ["RSUD_Porsea"],
                "cold_chain_required_facilities": ["FAC_HKBP_BALIGE"],
            },
        )
        assert res_not_in_dest.data["ok"] is False
        assert res_not_in_dest.data["error_code"] == "INVALID_CONSTRAINT_INPUT"

        # 6. only_available_vehicles=False tetap mengecualikan MAINTENANCE & menjaga aturan cold-chain
        res_sim_mode = await client.call_tool(
            "allocate_coldchain_fleet",
            {
                "destination_facilities": ["RSUD_Porsea"],
                "cold_chain_required_facilities": ["RSUD_Porsea"],
                "candidate_vehicles": ["VEH_A2", "VEH_A1"],
                "only_available_vehicles": False,
            },
        )
        # VEH_A1=MAINTENANCE tetap dikeluarkan, VEH_A2=General melanggar aturan cold-chain -> UNSATISFIABLE
        assert res_sim_mode.data["ok"] is False
        assert res_sim_mode.data["status"] == "UNSATISFIABLE"
        assert (
            "Ambulance_01 (ColdChain)"
            in res_sim_mode.data["excluded_maintenance_vehicles"]
        )


@pytest.mark.anyio
async def test_mcp_search_policy_knowledge_base_real_m3(tmp_path, real_kb_retriever):
    """Menguji integrasi nyata MCP Tool ke KnowledgeBaseRetriever M3 (ChromaDB + BM25 + OOD Gate)."""
    server = create_mcp_server(
        db_path=tmp_path / "mcp_real_kb.db",
        retriever=real_kb_retriever,
        auto_seed=True,
    )
    async with Client(server) as client:
        # 1. Kueri in-domain
        res_ok = await client.call_tool(
            "search_policy_knowledge_base",
            {
                "query": "Berapa standar suhu penyimpanan cold chain vaksin sensitif beku di Puskesmas dan cold box?",
                "mode": "hybrid",
                "top_k": 3,
            },
        )
        assert not res_ok.is_error
        data_ok = res_ok.data
        assert data_ok["ok"] is True
        assert data_ok["status"] == "OK"
        assert data_ok["has_sufficient_evidence"] is True
        assert data_ok["total_results"] == 3
        for cit in data_ok["citations"]:
            assert cit["document_id"]
            assert cit["document_name"]
            assert cit["page_number"] >= 1
            assert cit["chunk_id"]
            assert cit["excerpt"]

        # 2. Kueri OOD -> harus ditolak dengan citations=[]
        res_ood = await client.call_tool(
            "search_policy_knowledge_base",
            {
                "query": "Bagaimana resep bumbu memasak ikan mas arsik khas Balige Danau Toba?",
                "mode": "hybrid",
                "top_k": 5,
            },
        )
        assert res_ood.data["ok"] is False
        assert res_ood.data["status"] == "OUT_OF_DOMAIN"
        assert res_ood.data["rejected"] is True
        assert res_ood.data["citations"] == []
        assert res_ood.data["total_results"] == 0

        # 3. Kueri No Evidence -> harus ditolak dengan citations=[]
        res_no_ev = await client.call_tool(
            "search_policy_knowledge_base",
            {
                "query": "Bagaimana standar penyimpanannya?",
                "mode": "hybrid",
                "top_k": 5,
            },
        )
        assert res_no_ev.data["ok"] is False
        assert res_no_ev.data["status"] == "NO_EVIDENCE"
        assert res_no_ev.data["rejected"] is True
        assert res_no_ev.data["citations"] == []

        # 4. Schema validation error (top_k > 10)
        res_bad_k = await client.call_tool(
            "search_policy_knowledge_base",
            {"query": "suhu vaksin", "top_k": 50},
            raise_on_error=False,
        )
        assert res_bad_k.is_error is True


@pytest.mark.anyio
async def test_mcp_error_masking_on_unexpected_internal_failure(tmp_path):
    """Memastikan exception internal tidak membocorkan pesan internal, path lokal, maupun traceback ke MCP Client."""

    class _BrokenRetriever:
        def search(self, *args, **kwargs):
            raise RuntimeError(
                r"secret internal stack details C:\Users\admin\private.db"
            )

    server = create_mcp_server(
        db_path=tmp_path / "broken_kb.db",
        retriever=_BrokenRetriever(),
        auto_seed=True,
    )
    async with Client(server) as client:
        res = await client.call_tool(
            "search_policy_knowledge_base",
            {"query": "suhu vaksin"},
            raise_on_error=False,
        )
        assert res.is_error is True
        err_text = "".join(getattr(c, "text", "") for c in res.content)
        assert "Traceback" not in err_text
        assert "secret internal stack details" not in err_text
        assert "private.db" not in err_text
        assert r"C:\Users" not in err_text
        assert "Terjadi kesalahan internal saat mencari Knowledge Base." in err_text


@pytest.mark.anyio
async def test_mcp_real_stdio_subprocess_transport():
    """Menguji koneksi nyata MCP Client <-> FastMCP Server via proses stdio terpisah."""
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "src" / "smartcare_logistics" / "mcp_server.py"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src")

    transport = PythonStdioTransport(
        script_path=script_path,
        env=env,
        cwd=str(repo_root),
    )
    async with Client(transport) as client:
        tools = await client.list_tools()
        assert {t.name for t in tools} == EXPECTED_TOOLS

        res_route = await client.call_tool(
            "optimize_delivery_route",
            {"origin_node": "S0", "destination_node": "S3", "algorithm": "astar"},
        )
        assert not res_route.is_error
        assert res_route.data["ok"] is True
        assert res_route.data["recommended_route"]["path"] == ["S0", "S3"]
        assert res_route.data["recommended_route"]["total_distance_km"] == 3.0

        res_stock = await client.call_tool(
            "check_inventory_stock",
            {"facility": "FAC_S0_BALIGE", "item_query": "VAC-DPT-HB"},
        )
        assert not res_stock.is_error
        assert res_stock.data["ok"] is True
        assert res_stock.data["items"][0]["item_id"] == "INV_VAC_DPT_01"


# ----------------------------------------------------------------------
# D. PENGUJIAN LAZY IMPORT KNOWLEDGE BASE & KONTRAK STARTUP MCP
# ----------------------------------------------------------------------


def test_mcp_server_lazy_import_skips_ml_dependencies_in_subprocess(tmp_path):
    """
    Memastikan import `mcp_server.py` serta handshake/discovery 6 MCP tools
    tidak memuat torch, transformers, sentence_transformers, chromadb, maupun
    modul retriever sebelum `search_policy_knowledge_base` benar-benar dipanggil.
    """
    repo_root = Path(__file__).resolve().parent.parent
    probe_code = f"""
import asyncio, json, sys
from fastmcp import Client
import smartcare_logistics.mcp_server as ms

heavy_modules = (
    "torch",
    "transformers",
    "sentence_transformers",
    "chromadb",
    "smartcare_logistics.knowledge_base.retriever",
)
loaded_after_import = [m for m in heavy_modules if m in sys.modules]

async def check_discovery():
    srv = ms.create_mcp_server(db_path={repr(str(tmp_path / "lazy_sub.db"))}, auto_seed=True)
    async with Client(srv) as client:
        tools = await client.list_tools()
        return sorted(t.name for t in tools)

tool_names = asyncio.run(check_discovery())
loaded_after_discovery = [m for m in heavy_modules if m in sys.modules]
print(json.dumps({{
    "loaded_after_import": loaded_after_import,
    "loaded_after_discovery": loaded_after_discovery,
    "tool_names": tool_names,
}}))
"""
    env = {**os.environ, "PYTHONPATH": str(repo_root / "src")}
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(repo_root),
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["loaded_after_import"] == []
    assert payload["loaded_after_discovery"] == []
    assert set(payload["tool_names"]) == EXPECTED_TOOLS


@pytest.mark.anyio
async def test_mcp_lazy_retriever_single_initialization_and_kb_search(
    tmp_path, monkeypatch
):
    """
    Memastikan `search_policy_knowledge_base` dengan `retriever=None` memuat
    `KnowledgeBaseRetriever` secara lazy pada panggilan pertama dan tidak
    menginisialisasi ulang pada panggilan berikutnya.
    """
    import smartcare_logistics.knowledge_base.retriever as retriever_mod

    init_calls = {"count": 0}
    stub = _StubKnowledgeRetriever()

    class _SpyLazyRetriever:
        def __init__(self) -> None:
            init_calls["count"] += 1

        def search(
            self, query: str, mode: str = "hybrid", top_k: int = 5, where_filter=None
        ):
            return stub.search(
                query=query, mode=mode, top_k=top_k, where_filter=where_filter
            )

    monkeypatch.setattr(retriever_mod, "KnowledgeBaseRetriever", _SpyLazyRetriever)

    server = create_mcp_server(
        db_path=tmp_path / "lazy_once.db", retriever=None, auto_seed=True
    )
    assert init_calls["count"] == 0

    async with Client(server) as client:
        tools = await client.list_tools()
        assert {t.name for t in tools} == EXPECTED_TOOLS
        assert init_calls["count"] == 0

        res_1 = await client.call_tool(
            "search_policy_knowledge_base",
            {"query": "Berapa suhu penyimpanan vaksin sensitif beku?"},
        )
        assert not res_1.is_error
        assert res_1.data["ok"] is True
        assert res_1.data["status"] == "OK"
        assert len(res_1.data["citations"]) >= 1
        assert init_calls["count"] == 1

        res_2 = await client.call_tool(
            "search_policy_knowledge_base",
            {"query": "Bagaimana penyimpanan vaksin sensitif beku?"},
        )
        assert not res_2.is_error
        assert res_2.data["ok"] is True
        assert init_calls["count"] == 1


@pytest.mark.anyio
async def test_mcp_lazy_real_kb_search_without_preinjected_retriever(tmp_path):
    """
    Memastikan lazy import `KnowledgeBaseRetriever` nyata berfungsi penuh saat
    `create_mcp_server(retriever=None)` menerima pemanggilan `search_policy_knowledge_base`.
    """
    if not (CHROMA_DB_DIR.exists() and (LEXICAL_INDEX_DIR / "bm25_index.pkl").exists()):
        pytest.skip("Indeks ChromaDB/BM25 lokal belum dibangun.")

    server = create_mcp_server(
        db_path=tmp_path / "lazy_real_kb.db", retriever=None, auto_seed=True
    )
    async with Client(server) as client:
        res = await client.call_tool(
            "search_policy_knowledge_base",
            {
                "query": "Berapa standar suhu penyimpanan cold chain vaksin sensitif beku di Puskesmas?",
                "mode": "hybrid",
                "top_k": 3,
            },
        )
        assert not res.is_error
        assert res.data["ok"] is True
        assert res.data["status"] == "OK"
        assert res.data["total_results"] == 3
        assert len(res.data["citations"]) == 3


@pytest.mark.anyio
async def test_mcp_non_kb_tools_work_before_retriever_and_init_failure_recovers_cleanly(
    tmp_path, monkeypatch
):
    """
    Memastikan:
    1. Seluruh 5 MCP tool non-KB bekerja penuh sebelum retriever diinisialisasi (init_calls == 0).
    2. Kegagalan saat inisialisasi `KnowledgeBaseRetriever` ditangani aman oleh `ToolError`
       tanpa membocorkan traceback dan TIDAK meninggalkan singleton rusak.
    3. Pemanggilan `search_policy_knowledge_base` berikutnya tetap dapat memulihkan
       inisialisasi dan selanjutnya memakai cache singleton tersebut.
    """
    import smartcare_logistics.knowledge_base.retriever as retriever_mod

    attempts = {"count": 0}
    stub = _StubKnowledgeRetriever()

    class _FlakyThenHealthyRetriever:
        def __init__(self) -> None:
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError(r"Transient KB load error C:\internal\kb_broken.idx")

        def search(
            self, query: str, mode: str = "hybrid", top_k: int = 5, where_filter=None
        ):
            return stub.search(
                query=query, mode=mode, top_k=top_k, where_filter=where_filter
            )

    monkeypatch.setattr(
        retriever_mod, "KnowledgeBaseRetriever", _FlakyThenHealthyRetriever
    )

    server = create_mcp_server(
        db_path=tmp_path / "flaky_lazy.db", retriever=None, auto_seed=True
    )
    async with Client(server) as client:
        # 1. Kelima tool non-KB dipanggil sebelum retriever diinisialisasi
        r_stock = await client.call_tool(
            "check_inventory_stock",
            {"facility": "FAC_S0_BALIGE", "item_query": "VAC-DPT-HB"},
        )
        assert r_stock.data["ok"] is True

        r_shp = await client.call_tool(
            "get_shipment_status",
            {"shipment_id": "SHP-SIM-0002"},
        )
        assert r_shp.data["ok"] is True

        r_route = await client.call_tool(
            "optimize_delivery_route",
            {"origin_node": "S0", "destination_node": "S1", "algorithm": "astar"},
        )
        assert r_route.data["ok"] is True

        r_fleet = await client.call_tool(
            "allocate_coldchain_fleet",
            {
                "destination_facilities": ["RSUD_Porsea"],
                "cold_chain_required_facilities": ["RSUD_Porsea"],
            },
        )
        assert r_fleet.data["ok"] is True

        r_order = await client.call_tool(
            "create_distribution_order",
            {
                "origin_facility": "FAC_S0_BALIGE",
                "destination_facility": "FAC_S1_PORSEA",
                "vehicle_id": "VEH_A1",
                "shipment_id": "SHP-LAZY-001",
                "items": [{"item_id": "INV_MED_EPI_01", "quantity": 2}],
            },
        )
        assert r_order.data["ok"] is True
        assert attempts["count"] == 0

        # 2. Kegagalan init pertama -> ToolError aman (tanpa leak) dan tidak cache singleton rusak
        r_kb_fail = await client.call_tool(
            "search_policy_knowledge_base",
            {"query": "Berapa suhu penyimpanan vaksin sensitif beku?"},
            raise_on_error=False,
        )
        assert r_kb_fail.is_error is True
        err_text = "".join(getattr(c, "text", "") for c in r_kb_fail.content)
        assert "Transient KB load error" not in err_text
        assert "kb_broken.idx" not in err_text
        assert "Terjadi kesalahan internal saat mencari Knowledge Base." in err_text
        assert attempts["count"] == 1

        # 3. Pemanggilan berikutnya mengulang inisialisasi secara bersih dan berhasil
        r_kb_ok_1 = await client.call_tool(
            "search_policy_knowledge_base",
            {"query": "Berapa suhu penyimpanan vaksin sensitif beku?"},
        )
        assert not r_kb_ok_1.is_error
        assert r_kb_ok_1.data["ok"] is True
        assert len(r_kb_ok_1.data["citations"]) >= 1
        assert attempts["count"] == 2

        # 4. Pemanggilan selanjutnya memakai instance singleton yang sudah pulih
        r_kb_ok_2 = await client.call_tool(
            "search_policy_knowledge_base",
            {"query": "Suhu vaksin sensitif beku"},
        )
        assert not r_kb_ok_2.is_error
        assert r_kb_ok_2.data["ok"] is True
        assert attempts["count"] == 2


@pytest.mark.anyio
async def test_mcp_search_kb_returns_friendly_error_when_embedding_model_not_cached(
    tmp_path, monkeypatch
):
    """Jika model embedding belum terunduh, server mengembalikan EMBEDDING_MODEL_NOT_READY secara cepat tanpa timeout."""
    import smartcare_logistics.knowledge_base.embedding as emb_mod

    monkeypatch.delenv("SMARTCARE_ALLOW_HF_DOWNLOAD", raising=False)
    monkeypatch.setattr(
        emb_mod,
        "check_embedding_model_availability",
        lambda *_args, **_kwargs: {
            "available": False,
            "source": "not_cached",
            "resolved_path": None,
            "model_name": "intfloat/multilingual-e5-base",
            "message": "Model embedding 'intfloat/multilingual-e5-base' belum terunduh di cache lokal.",
        },
    )

    server = create_mcp_server(
        db_path=tmp_path / "no_model.db", retriever=None, auto_seed=True
    )
    async with Client(server) as client:
        res = await client.call_tool(
            "search_policy_knowledge_base",
            {"query": "Berapa suhu penyimpanan vaksin sensitif beku?"},
        )
        assert not res.is_error
        assert res.data["ok"] is False
        assert res.data["error_code"] == "EMBEDDING_MODEL_NOT_READY"
        assert res.data["status"] == "SERVICE_UNAVAILABLE"
        assert "belum terunduh" in res.data["message"]


@pytest.mark.anyio
async def test_mcp_error_payload_enforces_pydantic_schema(tmp_path):
    """Memastikan respons galat MCP tools mematuhi skema keluaran Pydantic `MCPToolErrorPayload`."""
    from pydantic import ValidationError

    # Payload valid dengan extra field (misalnya available_nodes) harus lolos
    ok_model = MCPToolErrorPayload.model_validate(
        {
            "ok": False,
            "status": "ERROR",
            "error_code": "INVALID_NODE",
            "message": "Node tidak valid.",
            "is_simulation_data": True,
            "available_nodes": ["S0", "S1"],
        }
    )
    assert ok_model.error_code == "INVALID_NODE"
    assert ok_model.model_dump()["available_nodes"] == ["S0", "S1"]

    # Payload tidak valid harus ditolak Pydantic
    with pytest.raises(ValidationError):
        MCPToolErrorPayload.model_validate(
            {
                "ok": True,
                "status": "ERROR",
                "error_code": "INVALID_NODE",
                "message": "Seharusnya gagal karena ok=True.",
            }
        )
    with pytest.raises(ValidationError):
        MCPToolErrorPayload.model_validate(
            {
                "ok": False,
                "status": "ERROR",
                "error_code": "",
                "message": "error_code tidak boleh kosong.",
            }
        )

    # Respons galat nyata dari MCP tool juga harus lolos validasi Pydantic
    server = create_mcp_server(
        db_path=tmp_path / "err_schema.db",
        retriever=_StubKnowledgeRetriever(),
        auto_seed=True,
    )
    async with Client(server) as client:
        res_bad_node = await client.call_tool(
            "optimize_delivery_route",
            {"origin_node": "S0", "destination_node": "S99"},
        )
        assert not res_bad_node.is_error
        validated = MCPToolErrorPayload.model_validate(res_bad_node.data)
        assert validated.ok is False
        assert validated.error_code == "INVALID_NODE"
