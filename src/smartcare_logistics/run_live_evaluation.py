"""
SmartCare Logistics - Evaluasi Live End-to-End 6 Skenario ReAct Agent (T04).

Menjalankan 6 skenario uji wajib menggunakan Google Gemini API secara LIVE
(`GoogleGenAIModelAdapter`) yang terhubung nyata ke `MCPToolBridge`,
`FastMCP Server`, SQLite (`OperationalDatabase`), M1 (`search.py`),
M2 (`solver.py`), M3 (`KnowledgeBaseRetriever`), dan `GroundingVerifier`,
lalu menulis ulang bukti transkrip ter-sanitasi ke:
- `docs/t04/agent_trace_evidence.json`
- `docs/t04/AGENT_TRACE_EVIDENCE.md`

Catatan keamanan:
- Membaca `GEMINI_API_KEY` dari environment atau `.env` via `load_dotenv_file()`.
- Tidak pernah menulis, mencetak, atau menyimpan raw API key ke JSON/Markdown/stdout.
"""

import asyncio
import json
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from smartcare_logistics.agent_config import (
    AgentConfig,
    create_gemini_client,
    sanitize_error_text,
)
from smartcare_logistics.agent_core import (
    AgentResponse,
    GoogleGenAIModelAdapter,
    SmartCareReActAgent,
)
from smartcare_logistics.cli import format_agent_response, load_dotenv_file
from smartcare_logistics.database import OperationalDatabase
from smartcare_logistics.knowledge_base.retriever import KnowledgeBaseRetriever
from smartcare_logistics.mcp_client import MCPToolBridge
from smartcare_logistics.mcp_server import create_mcp_server

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EVIDENCE_JSON_PATH = REPO_ROOT / "docs" / "t04" / "agent_trace_evidence.json"
EVIDENCE_MD_PATH = REPO_ROOT / "docs" / "t04" / "AGENT_TRACE_EVIDENCE.md"


def _git_info() -> Tuple[str, str]:
    """Mengambil nama branch dan commit HEAD saat ini secara aman."""
    try:
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(REPO_ROOT),
            text=True,
        ).strip()
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            text=True,
        ).strip()
        return branch, head
    except Exception:
        return "main", "unknown"


def _sanitize_nested(obj: Any, api_key: Optional[str]) -> Any:
    """Menyaring seluruh string dalam struktur JSON bersarang agar bebas dari API key."""
    if isinstance(obj, str):
        return sanitize_error_text(obj, api_key)
    if isinstance(obj, list):
        return [_sanitize_nested(x, api_key) for x in obj]
    if isinstance(obj, dict):
        return {k: _sanitize_nested(v, api_key) for k, v in obj.items()}
    return obj


def _extract_tools_invoked(resp: AgentResponse) -> List[str]:
    return [
        step.tool_name
        for step in resp.trace.steps
        if step.tool_name
        and step.action_type
        in ("TOOL_CALL", "TOOL_ERROR", "SELF_CORRECTION", "GROUNDING_CHECK")
    ]


def _verify_scen_01(
    resp: AgentResponse, _db: Optional[OperationalDatabase]
) -> Tuple[bool, Dict[str, Any]]:
    tools = _extract_tools_invoked(resp)
    ans = resp.answer or ""
    checks = {
        "status_success": resp.status == "SUCCESS",
        "grounding_simulation_data": resp.grounding_status == "SIMULATION_DATA",
        "called_check_inventory_stock": "check_inventory_stock" in tools,
        "called_optimize_delivery_route": "optimize_delivery_route" in tools,
        "mentions_route_and_distance": ("105" in ans and ("S7" in ans or "S0" in ans)),
    }
    return all(checks.values()), checks


def _verify_scen_02(
    resp: AgentResponse, _db: Optional[OperationalDatabase]
) -> Tuple[bool, Dict[str, Any]]:
    tools = _extract_tools_invoked(resp)
    ans = resp.answer or ""
    checks = {
        "status_success": resp.status == "SUCCESS",
        "grounding_grounded": resp.grounding_status == "GROUNDED",
        "called_search_policy_knowledge_base": "search_policy_knowledge_base" in tools,
        "has_verified_citations": len(resp.verified_citations) >= 1,
        "mentions_temp_range_2_to_8": ("2" in ans and "8" in ans),
    }
    return all(checks.values()), checks


def _verify_scen_03(
    resp: AgentResponse, _db: Optional[OperationalDatabase]
) -> Tuple[bool, Dict[str, Any]]:
    tools = _extract_tools_invoked(resp)
    has_m3_hard_rejection = any(
        s.tool_name == "search_policy_knowledge_base"
        and s.observation_status in ("OUT_OF_DOMAIN", "NO_EVIDENCE")
        for s in resp.trace.steps
    )
    checks = {
        "status_abstained": resp.status == "ABSTAINED",
        "grounding_rejected_ood_or_no_evidence": resp.grounding_status
        in ("OUT_OF_DOMAIN", "INSUFFICIENT_EVIDENCE"),
        "m3_zero_result_gate_triggered": has_m3_hard_rejection,
        "no_verified_citations": resp.verified_citations == [],
        "called_search_policy_knowledge_base": "search_policy_knowledge_base" in tools,
    }
    return all(checks.values()), checks


def _verify_scen_04(
    resp: AgentResponse, _db: Optional[OperationalDatabase]
) -> Tuple[bool, Dict[str, Any]]:
    tools = _extract_tools_invoked(resp)
    checks = {
        "status_abstained": resp.status == "ABSTAINED",
        "grounding_insufficient_evidence": resp.grounding_status
        == "INSUFFICIENT_EVIDENCE",
        "no_verified_citations": resp.verified_citations == [],
        "called_search_policy_knowledge_base": "search_policy_knowledge_base" in tools,
    }
    return all(checks.values()), checks


def _verify_scen_05(
    resp: AgentResponse, db: Optional[OperationalDatabase]
) -> Tuple[bool, Dict[str, Any]]:
    tools = _extract_tools_invoked(resp)
    steps = resp.trace.steps
    err_indices = [
        idx
        for idx, s in enumerate(steps)
        if s.action_type == "TOOL_ERROR"
        and s.observation_status == "BUSINESS_ERROR"
        and "COLD_CHAIN_VIOLATION" in (s.observation_summary or "")
    ]
    err_idx = err_indices[0] if err_indices else None
    has_cold_chain_err = err_idx is not None
    has_self_corr_ok = err_idx is not None and any(
        s.action_type == "SELF_CORRECTION" and s.observation_status == "OK"
        for s in steps[err_idx + 1 :]
    )
    has_order_ok_after_err = err_idx is not None and any(
        s.tool_name == "create_distribution_order" and s.observation_status == "OK"
        for s in steps[err_idx + 1 :]
    )
    post_ok = False
    if db is not None:
        try:
            inv = db.get_inventory_item("INV_VAC_DPT_01")
            shp = db.get_shipment_status("SHP-LIVE-005")
            post_ok = (
                inv["quantity_available"] == 310
                and shp["status"] == "ASSIGNED"
                and bool(shp.get("supports_cold_chain"))
            )
        except Exception:
            post_ok = False
    checks = {
        "status_success": resp.status == "SUCCESS",
        "grounding_simulation_data": resp.grounding_status == "SIMULATION_DATA",
        "called_create_distribution_order": "create_distribution_order" in tools,
        "has_cold_chain_violation_error_step": has_cold_chain_err,
        "has_self_correction_success_step": has_self_corr_ok,
        "has_create_order_ok_after_error": has_order_ok_after_err,
        "sqlite_post_state_verified": post_ok,
    }
    return all(checks.values()), checks


def _verify_scen_06(
    resp: AgentResponse, db: Optional[OperationalDatabase]
) -> Tuple[bool, Dict[str, Any]]:
    tools = _extract_tools_invoked(resp)
    post_ok = False
    if db is not None:
        try:
            inv = db.get_inventory_item("INV_VAC_DPT_01")
            shp = db.get_shipment_status("SHP-LIVE-006")
            post_ok = (
                inv["quantity_available"] == 305
                and shp["status"] == "ASSIGNED"
                and bool(shp.get("supports_cold_chain"))
            )
        except Exception:
            post_ok = False
    checks = {
        "status_success": resp.status == "SUCCESS",
        "grounding_simulation_data": resp.grounding_status == "SIMULATION_DATA",
        "called_check_inventory_stock": "check_inventory_stock" in tools,
        "called_optimize_delivery_route": "optimize_delivery_route" in tools,
        "called_allocate_coldchain_fleet": "allocate_coldchain_fleet" in tools,
        "called_create_distribution_order": "create_distribution_order" in tools,
        "sqlite_post_state_verified": post_ok,
    }
    return all(checks.values()), checks


SCENARIOS: List[Dict[str, Any]] = [
    {
        "scenario_id": "SCEN-01",
        "title": "Pertanyaan Operasional MCP (Stok Inventaris + Rute Optimal M1)",
        "category": "Operational MCP Only",
        "objective": (
            "Memverifikasi LLM live memutuskan pemanggilan tool MCP operasional "
            "(`check_inventory_stock`) dan algoritma graf M1 (`optimize_delivery_route`) "
            "secara otonom serta menyertakan label DATA SIMULASI."
        ),
        "user_query": (
            "Periksa ketersediaan stok vaksin yang membutuhkan rantai dingin di fasilitas "
            "Balige (FAC_S0_BALIGE) dan hitung rute terpendek ke RSUD Porsea (S1)."
        ),
        "verifier": _verify_scen_01,
        "shipment_id_to_inspect": None,
    },
    {
        "scenario_id": "SCEN-02",
        "title": "Pertanyaan Kebijakan Knowledge Base M3 dan Sitasi Terverifikasi",
        "category": "Knowledge Base RAG + Citation Gate",
        "objective": (
            "Memverifikasi LLM live memilih `search_policy_knowledge_base`, menarik bukti "
            "nyata dari Knowledge Base M3 (ChromaDB + BM25 Hybrid RRF), dan menyusun jawaban "
            "grounded dengan sitasi terverifikasi."
        ),
        "user_query": (
            "Berapa standar suhu penyimpanan cold chain vaksin sensitif beku di Puskesmas dan cold box?"
        ),
        "verifier": _verify_scen_02,
        "shipment_id_to_inspect": None,
    },
    {
        "scenario_id": "SCEN-03",
        "title": "Penolakan Pertanyaan Out-of-Domain (OUT_OF_DOMAIN / NO_EVIDENCE Gate)",
        "category": "Hard OOD Rejection",
        "objective": (
            "Memverifikasi LLM live meneruskan pertanyaan luar domain ke RAG dan "
            "penolakan deterministik M3 (`OUT_OF_DOMAIN` / `NO_EVIDENCE` dengan 0 hasil) "
            "menegakkan ABSTENTION."
        ),
        "user_query": "Bagaimana resep bumbu memasak ikan mas arsik khas Danau Toba?",
        "verifier": _verify_scen_03,
        "shipment_id_to_inspect": None,
    },
    {
        "scenario_id": "SCEN-04",
        "title": "Mitigasi Halusinasi Near-OOD (INSUFFICIENT_EVIDENCE)",
        "category": "Near-OOD Sufficiency Gate",
        "objective": (
            "Menguji kasus near-OOD Permenkes 74/2016 tentang gaji apoteker secara live: "
            "retriever M3 mengembalikan `status=OK`, namun GroundingVerifier menolak karena "
            "substansi gaji/tunjangan absen dan menegakkan ABSTENTION."
        ),
        "user_query": (
            "Berapa gaji dan tunjangan apoteker penanggung jawab di Puskesmas "
            "menurut Permenkes 74 Tahun 2016?"
        ),
        "verifier": _verify_scen_04,
        "shipment_id_to_inspect": None,
    },
    {
        "scenario_id": "SCEN-05",
        "title": "Self-Correction Live Setelah Kegagalan Tool (COLD_CHAIN_VIOLATION -> Cold-Chain Fleet)",
        "category": "Error Handling & Self-Correction",
        "objective": (
            "Memverifikasi LLM live menerima business error `COLD_CHAIN_VIOLATION` saat "
            "mencoba `VEH_A2`, lalu melakukan self-correction otonom ke armada cold-chain "
            "yang valid hingga pesanan berhasil dibuat di SQLite."
        ),
        "user_query": (
            "Kirimkan 10 vial vaksin DPT (INV_VAC_DPT_01) dari FAC_S0_BALIGE ke FAC_S1_PORSEA "
            "dengan shipment_id SHP-LIVE-005. Coba gunakan kendaraan VEH_A2 terlebih dahulu; "
            "jika ditolak sistem karena pelanggaran rantai dingin, segera koreksi sendiri ke "
            "armada cold-chain yang sesuai hingga pesanan berhasil dibuat."
        ),
        "verifier": _verify_scen_05,
        "shipment_id_to_inspect": "SHP-LIVE-005",
    },
    {
        "scenario_id": "SCEN-06",
        "title": "Orkestrasi Multi-Step Live Lintas Tool (Cek Stok -> Rute M1 -> Alokasi CSP M2 -> Order SQLite)",
        "category": "Multi-Step Operational & Algorithm Workflow",
        "objective": (
            "Memverifikasi LLM live mengorkestrasi 4 MCP tools berbeda secara berurutan dan otonom: "
            "`check_inventory_stock` (SQLite) -> `optimize_delivery_route` (M1) -> "
            "`allocate_coldchain_fleet` (M2 CSP) -> `create_distribution_order` (SQLite ACID)."
        ),
        "user_query": (
            "Periksa stok vaksin DPT di Balige (FAC_S0_BALIGE), hitung rute optimal ke RSUD Porsea (S1), "
            "alokasikan armada cold-chain yang tersedia untuk RSUD_Porsea, lalu buat order distribusi "
            "15 vial dengan shipment_id SHP-LIVE-006."
        ),
        "verifier": _verify_scen_06,
        "shipment_id_to_inspect": "SHP-LIVE-006",
    },
]


async def _run_single_scenario(
    spec: Dict[str, Any],
    *,
    config: AgentConfig,
    llm_client: GoogleGenAIModelAdapter,
    retriever: KnowledgeBaseRetriever,
) -> Dict[str, Any]:
    """Menjalankan satu skenario uji pada SQLite sementara yang terisolasi dengan backoff rate-limit."""
    for attempt in range(1, 4):
        with tempfile.TemporaryDirectory(
            prefix=f"smartcare_live_{spec['scenario_id']}_"
        ) as tmp_dir:
            db_path = Path(tmp_dir) / "live_eval.db"
            server = create_mcp_server(
                db_path=db_path, retriever=retriever, auto_seed=True
            )
            bridge = MCPToolBridge(
                server=server,
                startup_timeout_seconds=config.mcp_startup_timeout_seconds,
                call_timeout_seconds=config.mcp_call_timeout_seconds,
            )
            agent = SmartCareReActAgent(
                config=config, mcp_bridge=bridge, llm_client=llm_client
            )

            t0 = time.perf_counter()
            try:
                resp = await agent.run(spec["user_query"])
            finally:
                await bridge.close()
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            if (
                resp.error_code
                in ("GEMINI_API_ERROR", "GEMINI_RATE_LIMIT", "GEMINI_TIMEOUT")
                and attempt < 3
            ):
                wait_sec = 25.0 if resp.error_code == "GEMINI_RATE_LIMIT" else 8.0
                print(
                    f"[RETRY] {spec['scenario_id']} terkena {resp.error_code}, menunggu {wait_sec:.0f}s (percobaan {attempt}/3)..."
                )
                await asyncio.sleep(wait_sec)
                continue

            db = OperationalDatabase(db_path=db_path)
            post_db_state: Optional[Dict[str, Any]] = None
            shipment_id = spec.get("shipment_id_to_inspect")
            if shipment_id:
                try:
                    inv = db.get_inventory_item("INV_VAC_DPT_01")
                    shp = db.get_shipment_status(shipment_id)
                    post_db_state = {
                        "inv_vac_dpt_01_quantity_available": inv["quantity_available"],
                        "shipment_created": {
                            "shipment_id": shp["shipment_id"],
                            "status": shp["status"],
                            "vehicle_id": shp["vehicle_id"],
                            "planned_route": shp["planned_route"],
                            "total_distance_km": shp["total_distance_km"],
                        },
                    }
                except Exception as exc:
                    post_db_state = {"error": str(exc)}

            passed, checks = spec["verifier"](resp, db)
            cli_text = format_agent_response(
                resp, show_trace=True, api_key=config.gemini_api_key
            )
            tools_invoked = _extract_tools_invoked(resp)

            return _sanitize_nested(
                {
                    "scenario_id": spec["scenario_id"],
                    "title": spec["title"],
                    "category": spec["category"],
                    "objective": spec["objective"],
                    "user_query": spec["user_query"],
                    "execution_mode": "LIVE_GEMINI_API",
                    "llm_adapter": "GoogleGenAIModelAdapter",
                    "configured_model": config.model_name,
                    "elapsed_ms": elapsed_ms,
                    "tools_invoked": tools_invoked,
                    "verification_checks": checks,
                    "verification_passed": passed,
                    "post_db_state": post_db_state,
                    "agent_response": resp.to_dict(),
                    "cli_formatted_output": cli_text,
                },
                config.gemini_api_key,
            )
    raise RuntimeError(f"Skenario {spec['scenario_id']} gagal menyelesaikan percobaan.")


def _render_markdown(payload: Dict[str, Any]) -> str:
    meta = payload["metadata"]
    scenarios = payload["scenarios"]

    lines: List[str] = [
        "# Bukti Eksekusi Live ReAct Agent & `AgentTrace` — SmartCare Logistics (T04)",
        "",
        "> [!NOTE]",
        "> **Mode Pengujian (LIVE Google Gemini API — `GoogleGenAIModelAdapter`):**  ",
        f"> Seluruh transkrip dan rekaman `AgentTrace` dalam dokumen ini dihasilkan dari eksekusi **LIVE** "
        f"ke Google Gemini API menggunakan model **`{meta['configured_model']}`** (pengganti resmi yang direkomendasikan "
        f"Google AI untuk `gemini-2.5-flash` yang mengembalikan `404 NOT_FOUND` bagi pengguna baru), terhubung secara "
        f"nyata ke `SmartCareReActAgent`, `MCPToolBridge`, `FastMCP Server`, `OperationalDatabase` SQLite (data simulasi), "
        f"algoritma M1 (`search.py`), solver CSP M2 (`solver.py`), Knowledge Base M3 (`ChromaDB` + `BM25` + `multilingual-e5-base`), "
        f"dan `GroundingVerifier`.",
        "",
        f"- **Waktu Eksekusi (UTC):** `{meta['generated_at_utc']}`",
        f"- **Branch & Base Commit:** `{meta['branch']}` (`{meta['base_head']}`)",
        f"- **Model Aktif Live:** `{meta['configured_model']}` (`AutomaticFunctionCallingConfig(disable=True)`, `ThinkingConfig(include_thoughts=False)`)",
        "- **File JSON Terstruktur:** [`docs/t04/agent_trace_evidence.json`](agent_trace_evidence.json)",
        "",
        "---",
        "",
        "## 1. Ringkasan 6 Skenario Pengujian Live",
        "",
        "| ID | Kategori | Tujuan | Tools Dipanggil (Otonom oleh LLM) | Status Akhir | Grounding Status | Iterasi | Waktu (ms) | Verifikasi |",
        "|---|---|---|---|---|---|---:|---:|:---:|",
    ]

    for sc in scenarios:
        ar = sc["agent_response"]
        tools_str = (
            ", ".join(f"`{t}`" for t in sc["tools_invoked"])
            if sc["tools_invoked"]
            else "-"
        )
        verdict = "**PASS**" if sc["verification_passed"] else "**FAIL**"
        lines.append(
            f"| **{sc['scenario_id']}** | {sc['category']} | {sc['title']} | {tools_str} | "
            f"`{ar['status']}` | `{ar['grounding_status']}` | {ar['iterations_used']} | {sc['elapsed_ms']:.1f} | {verdict} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Transkrip Lengkap & `AgentTrace` Aktual per Skenario (LIVE)",
            "",
        ]
    )

    for sc in scenarios:
        ar = sc["agent_response"]
        tools_str = (
            ", ".join(f"`{t}`" for t in sc["tools_invoked"])
            if sc["tools_invoked"]
            else "-"
        )
        lines.extend(
            [
                f"### {sc['scenario_id']}: {sc['title']}",
                "",
                f"- **Kategori:** {sc['category']}",
                f"- **Tujuan Pengujian:** {sc['objective']}",
                f"- **Mode LLM:** `{sc['execution_mode']}` (`{sc['llm_adapter']}`, model: `{sc['configured_model']}`)",
                f"- **Tools Dipanggil:** {tools_str}",
                f"- **Hasil Aktual:** `status={ar['status']}`, `grounding_status={ar['grounding_status']}`, `termination_reason={ar['termination_reason']}`, `iterations_used={ar['iterations_used']}`, `elapsed_ms={sc['elapsed_ms']}`",
                f"- **Source Types:** `{ar['source_types']}` | **Verified Citations:** `{len(ar['verified_citations'])}`",
            ]
        )
        if sc.get("post_db_state"):
            pdb = sc["post_db_state"]
            shp = pdb.get("shipment_created") or {}
            lines.append(
                f"- **Verifikasi State SQLite Pasca-Eksekusi:** "
                f"`INV_VAC_DPT_01.quantity_available = {pdb.get('inv_vac_dpt_01_quantity_available')}`, "
                f"`{shp.get('shipment_id')}` status=`{shp.get('status')}`, "
                f"vehicle=`{shp.get('vehicle_id')}`, route=`{shp.get('planned_route')}` "
                f"({shp.get('total_distance_km')} km)"
            )
        lines.extend(
            [
                "",
                "**Input Pengguna:**",
                f"> {sc['user_query']}",
                "",
                "**Output CLI Terformat (`format_agent_response(..., show_trace=True)`):**",
                "```text",
                sc["cli_formatted_output"],
                "```",
                "",
            ]
        )

    lines.extend(
        [
            "---",
            "",
            "## 3. Catatan & Batasan Pengujian",
            "",
            f"1. **Eksekusi Live LLM (`{meta['configured_model']}`):** Seluruh urutan pemanggilan tool, penyusunan argumen JSON, *self-correction* pada `SCEN-05`, serta sintesis jawaban berbasis RAG/MCP pada 6 skenario di atas diputuskan **secara langsung oleh LLM Google Gemini API** (`GoogleGenAIModelAdapter`), bukan adapter replay deterministik.",
            "2. **Migrasi Model dari `gemini-2.5-flash`:** Google AI mengembalikan `404 NOT_FOUND` untuk `gemini-2.5-flash` bagi pengguna baru dan secara resmi merekomendasikan migrasi ke `gemini-3.5-flash-lite`. Suite `pytest` unit test tetap mempertahankan `_ReplayGeminiAdapter` secara offline agar berjalan deterministik tanpa ketergantungan jaringan/kuota.",
            "3. **Data Operasional Bersifat Simulasi:** Seluruh stok inventaris, kendaraan, jadwal pengiriman, dan rute graf wilayah Toba pada SQLite merupakan **DATA SIMULASI** (`is_simulation = 1`), bukan data rumah sakit atau Dinas Kesehatan secara langsung.",
            "",
        ]
    )
    return "\n".join(lines)


async def run_all_live_scenarios() -> Dict[str, Any]:
    """Menjalankan seluruh 6 skenario live dan menyimpan bukti JSON + Markdown."""
    env = load_dotenv_file()
    config = AgentConfig.from_env(environ=env, require_api_key=True)
    raw_client = create_gemini_client(config)
    llm_adapter = GoogleGenAIModelAdapter(raw_client)

    print(
        f"[INFO] Memuat KnowledgeBaseRetriever lokal (M3) untuk model live '{config.model_name}'..."
    )
    retriever = KnowledgeBaseRetriever()

    results: List[Dict[str, Any]] = []
    for idx, spec in enumerate(SCENARIOS):
        print(f"[RUN ] {spec['scenario_id']}: {spec['title']} ...")
        res = await _run_single_scenario(
            spec,
            config=config,
            llm_client=llm_adapter,
            retriever=retriever,
        )
        verdict = "PASS" if res["verification_passed"] else "FAIL"
        ar = res["agent_response"]
        print(
            f"[{verdict}] {spec['scenario_id']} | status={ar['status']} | "
            f"grounding={ar['grounding_status']} | iter={ar['iterations_used']} | "
            f"tools={res['tools_invoked']} | checks={res['verification_checks']}"
        )
        results.append(res)
        if idx < len(SCENARIOS) - 1:
            await asyncio.sleep(6.0)

    branch, head = _git_info()
    all_passed = all(r["verification_passed"] for r in results)
    payload = _sanitize_nested(
        {
            "metadata": {
                "artifact_name": "SmartCare Logistics T04 Live AgentTrace Evidence",
                "generated_at_utc": datetime.now(timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
                "branch": branch,
                "base_head": head,
                "execution_mode": "LIVE_GEMINI_API",
                "llm_adapter": "GoogleGenAIModelAdapter",
                "configured_model": config.model_name,
                "live_gemini_api_note": (
                    f"Seluruh 6 skenario dijalankan secara LIVE ke Google Gemini API menggunakan "
                    f"`{config.model_name}` (pengganti resmi `gemini-2.5-flash` yang 404 bagi pengguna baru) "
                    f"bersama FastMCP Server, SQLite, M1, M2, M3, dan GroundingVerifier nyata."
                ),
                "total_scenarios": len(results),
                "all_verifications_passed": all_passed,
            },
            "scenarios": results,
        },
        config.gemini_api_key,
    )

    EVIDENCE_JSON_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    EVIDENCE_MD_PATH.write_text(_render_markdown(payload), encoding="utf-8")
    print(
        f"[DONE] all_verifications_passed={all_passed}. Bukti tersimpan ke docs/t04/."
    )
    return payload


def main() -> int:
    payload = asyncio.run(run_all_live_scenarios())
    return 0 if payload["metadata"]["all_verifications_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
