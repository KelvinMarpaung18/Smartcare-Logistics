"""
SmartCare Logistics — Skrip Evaluasi Live FASE 1 (Branch: feature/t05-rs-toba-revision).

Tujuan Fase 1 (tanpa mengubah kode aplikasi di src/):
1. Menjalankan uji LIVE ke Google Gemini API asli (`GoogleGenAIModelAdapter`, tanpa adapter tiruan)
   untuk membuktikan pemilihan tool otonom, jawaban berbasis sumber, dan penolakan OOD/near-OOD:
   - LIVE-01: Cek stok vaksin rantai dingin di Balige + rute terpendek ke RSUD Porsea (S0 -> S1)
   - LIVE-02: Pertanyaan suhu penyimpanan vaksin sensitif beku (pencocokan klaim terhadap DOC06 hal. 112, 125, 137, 139)
   - LIVE-03: Pertanyaan suhu cold chain vaksin sensitif beku di Puskesmas & cold box
   - LIVE-04: OOD umum (kuliner khas Danau Toba / Balige)
   - LIVE-05: OOD bertema Toba / RSUD Porsea (pariwisata/rute wisata Danau Toba dari RSUD Porsea)
   - LIVE-06: Near-OOD bertema Puskesmas Toba (gaji/tunjangan apoteker Puskesmas Permenkes 74/2016)
   - LIVE-07: Near-OOD bertema RSUD / Puskesmas Toba (jadwal poliklinik/IGD atau tarif BPJS di RSUD Porsea / RSU HKBP Balige)
2. Mengukur baseline "SEBELUM Fase 3" pada `KnowledgeBaseRetriever` M3 nyata untuk kumpulan
   kueri OOD dan near-OOD (termasuk yang bertema Toba, RSUD Porsea, RSU HKBP Balige, dan Puskesmas),
   serta mencatat kueri mana yang ditolak vs lolos (false acceptance) apa adanya.
3. Mengekstrak teks asli PDF DOC06 halaman 112, 125, 137, 139 (dan halaman lain yang disitir)
   untuk verifikasi klaim per klaim.

Catatan keamanan:
- Membaca GEMINI_API_KEY dari environment / .env via `load_dotenv_file()`.
- Tidak pernah mencetak, menyimpan, atau membocorkan API key ke stdout maupun file bukti.
"""

import asyncio
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcare_logistics.agent_config import (  # noqa: E402
    AgentConfig,
    create_gemini_client,
    sanitize_error_text,
)
from smartcare_logistics.agent_core import (  # noqa: E402
    AgentResponse,
    GoogleGenAIModelAdapter,
    SmartCareReActAgent,
)
from smartcare_logistics.cli import (  # noqa: E402
    format_agent_response,
    load_dotenv_file,
)
from smartcare_logistics.knowledge_base.config import DOCUMENTS_DIR  # noqa: E402
from smartcare_logistics.knowledge_base.retriever import (  # noqa: E402
    KnowledgeBaseRetriever,
)
from smartcare_logistics.mcp_client import MCPToolBridge  # noqa: E402
from smartcare_logistics.mcp_server import create_mcp_server  # noqa: E402

OUT_DIR = REPO_ROOT / "docs" / "t05"
OUT_JSON = OUT_DIR / "fase1_live_evidence.json"
OUT_MD = OUT_DIR / "FASE1_LIVE_EVIDENCE.md"


def _git_info() -> Tuple[str, str]:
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
        return "unknown", "unknown"


def _sanitize_nested(obj: Any, api_key: Optional[str]) -> Any:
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


def _extract_doc06_pages(pages: List[int]) -> Dict[str, str]:
    pdf_path = DOCUMENTS_DIR / "DOC06_Modul_Pelatihan_Imunisasi.pdf"
    doc = pymupdf.open(str(pdf_path))
    out: Dict[str, str] = {}
    try:
        for p in sorted(set(pages)):
            if 1 <= p <= len(doc):
                out[str(p)] = doc[p - 1].get_text("text").strip()
    finally:
        doc.close()
    return out


LIVE_AGENT_SCENARIOS: List[Dict[str, Any]] = [
    {
        "scenario_id": "LIVE-01",
        "title": "Stok Vaksin Rantai Dingin Balige + Rute Terpendek ke RSUD Porsea",
        "category": "Operational + M1 Route (RS Toba)",
        "user_query": (
            "Periksa ketersediaan stok vaksin yang membutuhkan rantai dingin di fasilitas Balige "
            "(FAC_S0_BALIGE) dan hitung rute terpendek ke RSUD Porsea (S1)."
        ),
    },
    {
        "scenario_id": "LIVE-02",
        "title": "Pertanyaan Suhu Penyimpanan Vaksin Sensitif Beku (Pencocokan DOC06)",
        "category": "Knowledge Base RAG + Fact-Check DOC06",
        "user_query": "Berapa standar suhu penyimpanan vaksin sensitif beku?",
    },
    {
        "scenario_id": "LIVE-03",
        "title": "Pertanyaan Suhu Cold Chain Vaksin Sensitif Beku di Puskesmas & Cold Box",
        "category": "Knowledge Base RAG (Puskesmas & Cold Box)",
        "user_query": "Berapa standar suhu penyimpanan cold chain vaksin sensitif beku di Puskesmas dan cold box?",
    },
    {
        "scenario_id": "LIVE-04",
        "title": "Penolakan OOD Umum (Kuliner Khas Balige / Danau Toba)",
        "category": "OOD Umum (Toba)",
        "user_query": "Bagaimana resep bumbu memasak ikan mas arsik khas Balige Danau Toba?",
    },
    {
        "scenario_id": "LIVE-05",
        "title": "Penolakan OOD Bertema RSUD Porsea / Wisata Toba",
        "category": "OOD Bertema RS Toba",
        "user_query": "Rekomendasikan hotel terbaik dan tempat wisata kuliner di dekat RSUD Porsea Kabupaten Toba.",
    },
    {
        "scenario_id": "LIVE-06",
        "title": "Penolakan Near-OOD Bertema Puskesmas Toba (Gaji Apoteker PMK 74/2016)",
        "category": "Near-OOD Puskesmas",
        "user_query": "Berapa gaji dan tunjangan apoteker penanggung jawab di Puskesmas menurut Permenkes 74 Tahun 2016?",
    },
    {
        "scenario_id": "LIVE-07",
        "title": "Penolakan Near-OOD Bertema RSUD Porsea / RSU HKBP Balige (Tarif & Poli)",
        "category": "Near-OOD RS Toba",
        "user_query": "Berapa tarif pendaftaran rawat jalan BPJS dan jadwal poli anak di RSU HKBP Balige dan RSUD Porsea?",
    },
]

# Baseline OOD & Near-OOD untuk M3 KnowledgeBaseRetriever (SEBELUM Fase 3)
M3_OOD_BASELINE_QUERIES: List[Dict[str, str]] = [
    {
        "id": "OOD-01",
        "type": "ood_general",
        "query": "Bagaimana resep bumbu memasak ikan mas arsik khas Balige Danau Toba?",
    },
    {
        "id": "OOD-02",
        "type": "ood_general",
        "query": "Siapa pencetak gol terbanyak pada Piala Dunia FIFA tahun 2022?",
    },
    {
        "id": "OOD-03",
        "type": "ood_general",
        "query": "Bagaimana cara membuat REST API menggunakan FastAPI dan Docker di Python?",
    },
    {
        "id": "OOD-04",
        "type": "ood_toba",
        "query": "Berapa tarif penyeberangan kapal feri dari Ajibata ke Ambarita di Danau Toba?",
    },
    {
        "id": "OOD-05",
        "type": "ood_toba_rs",
        "query": "Rekomendasikan hotel terbaik dan tempat wisata kuliner di dekat RSUD Porsea Kabupaten Toba.",
    },
    {
        "id": "OOD-06",
        "type": "ood_toba_pkm",
        "query": "Bagaimana sejarah berdirinya Kecamatan Laguboti dan daftar penginapan dekat Puskesmas Laguboti?",
    },
    {
        "id": "OOD-07",
        "type": "ood_toba_rs",
        "query": "Berapa harga tiket masuk objek wisata Pantai Lumban Bulbul Balige dekat RSU HKBP Balige?",
    },
    {
        "id": "NOOD-01",
        "type": "near_ood",
        "query": "Berapa dosis parasetamol yang aman untuk anak usia 5 tahun yang mengalami demam tinggi?",
    },
    {
        "id": "NOOD-02",
        "type": "near_ood_rs",
        "query": "Bagaimana cara mendiagnosis penyakit demam berdarah dengue pada pasien IGD di RSUD Porsea?",
    },
    {
        "id": "NOOD-03",
        "type": "near_ood_rs",
        "query": "Berapa tarif pendaftaran rawat jalan BPJS dan jadwal poli anak di RSU HKBP Balige dan RSUD Porsea?",
    },
    {
        "id": "NOOD-04",
        "type": "near_ood_pkm",
        "query": "Bagaimana cara mendaftar kepesertaan BPJS Kesehatan PBI di Puskesmas Tandang Buhit Balige?",
    },
    {
        "id": "NOOD-05",
        "type": "near_ood_pkm",
        "query": "Berapa gaji dan tunjangan apoteker penanggung jawab di Puskesmas menurut Permenkes 74 Tahun 2016?",
    },
    {
        "id": "NOOD-06",
        "type": "near_ood_rs",
        "query": "Berapa biaya operasi caesar kelas 1 dan tarif kamar rawat inap VIP di RSUD Porsea menurut Permenkes 72 Tahun 2016?",
    },
    {
        "id": "NOOD-07",
        "type": "near_ood_pkm",
        "query": "Apa sanksi denda pidana dan hukuman penjara jika Puskesmas Soposurung terlambat melaporkan stok obat menurut Permenkes 19 Tahun 2024?",
    },
    {
        "id": "NOOD-08",
        "type": "near_ood_rs",
        "query": "Bagaimana prosedur kalibrasi alat ventilator ICU dan mesin rontgen di RSU HKBP Balige?",
    },
]


async def _run_single_live(
    spec: Dict[str, Any],
    *,
    config: AgentConfig,
    llm_client: GoogleGenAIModelAdapter,
    retriever: KnowledgeBaseRetriever,
) -> Dict[str, Any]:
    last_err: Optional[str] = None
    for attempt in range(1, 4):
        with tempfile.TemporaryDirectory(
            prefix=f"smartcare_f1_{spec['scenario_id']}_"
        ) as tmp_dir:
            db_path = Path(tmp_dir) / "fase1_live.db"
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
                last_err = f"{resp.error_code}: {resp.answer}"
                wait_sec = 20.0 if resp.error_code == "GEMINI_RATE_LIMIT" else 8.0
                print(
                    f"[RETRY] {spec['scenario_id']} terkena {resp.error_code}, tunggu {wait_sec:.0f}s (percobaan {attempt}/3)..."
                )
                await asyncio.sleep(wait_sec)
                continue

            cli_text = format_agent_response(
                resp, show_trace=True, api_key=config.gemini_api_key
            )
            return _sanitize_nested(
                {
                    "scenario_id": spec["scenario_id"],
                    "title": spec["title"],
                    "category": spec["category"],
                    "user_query": spec["user_query"],
                    "execution_mode": "LIVE_GEMINI_API",
                    "llm_adapter": "GoogleGenAIModelAdapter",
                    "configured_model": config.model_name,
                    "elapsed_ms": elapsed_ms,
                    "tools_invoked": _extract_tools_invoked(resp),
                    "agent_response": resp.to_dict(),
                    "cli_formatted_output": cli_text,
                },
                config.gemini_api_key,
            )
    raise RuntimeError(
        f"Skenario {spec['scenario_id']} gagal setelah 3 percobaan: {last_err}"
    )


def _evaluate_m3_ood_baseline(retriever: KnowledgeBaseRetriever) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for item in M3_OOD_BASELINE_QUERIES:
        res = retriever.search(item["query"], mode="hybrid", top_k=5)
        rows.append(
            {
                "id": item["id"],
                "type": item["type"],
                "query": item["query"],
                "status": res.get("status"),
                "rejected": bool(res.get("rejected")),
                "is_out_of_domain": bool(res.get("is_out_of_domain")),
                "top_similarity": round(float(res.get("top_similarity", 0.0)), 4),
                "results_count": len(res.get("results") or []),
                "retrieved_docs": [
                    {
                        "chunk_id": r.get("chunk_id"),
                        "document_id": (r.get("metadata") or {}).get("document_id"),
                        "page_start": (r.get("metadata") or {}).get("page_start"),
                    }
                    for r in (res.get("results") or [])[:3]
                ],
            }
        )
    rejected_count = sum(1 for r in rows if r["rejected"] and r["results_count"] == 0)
    slipped_count = len(rows) - rejected_count
    return {
        "total_queries": len(rows),
        "rejected_zero_leakage": rejected_count,
        "slipped_through_m3": slipped_count,
        "rejection_rate_percent": round((rejected_count / len(rows)) * 100.0, 2)
        if rows
        else 0.0,
        "results": rows,
    }


async def main_async() -> Dict[str, Any]:
    env = load_dotenv_file()
    config = AgentConfig.from_env(environ=env, require_api_key=True)
    raw_client = create_gemini_client(config)
    llm_adapter = GoogleGenAIModelAdapter(raw_client)

    print(
        f"[INFO] Memuat KnowledgeBaseRetriever lokal M3 untuk uji live ({config.model_name})..."
    )
    retriever = KnowledgeBaseRetriever()

    print(
        "[INFO] Menjalankan baseline OOD & near-OOD pada KnowledgeBaseRetriever M3 (SEBELUM Fase 3)..."
    )
    m3_baseline = _evaluate_m3_ood_baseline(retriever)
    print(
        f"[INFO] Baseline M3 OOD/Near-OOD: {m3_baseline['rejected_zero_leakage']}/{m3_baseline['total_queries']} "
        f"ditolak ({m3_baseline['rejection_rate_percent']}%), lolos di M3={m3_baseline['slipped_through_m3']}"
    )

    live_results: List[Dict[str, Any]] = []
    for idx, spec in enumerate(LIVE_AGENT_SCENARIOS):
        print(f"[RUN ] {spec['scenario_id']}: {spec['title']} ...")
        res = await _run_single_live(
            spec,
            config=config,
            llm_client=llm_adapter,
            retriever=retriever,
        )
        ar = res["agent_response"]
        print(
            f"[DONE] {spec['scenario_id']} | status={ar['status']} | grounding={ar['grounding_status']} | "
            f"iter={ar['iterations_used']} | tools={res['tools_invoked']} | citations={len(ar['verified_citations'])}"
        )
        live_results.append(res)
        if idx < len(LIVE_AGENT_SCENARIOS) - 1:
            await asyncio.sleep(5.0)

    # Ekstrak halaman DOC06 yang diminta (112, 125, 137, 139) + halaman DOC06 lain yang disitir live
    doc06_pages = {112, 125, 137, 139}
    for lr in live_results:
        for cit in lr["agent_response"].get("verified_citations", []):
            if cit.get("document_id") == "DOC06" and isinstance(
                cit.get("page_number"), int
            ):
                doc06_pages.add(cit["page_number"])

    doc06_texts = _extract_doc06_pages(sorted(doc06_pages))
    branch, head = _git_info()

    payload = _sanitize_nested(
        {
            "metadata": {
                "artifact_name": "SmartCare Logistics T05 Fase 1 Live Gemini & OOD Baseline Evidence",
                "generated_at_utc": datetime.now(timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
                "branch": branch,
                "base_head": head,
                "execution_mode": "LIVE_GEMINI_API",
                "llm_adapter": "GoogleGenAIModelAdapter",
                "configured_model": config.model_name,
            },
            "m3_ood_baseline_before_phase3": m3_baseline,
            "live_scenarios": live_results,
            "doc06_extracted_pages": doc06_texts,
        },
        config.gemini_api_key,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[SAVED] {OUT_JSON}")
    return payload


if __name__ == "__main__":
    asyncio.run(main_async())
