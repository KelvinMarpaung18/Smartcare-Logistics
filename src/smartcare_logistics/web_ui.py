"""
SmartCare Logistics - Milestone 5: Antarmuka Web Interaktif Gradio & Integrasi Sistem.

Mengemas seluruh pipeline cerdas Milestone 1 s.d. Milestone 4 ke dalam dashboard
web interaktif berbasis Gradio (`gr.Blocks`, `gr.Chatbot`) dengan transparansi penuh:
- Pengaliran respons bertahap (*streaming*) dan progres langkah ReAct *real-time*
- Manajemen sesi percakapan *multi-turn* yang mempertahankan konteks antar-pertanyaan
- Panel referensi dokumen terhubung (*Grounded Sources* + pemisahan label `DATA SIMULASI`)
- Accordion jejak penalaran ReAct (`<details>`) per turn tanpa membocorkan *private CoT*
- Indikator status live FastMCP Server & 6 MCP Tools
- Kontrol *Human-in-the-Loop* (model, batas iterasi, mode *Read-Only*, dan tombol skenario).
"""

import argparse
import asyncio
import copy
from dataclasses import dataclass, field
import html
import json
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional, Sequence, Tuple
import gradio as gr

from smartcare_logistics.agent_config import (
    AgentConfig,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MAX_ITERATIONS,
    GeminiConfigurationError,
    sanitize_error_text,
)
from smartcare_logistics.agent_core import (
    AgentResponse,
    GeminiLLMProtocol,
    SmartCareReActAgent,
)
from smartcare_logistics.cli import load_dotenv_file
from smartcare_logistics.grounding import (
    STATUS_GROUNDED,
    STATUS_INSUFFICIENT_EVIDENCE,
    STATUS_INVALID_CITATION,
    STATUS_INVALID_EVIDENCE,
    STATUS_OUT_OF_DOMAIN,
    STATUS_SIMULATION_DATA,
)
from smartcare_logistics.mcp_client import MCPToolBridge
from smartcare_logistics.mcp_server import create_mcp_server

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_WEB_DB_PATH = REPO_ROOT / "data" / "smartcare_web.db"

MCP_TOOL_CATALOG: List[Tuple[str, str, str]] = [
    ("check_inventory_stock", "M4 SQLite", "Cek stok obat, vaksin & syarat suhu"),
    ("get_shipment_status", "M4 SQLite", "Lacak status pengiriman & log suhu"),
    ("create_distribution_order", "M4 ACID", "Buat order distribusi transaksional"),
    ("optimize_delivery_route", "M1 Search", "Rute optimal graf Toba (UCS / A*)"),
    ("allocate_coldchain_fleet", "M2 CSP", "Alokasi armada AC-3 + MRV/LCV/FC"),
    ("search_policy_knowledge_base", "M3 RAG", "Pencarian Hybrid ChromaDB + BM25"),
]

DEMO_SCENARIOS: List[Tuple[str, str]] = [
    (
        "📦 Stok & Rute M1",
        "Periksa ketersediaan stok vaksin yang membutuhkan rantai dingin di fasilitas Balige (FAC_S0_BALIGE) dan hitung rute terpendek ke RSUD Pangururan (S6).",
    ),
    (
        "📚 Kebijakan Suhu M3",
        "Berapa standar suhu penyimpanan cold chain vaksin sensitif beku di Puskesmas dan cold box?",
    ),
    (
        "🔄 Lanjutan Multi-Turn",
        "Berdasarkan stok vaksin tersebut, alokasikan armada cold-chain yang tersedia untuk pengiriman ke RSUD_Porsea tanpa membuat pesanan dulu.",
    ),
    (
        "🚫 Uji OOD (Luar Domain)",
        "Bagaimana resep bumbu memasak ikan mas arsik khas Danau Toba?",
    ),
    (
        "⚠️ Uji Near-OOD (Gaji)",
        "Berapa gaji dan tunjangan apoteker penanggung jawab di Puskesmas menurut Permenkes 74 Tahun 2016?",
    ),
    (
        "🛠️ Uji Self-Correction",
        "Kirimkan 10 vial vaksin DPT (INV_VAC_DPT_01) dari FAC_S0_BALIGE ke FAC_S1_PORSEA dengan shipment_id SHP-WEB-005. Coba gunakan kendaraan VEH_A2 terlebih dahulu; jika ditolak karena rantai dingin, koreksi sendiri ke armada cold-chain yang sesuai.",
    ),
]

CUSTOM_CSS = """
.smartcare-hero {
    background: linear-gradient(135deg, #0f4c5c 0%, #136f63 55%, #1b8a7a 100%);
    color: #ffffff;
    padding: 18px 22px;
    border-radius: 14px;
    margin-bottom: 10px;
    box-shadow: 0 6px 20px rgba(15, 76, 92, 0.16);
}
.smartcare-hero h1 {
    margin: 0 0 6px 0;
    font-size: 1.45rem;
    font-weight: 700;
    color: #ffffff;
}
.smartcare-hero p {
    margin: 0 0 10px 0;
    font-size: 0.92rem;
    color: #e6f6f4;
}
.sc-badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.sc-badge {
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.28);
    color: #ffffff;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}
.sc-panel {
    border: 1px solid #d7e2e6;
    border-radius: 12px;
    padding: 12px 14px;
    background: #ffffff;
    margin-bottom: 8px;
}
.sc-panel-title {
    font-weight: 700;
    font-size: 0.95rem;
    color: #0f4c5c;
    margin-bottom: 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.sc-tool-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 7px;
}
.sc-tool-card {
    border: 1px solid #e2eaed;
    border-radius: 9px;
    padding: 7px 9px;
    background: #f8fbfc;
    font-size: 0.80rem;
}
.sc-tool-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    margin-bottom: 3px;
}
.sc-tool-name {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-weight: 600;
    font-size: 0.74rem;
    color: #16323a;
    word-break: break-all;
}
.sc-pill {
    padding: 1px 7px;
    border-radius: 999px;
    font-size: 0.70rem;
    font-weight: 700;
    white-space: nowrap;
}
.sc-pill-ok { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
.sc-pill-run { background: #fef9c3; color: #854d0e; border: 1px solid #fde047; }
.sc-pill-err { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
.sc-pill-ready { background: #e0f2fe; color: #075985; border: 1px solid #bae6fd; }
.sc-pill-warn { background: #ffedd5; color: #9a3412; border: 1px solid #fdba74; }
.sc-cit-card {
    border-left: 4px solid #136f63;
    background: #f6fbfa;
    border-radius: 8px;
    padding: 8px 10px;
    margin-top: 8px;
    font-size: 0.82rem;
}
.sc-sim-banner {
    border-left: 4px solid #d97706;
    background: #fffbeb;
    color: #78350f;
    border-radius: 8px;
    padding: 8px 10px;
    margin-top: 8px;
    font-size: 0.80rem;
}
.sc-abstain-banner {
    border-left: 4px solid #dc2626;
    background: #fef2f2;
    color: #7f1d1d;
    border-radius: 8px;
    padding: 8px 10px;
    margin-top: 8px;
    font-size: 0.81rem;
}
details.sc-trace-turn {
    border: 1px solid #d7e2e6;
    border-radius: 10px;
    padding: 8px 10px;
    margin-bottom: 8px;
    background: #fcfdfe;
}
details.sc-trace-turn > summary {
    cursor: pointer;
    font-weight: 600;
    font-size: 0.84rem;
    color: #0f4c5c;
}
.sc-trace-step {
    border-top: 1px dashed #dde6ea;
    margin-top: 7px;
    padding-top: 7px;
    font-size: 0.80rem;
}
.sc-trace-code {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.75rem;
    background: #f1f5f9;
    padding: 4px 6px;
    border-radius: 6px;
    margin-top: 3px;
    white-space: pre-wrap;
    word-break: break-word;
}
"""


def _default_tool_states() -> Dict[str, str]:
    return {name: "READY" for name, _, _ in MCP_TOOL_CATALOG}


def create_initial_session_state() -> Dict[str, Any]:
    """Membuat state sesi awal yang terisolasi untuk satu sesi browser Gradio."""
    return {
        "history": [],
        "turn_traces": [],
        "tool_states": _default_tool_states(),
        "turn_count": 0,
    }


def _status_pill_class(status: str) -> str:
    up = (status or "").upper()
    if up in ("OK", "ONLINE", "GROUNDED", "SUCCESS", "COMPLETED"):
        return "sc-pill sc-pill-ok"
    if up in ("RUNNING", "THINKING", "SIMULATION_DATA"):
        return "sc-pill sc-pill-run"
    if up in ("ERROR", "FAILED", "TRANSPORT_ERROR", "BUSINESS_ERROR", "OUT_OF_DOMAIN", "INVALID_CITATION", "ABSTAINED"):
        return "sc-pill sc-pill-err"
    if up in ("INSUFFICIENT_EVIDENCE", "NO_EVIDENCE", "UNVERIFIED", "WARNING"):
        return "sc-pill sc-pill-warn"
    return "sc-pill sc-pill-ready"


def render_mcp_status_html(
    tool_states: Optional[Dict[str, str]] = None,
    *,
    connected: bool = False,
    transport: str = "in-memory",
    model_name: str = DEFAULT_GEMINI_MODEL,
    turn_count: int = 0,
    read_only_mode: bool = False,
) -> str:
    """Merender indikator status FastMCP Server, model aktif, dan 6 MCP tools."""
    states = tool_states or _default_tool_states()
    srv_label = "ONLINE" if connected else "STANDBY"
    srv_cls = "sc-pill sc-pill-ok" if connected else "sc-pill sc-pill-ready"
    ro_badge = '<span class="sc-pill sc-pill-warn">READ-ONLY LOCK</span>' if read_only_mode else ""

    cards_html: List[str] = []
    for name, module_tag, desc in MCP_TOOL_CATALOG:
        st = states.get(name, "READY")
        cls = _status_pill_class(st)
        cards_html.append(
            f"""
            <div class="sc-tool-card">
                <div class="sc-tool-top">
                    <span class="sc-tool-name">{html.escape(name)}</span>
                    <span class="{cls}">{html.escape(st)}</span>
                </div>
                <div style="color:#475569;font-size:0.75rem;">
                    <b>{html.escape(module_tag)}</b> · {html.escape(desc)}
                </div>
            </div>
            """
        )

    return f"""
    <div class="sc-panel">
        <div class="sc-panel-title">
            <span>🔌 Status FastMCP Server &amp; 6 Alat Operasional</span>
            <span style="display:flex;gap:6px;align-items:center;">
                {ro_badge}
                <span class="{srv_cls}">MCP: {html.escape(srv_label)} ({html.escape(transport)})</span>
            </span>
        </div>
        <div style="font-size:0.78rem;color:#334155;margin-bottom:8px;">
            <b>Model:</b> <code>{html.escape(model_name)}</code> &nbsp;|&nbsp;
            <b>Turn Sesi Aktif:</b> {int(turn_count)}
        </div>
        <div class="sc-tool-grid">
            {''.join(cards_html)}
        </div>
    </div>
    """


def render_grounded_sources_html(response: Optional[AgentResponse] = None) -> str:
    """Merender panel referensi dokumen terhubung (Grounded Sources) dan label simulasi."""
    if response is None:
        return """
        <div class="sc-panel">
            <div class="sc-panel-title">
                <span>📚 Referensi Dokumen &amp; Grounded Sources</span>
                <span class="sc-pill sc-pill-ready">MENUNGGU KUERI</span>
            </div>
            <div style="font-size:0.82rem;color:#475569;">
                Kirim pertanyaan untuk melihat status verifikasi fakta, sitasi dokumen
                Permenkes/WHO beserta nomor halaman dan <code>chunk_id</code>, serta label sumber simulasi.
            </div>
        </div>
        """

    g_status = response.grounding_status or STATUS_INVALID_EVIDENCE
    pill_cls = _status_pill_class(g_status)

    blocks: List[str] = []
    if response.verified_citations:
        for idx, cit in enumerate(response.verified_citations, start=1):
            doc_id = html.escape(str(cit.get("document_id", "-")))
            doc_name = html.escape(str(cit.get("document_name", "-")))
            doc_title = html.escape(str(cit.get("document_title", "")))
            page_no = html.escape(str(cit.get("page_number", "?")))
            chunk_id = html.escape(str(cit.get("chunk_id", "-")))
            score = cit.get("retrieval_score")
            score_txt = f" · Skor: {float(score):.4f}" if isinstance(score, (int, float)) else ""
            excerpt = html.escape(str(cit.get("excerpt", "")).strip())
            if len(excerpt) > 280:
                excerpt = excerpt[:277] + "..."
            blocks.append(
                f"""
                <div class="sc-cit-card">
                    <div style="font-weight:700;color:#0f4c5c;">
                        {idx}. [{doc_id}] {doc_name} — Hal. {page_no}
                    </div>
                    <div style="color:#475569;font-size:0.75rem;margin:2px 0;">
                        {doc_title} &nbsp;|&nbsp; <code>{chunk_id}</code>{html.escape(score_txt)}
                    </div>
                    {f'<div style="color:#1e293b;margin-top:4px;">&ldquo;{excerpt}&rdquo;</div>' if excerpt else ''}
                </div>
                """
            )

    if response.simulation_labels:
        for lbl in response.simulation_labels:
            blocks.append(
                f'<div class="sc-sim-banner">⚠️ {html.escape(str(lbl))}</div>'
            )

    if response.status == "ABSTAINED" or g_status in (
        STATUS_OUT_OF_DOMAIN,
        STATUS_INSUFFICIENT_EVIDENCE,
        STATUS_INVALID_CITATION,
    ):
        blocks.append(
            f"""
            <div class="sc-abstain-banner">
                🛡️ <b>Mitigasi Halusinasi Aktif ({html.escape(g_status)}):</b>
                Agen melakukan <i>abstention</i> aman karena bukti korpus tidak ditemukan atau tidak mencukupi.
            </div>
            """
        )

    if not blocks:
        blocks.append(
            '<div style="font-size:0.81rem;color:#475569;">'
            "Tidak ada sitasi dokumen korpus maupun data operasional MCP yang digunakan pada respons ini."
            "</div>"
        )

    return f"""
    <div class="sc-panel">
        <div class="sc-panel-title">
            <span>📚 Referensi Dokumen &amp; Grounded Sources</span>
            <span class="{pill_cls}">{html.escape(g_status)}</span>
        </div>
        <div style="font-size:0.77rem;color:#475569;margin-bottom:4px;">
            <b>Sumber:</b> {html.escape(', '.join(response.source_types) if response.source_types else 'NONE')}
            &nbsp;|&nbsp; <b>Sitasi Terverifikasi:</b> {len(response.verified_citations)}
        </div>
        {''.join(blocks)}
    </div>
    """


def render_reasoning_trace_html(
    turn_traces: Optional[List[Dict[str, Any]]] = None,
    *,
    live_events: Optional[List[str]] = None,
) -> str:
    """Merender accordion `<details>` jejak penalaran ReAct per turn tanpa private CoT."""
    sections: List[str] = []

    if live_events:
        items = "".join(f"<li>{html.escape(ev)}</li>" for ev in live_events[-8:])
        sections.append(
            f"""
            <details class="sc-trace-turn" open>
                <summary>⚡ Proses ReAct Sedang Berjalan...</summary>
                <ul style="margin:6px 0 0 18px;padding:0;font-size:0.80rem;color:#0f4c5c;">
                    {items}
                </ul>
            </details>
            """
        )

    traces = list(turn_traces or [])
    if not traces and not live_events:
        return (
            '<div style="font-size:0.82rem;color:#475569;padding:6px;">'
            "Belum ada jejak penalaran. Ajukan pertanyaan untuk melihat siklus "
            "<i>Thought → Action → Observation → Self-Correction</i> secara transparan."
            "</div>"
        )

    total = len(traces)
    for idx in range(total - 1, -1, -1):
        entry = traces[idx]
        is_latest = idx == total - 1 and not live_events
        open_attr = " open" if is_latest else ""
        turn_no = entry.get("turn_number", idx + 1)
        q_preview = html.escape(str(entry.get("user_query", ""))[:90])
        final_status = html.escape(str(entry.get("final_status", "-")))
        g_status = html.escape(str(entry.get("grounding_status", "-")))
        steps = entry.get("steps") or []

        steps_html: List[str] = []
        for st in steps:
            act = html.escape(str(st.get("action_type", "")))
            tool = html.escape(str(st.get("tool_name") or "-"))
            obs_st = html.escape(str(st.get("observation_status", "")))
            step_g = html.escape(str(st.get("grounding_status") or ""))
            summary = html.escape(str(st.get("observation_summary") or ""))
            corr = html.escape(str(st.get("self_correction_note") or ""))
            args_obj = st.get("tool_args")
            args_str = ""
            if args_obj is not None:
                args_str = html.escape(json.dumps(args_obj, ensure_ascii=False))

            pill_cls = _status_pill_class(obs_st if obs_st else act)
            steps_html.append(
                f"""
                <div class="sc-trace-step">
                    <div>
                        <b>[{html.escape(str(st.get('step_index', '?')))}] {act}</b>
                        {f' · Tool: <code>{tool}</code>' if tool != '-' else ''}
                        &nbsp;<span class="{pill_cls}">{obs_st}</span>
                        {f'&nbsp;<span class="sc-pill sc-pill-ready">{step_g}</span>' if step_g else ''}
                    </div>
                    {f'<div class="sc-trace-code">Args: {args_str}</div>' if args_str else ''}
                    {f'<div style="color:#334155;margin-top:3px;"><b>Observasi:</b> {summary}</div>' if summary else ''}
                    {f'<div style="color:#9a3412;margin-top:2px;"><b>Self-Correction:</b> {corr}</div>' if corr else ''}
                </div>
                """
            )

        sections.append(
            f"""
            <details class="sc-trace-turn"{open_attr}>
                <summary>
                    Turn #{turn_no} · {final_status} ({g_status}) — &ldquo;{q_preview}&rdquo;
                </summary>
                <div style="font-size:0.75rem;color:#64748b;margin-top:3px;">
                    Session ID: <code>{html.escape(str(entry.get('session_id', '-')))}</code>
                    &nbsp;|&nbsp; Iterasi: {html.escape(str(entry.get('iterations_used', 0)))}
                </div>
                {''.join(steps_html)}
            </details>
            """
        )

    return "".join(sections)


class SmartCareWebRuntime:
    """
    Runtime terpusat yang menghubungkan frontend Gradio ke FastMCP Server,
    SQLite simulasi, M1/M2/M3, serta Google Gemini API.
    """

    def __init__(
        self,
        *,
        db_path: Optional[Path] = None,
        retriever: Optional[Any] = None,
        llm_client: Optional[GeminiLLMProtocol] = None,
        base_config: Optional[AgentConfig] = None,
        environ: Optional[Dict[str, str]] = None,
        stream_delay_seconds: float = 0.015,
    ) -> None:
        self.environ = dict(environ) if environ is not None else load_dotenv_file()
        self.base_config = base_config or AgentConfig.from_env(
            environ=self.environ,
            require_api_key=False,
        )
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_WEB_DB_PATH
        self.llm_client = llm_client
        self.stream_delay_seconds = float(stream_delay_seconds)
        self._mcp_server = create_mcp_server(
            db_path=self.db_path,
            retriever=retriever,
            auto_seed=True,
        )

    def build_turn_config(
        self,
        *,
        model_name: Optional[str] = None,
        max_iterations: Optional[int] = None,
        require_api_key: bool = True,
    ) -> AgentConfig:
        """Menyusun konfigurasi turn tanpa pernah membocorkan API key ke UI."""
        env_copy = dict(self.environ)
        if model_name and model_name.strip():
            env_copy["SMARTCARE_GEMINI_MODEL"] = model_name.strip()
        if max_iterations is not None:
            env_copy["SMARTCARE_AGENT_MAX_ITERATIONS"] = str(int(max_iterations))
        cfg = AgentConfig.from_env(environ=env_copy, require_api_key=False)
        if self.base_config.gemini_api_key and not cfg.gemini_api_key:
            cfg = AgentConfig(
                model_name=cfg.model_name,
                max_iterations=cfg.max_iterations,
                mcp_startup_timeout_seconds=cfg.mcp_startup_timeout_seconds,
                mcp_call_timeout_seconds=cfg.mcp_call_timeout_seconds,
                gemini_timeout_seconds=cfg.gemini_timeout_seconds,
                temperature=cfg.temperature,
                include_thoughts=cfg.include_thoughts,
                gemini_api_key=self.base_config.gemini_api_key,
            )
        if require_api_key:
            cfg.require_api_key()
        return cfg

    def create_bridge(self, config: AgentConfig) -> MCPToolBridge:
        return MCPToolBridge(
            server=self._mcp_server,
            startup_timeout_seconds=config.mcp_startup_timeout_seconds,
            call_timeout_seconds=config.mcp_call_timeout_seconds,
        )


def _chunk_text_for_streaming(text: str, words_per_chunk: int = 8) -> List[str]:
    """Memecah teks jawaban menjadi potongan bertahap agar mengalir mulus di Gradio."""
    tokens = text.split(" ")
    if len(tokens) <= words_per_chunk:
        return [text]
    chunks: List[str] = []
    for i in range(0, len(tokens), words_per_chunk):
        chunks.append(" ".join(tokens[: i + words_per_chunk]))
    return chunks


async def stream_chat_turn(
    runtime: SmartCareWebRuntime,
    user_message: str,
    chat_history: Optional[List[Dict[str, str]]],
    session_state: Optional[Dict[str, Any]],
    model_name: str = DEFAULT_GEMINI_MODEL,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    read_only_mode: bool = False,
) -> AsyncGenerator[Tuple[str, List[Dict[str, str]], Dict[str, Any], str, str, str], None]:
    """
    Async generator untuk memproses satu turn percakapan secara streaming di Gradio:
    mengembalikan tuple `(textbox_value, chatbot_messages, session_state, sources_html, trace_html, mcp_status_html)`.
    """
    state = copy.deepcopy(session_state) if session_state else create_initial_session_state()
    messages: List[Dict[str, str]] = list(chat_history or [])
    cleaned_msg = (user_message or "").strip()

    if not cleaned_msg:
        notice_msg = (
            "Silakan ketik pertanyaan atau pilih salah satu skenario demo di bawah sebelum menekan Kirim."
        )
        temp_messages = messages + [{"role": "assistant", "content": f"ℹ️ {notice_msg}"}]
        yield (
            "",
            temp_messages,
            state,
            render_grounded_sources_html(None),
            render_reasoning_trace_html(state.get("turn_traces")),
            render_mcp_status_html(
                state.get("tool_states"),
                connected=False,
                model_name=model_name or runtime.base_config.model_name,
                turn_count=state.get("turn_count", 0),
                read_only_mode=read_only_mode,
            ),
        )
        return

    try:
        config = runtime.build_turn_config(
            model_name=model_name,
            max_iterations=max_iterations,
            require_api_key=(runtime.llm_client is None),
        )
    except GeminiConfigurationError as exc:
        err_msg = sanitize_error_text(str(exc), runtime.base_config.gemini_api_key)
        messages.append({"role": "user", "content": cleaned_msg})
        messages.append({"role": "assistant", "content": f"❌ **[Konfigurasi Error]** {err_msg}"})
        yield (
            "",
            messages,
            state,
            render_grounded_sources_html(None),
            render_reasoning_trace_html(state.get("turn_traces")),
            render_mcp_status_html(
                state.get("tool_states"),
                connected=False,
                model_name=model_name or runtime.base_config.model_name,
                turn_count=state.get("turn_count", 0),
                read_only_mode=read_only_mode,
            ),
        )
        return

    tool_states = _default_tool_states()
    live_events: List[str] = ["Menginisialisasi sesi ReAct Agent dan koneksi FastMCP..."]
    messages.append({"role": "user", "content": cleaned_msg})
    messages.append({"role": "assistant", "content": "⏳ *Menghubungkan ke FastMCP & memproses penalaran ReAct...*"})

    yield (
        "",
        messages,
        state,
        render_grounded_sources_html(None),
        render_reasoning_trace_html(state.get("turn_traces"), live_events=live_events),
        render_mcp_status_html(
            tool_states,
            connected=False,
            model_name=config.model_name,
            turn_count=state.get("turn_count", 0),
            read_only_mode=read_only_mode,
        ),
    )

    bridge = runtime.create_bridge(config)
    agent = SmartCareReActAgent(
        config=config,
        mcp_bridge=bridge,
        llm_client=runtime.llm_client,
    )
    event_queue: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()
    mcp_connected = False
    mcp_transport = bridge.transport_mode

    async def _on_event(ev: Dict[str, Any]) -> None:
        await event_queue.put(ev)

    async def _run_agent() -> AgentResponse:
        try:
            return await agent.run(
                cleaned_msg,
                conversation_history=list(state.get("history") or []),
                on_event=_on_event,
                force_read_only=bool(read_only_mode),
            )
        finally:
            await event_queue.put(None)

    agent_task = asyncio.create_task(_run_agent())
    response: Optional[AgentResponse] = None

    try:
        while True:
            ev = await event_queue.get()
            if ev is None:
                break
            ev_type = ev.get("type")
            if ev_type == "mcp_connected":
                mcp_connected = True
                mcp_transport = str(ev.get("transport") or bridge.transport_mode)
                live_events.append(f"FastMCP terhubung ({mcp_transport}, {len(ev.get('tools') or [])} tools siap).")
            elif ev_type == "thinking":
                it = ev.get("iteration", 1)
                mx = ev.get("max_iterations", config.max_iterations)
                live_events.append(f"Iterasi {it}/{mx}: LLM Gemini sedang menalar kebutuhan alat...")
                messages[-1] = {
                    "role": "assistant",
                    "content": f"🧠 *Iterasi {it}/{mx}: Menalar strategi & pemilihan alat MCP...*",
                }
            elif ev_type == "tool_start":
                tname = str(ev.get("tool_name") or "")
                if tname:
                    tool_states[tname] = "RUNNING"
                live_events.append(f"Memanggil alat MCP: {tname}...")
                messages[-1] = {
                    "role": "assistant",
                    "content": f"🔧 *Mengeksekusi alat MCP `{tname}`...*",
                }
            elif ev_type == "tool_end":
                step = ev.get("step") or {}
                tname = str(step.get("tool_name") or "")
                obs_st = str(step.get("observation_status") or "OK")
                if tname:
                    tool_states[tname] = (
                        "ERROR"
                        if obs_st in ("BUSINESS_ERROR", "VALIDATION_ERROR", "TRANSPORT_ERROR", "UNKNOWN_TOOL", "DUPLICATE_ACTION_BLOCKED")
                        else obs_st
                    )
                live_events.append(
                    f"Selesai {tname}: {obs_st} — {step.get('observation_summary', '')}"
                )

            yield (
                "",
                messages,
                state,
                render_grounded_sources_html(None),
                render_reasoning_trace_html(state.get("turn_traces"), live_events=live_events),
                render_mcp_status_html(
                    tool_states,
                    connected=mcp_connected,
                    transport=mcp_transport,
                    model_name=config.model_name,
                    turn_count=state.get("turn_count", 0),
                    read_only_mode=read_only_mode,
                ),
            )

        response = await agent_task
    except Exception as exc:
        if not agent_task.done():
            agent_task.cancel()
        safe_err = sanitize_error_text(str(exc), config.gemini_api_key)
        messages[-1] = {
            "role": "assistant",
            "content": f"❌ **Terjadi kesalahan saat memproses permintaan:** {safe_err}",
        }
        yield (
            "",
            messages,
            state,
            render_grounded_sources_html(None),
            render_reasoning_trace_html(state.get("turn_traces")),
            render_mcp_status_html(
                tool_states,
                connected=mcp_connected,
                transport=mcp_transport,
                model_name=config.model_name,
                turn_count=state.get("turn_count", 0),
                read_only_mode=read_only_mode,
            ),
        )
        return
    finally:
        await bridge.close()

    assert response is not None
    final_answer = sanitize_error_text(response.answer, config.gemini_api_key)
    if response.error_code and response.status in ("ERROR", "MAX_ITERATIONS_REACHED", "INVALID_CITATION"):
        display_text = f"⚠️ **[{response.error_code}]** {final_answer}"
    else:
        display_text = final_answer

    # Perbarui state sesi multi-turn dan riwayat trace
    state["turn_count"] = int(state.get("turn_count", 0)) + 1
    state_history: List[Dict[str, str]] = list(state.get("history") or [])
    state_history.append({"role": "user", "content": cleaned_msg})
    state_history.append({"role": "assistant", "content": final_answer})
    state["history"] = state_history[-20:]

    turn_traces: List[Dict[str, Any]] = list(state.get("turn_traces") or [])
    turn_traces.append({
        "turn_number": state["turn_count"],
        "session_id": response.session_id,
        "user_query": cleaned_msg,
        "final_status": response.status,
        "grounding_status": response.grounding_status,
        "iterations_used": response.iterations_used,
        "steps": [s.to_dict() for s in response.trace.steps],
    })
    state["turn_traces"] = turn_traces[-10:]
    state["tool_states"] = tool_states

    sources_html = render_grounded_sources_html(response)
    trace_html = render_reasoning_trace_html(state["turn_traces"])
    mcp_html = render_mcp_status_html(
        tool_states,
        connected=True,
        transport=mcp_transport,
        model_name=config.model_name,
        turn_count=state["turn_count"],
        read_only_mode=read_only_mode,
    )

    # Pengaliran token bertahap (*streaming*) setelah jawaban terverifikasi oleh GroundingVerifier
    stream_chunks = _chunk_text_for_streaming(display_text, words_per_chunk=8)
    for idx, chunk in enumerate(stream_chunks):
        messages[-1] = {"role": "assistant", "content": chunk}
        yield ("", messages, state, sources_html, trace_html, mcp_html)
        if runtime.stream_delay_seconds > 0 and idx < len(stream_chunks) - 1:
            await asyncio.sleep(runtime.stream_delay_seconds)


def reset_session(
    runtime: SmartCareWebRuntime,
    model_name: str = DEFAULT_GEMINI_MODEL,
    read_only_mode: bool = False,
) -> Tuple[str, List[Dict[str, str]], Dict[str, Any], str, str, str]:
    """Mengatur ulang sesi percakapan multi-turn, trace, dan panel status."""
    fresh_state = create_initial_session_state()
    return (
        "",
        [],
        fresh_state,
        render_grounded_sources_html(None),
        render_reasoning_trace_html([]),
        render_mcp_status_html(
            fresh_state["tool_states"],
            connected=False,
            model_name=model_name or runtime.base_config.model_name,
            turn_count=0,
            read_only_mode=read_only_mode,
        ),
    )


def create_gradio_app(runtime: Optional[SmartCareWebRuntime] = None) -> gr.Blocks:
    """Membangun purwarupa dashboard web Gradio SmartCare Logistics (M1–M5)."""
    rt = runtime or SmartCareWebRuntime()
    initial_state = create_initial_session_state()

    with gr.Blocks(title="SmartCare Logistics — Enterprise AI Copilot (M1–M5)") as demo:
        session_state = gr.State(value=initial_state)

        gr.HTML(
            """
            <div class="smartcare-hero">
                <h1>🚑 SmartCare Logistics — Enterprise AI Copilot (Wilayah Toba)</h1>
                <p>
                    Asisten otonom terintegrasi untuk optimasi rute darurat, alokasi armada rantai dingin,
                    penelusuran regulasi kefarmasian, dan transaksi distribusi medis berbasis transparansi penalaran.
                </p>
                <div class="sc-badge-row">
                    <span class="sc-badge">M1: UCS &amp; A* Route Search</span>
                    <span class="sc-badge">M2: CSP Fleet Solver (AC-3)</span>
                    <span class="sc-badge">M3: Hybrid RAG (ChromaDB + BM25)</span>
                    <span class="sc-badge">M4: ReAct Agent + 6 FastMCP Tools</span>
                    <span class="sc-badge">M5: Human-in-the-Loop Web UI</span>
                </div>
            </div>
            """
        )

        with gr.Row():
            with gr.Column(scale=7):
                chatbot = gr.Chatbot(
                    value=[],
                    label="Dialog Operasional & Regulasi SmartCare AI",
                    height=520,
                    layout="bubble",
                    buttons=["copy", "copy_all"],
                    placeholder=(
                        "Selamat datang di SmartCare Logistics Copilot.\n"
                        "Ajukan pertanyaan seputar stok vaksin/darah, rute M1, alokasi armada M2, "
                        "atau regulasi cold-chain Permenkes/WHO (M3), atau klik skenario demo di bawah."
                    ),
                )

                with gr.Row():
                    query_box = gr.Textbox(
                        label="Pertanyaan / Instruksi Operasional",
                        placeholder="Contoh: Periksa stok vaksin di FAC_S0_BALIGE dan hitung rute tercepat ke S6...",
                        lines=2,
                        scale=5,
                        show_label=False,
                    )
                    send_btn = gr.Button("Kirim", variant="primary", scale=1)
                    reset_btn = gr.Button("Sesi Baru", variant="secondary", scale=1)

                gr.Markdown("**🎯 Contoh Skenario Demo Cepat (1-Klik):**")
                with gr.Row():
                    for btn_label, prompt_text in DEMO_SCENARIOS[:3]:
                        btn = gr.Button(btn_label, size="sm")
                        btn.click(lambda p=prompt_text: p, inputs=None, outputs=query_box)
                with gr.Row():
                    for btn_label, prompt_text in DEMO_SCENARIOS[3:]:
                        btn = gr.Button(btn_label, size="sm")
                        btn.click(lambda p=prompt_text: p, inputs=None, outputs=query_box)

            with gr.Column(scale=5):
                mcp_status_panel = gr.HTML(
                    value=render_mcp_status_html(
                        initial_state["tool_states"],
                        connected=False,
                        model_name=rt.base_config.model_name,
                        turn_count=0,
                    )
                )
                sources_panel = gr.HTML(value=render_grounded_sources_html(None))
                with gr.Accordion("🔍 Jejak Penalaran ReAct (Reasoning Trace)", open=True):
                    trace_panel = gr.HTML(value=render_reasoning_trace_html([]))

                with gr.Accordion("⚙️ Pengaturan & Kontrol Human-in-the-Loop", open=False):
                    model_input = gr.Textbox(
                        label="Model Gemini",
                        value=rt.base_config.model_name,
                        info="Default resmi aktif: gemini-3.5-flash-lite (mendukung override).",
                    )
                    max_iter_slider = gr.Slider(
                        minimum=1,
                        maximum=15,
                        step=1,
                        value=rt.base_config.max_iterations,
                        label="Batas Maksimum Iterasi ReAct",
                    )
                    read_only_checkbox = gr.Checkbox(
                        value=False,
                        label="Mode Read-Only (Blokir Pembuatan Order Distribusi Otomatis)",
                        info="Kontrol Human-in-the-Loop: mencegah perubahan stok/order SQLite selama sesi simulasi.",
                    )

        async def _on_submit(
            msg: str,
            hist: List[Dict[str, str]],
            st: Dict[str, Any],
            mdl: str,
            mx_it: int,
            ro_mode: bool,
        ):
            async for frame in stream_chat_turn(
                rt,
                msg,
                hist,
                st,
                model_name=mdl,
                max_iterations=int(mx_it),
                read_only_mode=bool(ro_mode),
            ):
                yield frame

        def _on_reset(mdl: str, ro_mode: bool):
            return reset_session(rt, model_name=mdl, read_only_mode=bool(ro_mode))

        outputs = [
            query_box,
            chatbot,
            session_state,
            sources_panel,
            trace_panel,
            mcp_status_panel,
        ]
        send_btn.click(
            _on_submit,
            inputs=[query_box, chatbot, session_state, model_input, max_iter_slider, read_only_checkbox],
            outputs=outputs,
        )
        query_box.submit(
            _on_submit,
            inputs=[query_box, chatbot, session_state, model_input, max_iter_slider, read_only_checkbox],
            outputs=outputs,
        )
        reset_btn.click(
            _on_reset,
            inputs=[model_input, read_only_checkbox],
            outputs=outputs,
        )

    return demo


def launch_app(
    *,
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    share: bool = False,
    prevent_thread_lock: bool = False,
    quiet: bool = False,
    runtime: Optional[SmartCareWebRuntime] = None,
) -> Tuple[Any, str, str]:
    """Meluncurkan dashboard web Gradio SmartCare Logistics pada host dan port lokal."""
    demo = create_gradio_app(runtime=runtime)
    theme = gr.themes.Soft(primary_hue="teal", secondary_hue="slate")
    return demo.launch(
        server_name=server_name,
        server_port=server_port,
        share=share,
        prevent_thread_lock=prevent_thread_lock,
        quiet=quiet,
        theme=theme,
        css=CUSTOM_CSS,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="smartcare-web",
        description="Peluncur Antarmuka Web Interaktif Gradio SmartCare Logistics (Milestone 5).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Alamat host server Gradio (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7860, help="Port HTTP server Gradio (default: 7860).")
    parser.add_argument("--share", action="store_true", help="Aktifkan tautan publik Gradio share.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    launch_app(server_name=args.host, server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
