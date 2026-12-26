"""
SmartCare Logistics - Milestone 5: Antarmuka Web Interaktif Gradio & Integrasi Sistem.

Desain UI: Clinical Minimalist Light (gaya Linear / Claude / SaaS Medis Modern):
- Top navbar ramping dengan branding medis teal, badge model aktif, & tombol `+ Sesi Baru`
- Area chat lapang di sebelah kiri (62%) dengan chip skenario cepat & composer melayang
- Panel kanan `Transparency Inspector` (38%) berisi 3 kartu putih bersih:
  1. `MCP Tools Status`: status chip 6 alat FastMCP dengan indikator dot warna
  2. `Grounded Sources`: sitasi dokumen Permenkes/WHO, halaman, `chunk_id`, & label simulasi
  3. `ReAct Reasoning Trace`: accordion `<details>` per turn tanpa membocorkan *private CoT*
- Manajemen sesi *multi-turn*, *token/chunk streaming*, dan kontrol *Human-in-the-Loop*.
"""

import argparse
import asyncio
import copy
import html
import json
from pathlib import Path
import re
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
    _format_cit_tags_for_display,
)
from smartcare_logistics.cli import load_dotenv_file
from smartcare_logistics.grounding import (
    STATUS_INSUFFICIENT_EVIDENCE,
    STATUS_INVALID_CITATION,
    STATUS_INVALID_EVIDENCE,
    STATUS_OUT_OF_DOMAIN,
)
from smartcare_logistics.knowledge_base.embedding import check_embedding_model_availability
from smartcare_logistics.mcp_client import MCPToolBridge
from smartcare_logistics.mcp_server import create_mcp_server
from smartcare_logistics.observability import StructuredTraceLogger

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_WEB_DB_PATH = REPO_ROOT / "data" / "smartcare_web.db"
DEFAULT_TRACE_LOG_PATH = REPO_ROOT / "logs" / "trace.jsonl"

MCP_TOOL_CATALOG: List[Tuple[str, str, str]] = [
    ("check_inventory_stock", "M4 SQLite", "Cek stok obat, vaksin & syarat suhu"),
    ("get_shipment_status", "M4 SQLite", "Lacak status pengiriman & log suhu"),
    ("create_distribution_order", "M4 ACID", "Buat order distribusi transaksional"),
    ("optimize_delivery_route", "M1 Search", "Rute optimal Kab. Toba (UCS / A-Star)"),
    ("allocate_coldchain_fleet", "M2 CSP", "Alokasi armada AC-3 + MRV/LCV/FC"),
    ("search_policy_knowledge_base", "M3 RAG", "Pencarian Hybrid ChromaDB + BM25"),
]

WELCOME_EXAMPLES: List[str] = [
    "Berapa stok vaksin cold-chain di Pasar Balige dan rute terdekat ke RSUD Porsea?",
    "Bandingkan rute UCS dan A-star dari Pasar Balige ke RSU HKBP Balige.",
    "Alokasikan armada untuk pengiriman Sesi 1 ke RSUD Porsea dan RSU HKBP Balige.",
    "Berapa suhu penyimpanan vaksin sensitif beku di Puskesmas?",
]

DEMO_SCENARIOS: List[Tuple[str, str]] = [
    (
        "Cek Stok & Rute RSUD Porsea",
        "Periksa ketersediaan stok vaksin yang membutuhkan rantai dingin di Pasar Balige (FAC_S0_BALIGE) dan hitung rute terpendek ke RSUD Porsea (S1).",
    ),
    (
        "SOP Suhu Vaksin (Sitasi)",
        "Berapa standar suhu penyimpanan cold chain vaksin sensitif beku di Puskesmas dan cold box?",
    ),
    (
        "Alokasi Armada Sesi 1 (Lanjutan)",
        "Berdasarkan stok vaksin tersebut, alokasikan armada untuk sesi 1 (RSUD_Porsea, RSU_HKBP_Balige, Puskesmas_Tandang_Buhit, Puskesmas_Laguboti) tanpa membuat pesanan dulu.",
    ),
    (
        "Uji Tolak Topik Luar (OOD)",
        "Bagaimana resep bumbu memasak ikan mas arsik khas Balige Danau Toba?",
    ),
    (
        "Uji Tolak Tanpa Bukti (Near-OOD)",
        "Berapa gaji dan tunjangan apoteker penanggung jawab di Puskesmas menurut Permenkes 74 Tahun 2016?",
    ),
    (
        "Uji Koreksi Armada (Self-Correction)",
        "Kirimkan 10 vial vaksin DPT (INV_VAC_DPT_01) dari FAC_S0_BALIGE ke FAC_S1_PORSEA dengan shipment_id SHP-WEB-005. Coba gunakan kendaraan VEH_A2 terlebih dahulu; jika ditolak karena rantai dingin, koreksi sendiri ke armada cold-chain yang sesuai.",
    ),
]

CUSTOM_CSS = """
:root, .dark, body.dark, gradio-app, gradio-app.dark {
    --body-background-fill: #FAFAFA !important;
    --background-fill-primary: #FFFFFF !important;
    --background-fill-secondary: #FAFAFA !important;
    --block-background-fill: #FFFFFF !important;
    --panel-background-fill: #FFFFFF !important;
    --input-background-fill: #FFFFFF !important;
    --body-text-color: #111827 !important;
    --body-text-color-subdued: #4B5563 !important;
    --block-label-text-color: #111827 !important;
    --block-label-background-fill: #FFFFFF !important;
    --block-title-text-color: #991B1B !important;
    --border-color-primary: #E5E7EB !important;
    --border-color-accent: #FCA5A5 !important;
    --code-background-fill: #FEF2F2 !important;
    --color-accent: #DC2626 !important;
    --color-accent-soft: #FEF2F2 !important;
    --button-primary-background-fill: #DC2626 !important;
    --button-primary-background-fill-hover: #B91C1C !important;
    --button-primary-text-color: #FFFFFF !important;
    --button-primary-border-color: #DC2626 !important;
    --button-secondary-background-fill: #FFFFFF !important;
    --button-secondary-background-fill-hover: #FEF2F2 !important;
    --button-secondary-text-color: #991B1B !important;
    --button-secondary-border-color: #FCA5A5 !important;
    --chatbot-background-fill: #FFFFFF !important;
    --shadow-drop: none !important;
    color-scheme: light !important;
}
html, body, gradio-app {
    background-color: #FAFAFA !important;
    color: #111827 !important;
    margin: 0 !important;
    padding: 0 !important;
    width: 100% !important;
    overflow-x: hidden !important;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
}
.gradio-container {
    max-width: 100% !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding: 14px 22px !important;
    background-color: #FAFAFA !important;
    color: #111827 !important;
}
.gradio-container code {
    color: #991B1B !important;
    background: #FEF2F2 !important;
    border: 1px solid #FECACA !important;
    padding: 1px 5px !important;
    border-radius: 4px !important;
}
/* Force light theme on Gradio Chatbot, Accordion, Textbox & Slider */
.gr-box, .gr-panel, .block, .form, .accordion, [data-testid="chatbot"] {
    background-color: #FFFFFF !important;
    color: #111827 !important;
    border-color: #E5E7EB !important;
}
[data-testid="chatbot"] .wrapper,
[data-testid="chatbot"] .bubble-wrap,
[data-testid="chatbot"] .message-wrap,
[data-testid="chatbot"] .empty,
[data-testid="chatbot"] .placeholder {
    background-color: #FFFFFF !important;
    color: #374151 !important;
}
[data-testid="chatbot"] .placeholder {
    text-align: center !important;
    max-width: 520px !important;
    margin: auto !important;
    padding: 18px 22px !important;
    border-radius: 12px !important;
    border: 1px solid #E5E7EB !important;
    background: #FFFFFF !important;
}
.sc-welcome-card {
    background: #FFFFFF !important;
    border: 1px solid #FECACA !important;
    border-top: 3px solid #DC2626 !important;
    border-radius: 14px !important;
    padding: 20px 22px !important;
    margin-bottom: 10px !important;
}
.sc-welcome-head {
    margin-bottom: 14px;
}
.sc-welcome-badge {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    color: #991B1B;
    background: #FEF2F2;
    border: 1px solid #FECACA;
    border-radius: 999px;
    padding: 2px 10px;
    margin-bottom: 8px;
}
.sc-welcome-title {
    margin: 0 0 6px 0 !important;
    font-size: 1.2rem !important;
    font-weight: 700 !important;
    color: #111827 !important;
}
.sc-welcome-desc {
    margin: 0 !important;
    font-size: 0.88rem !important;
    color: #4B5563 !important;
    line-height: 1.5 !important;
}
.sc-example-grid {
    gap: 8px !important;
    margin-bottom: 8px !important;
}
.sc-example-card-btn button {
    background: #FFFFFF !important;
    border: 1px solid #E5E7EB !important;
    color: #111827 !important;
    border-radius: 10px !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    text-align: left !important;
    justify-content: flex-start !important;
    white-space: normal !important;
    line-height: 1.4 !important;
    padding: 10px 12px !important;
    min-height: 58px !important;
    box-shadow: none !important;
}
.sc-example-card-btn button:hover {
    background: #FEF2F2 !important;
    border-color: #FCA5A5 !important;
    color: #991B1B !important;
}
.sc-confirm-card {
    background: #FFFBEB !important;
    border: 1px solid #FDE68A !important;
    border-left: 4px solid #D97706 !important;
    border-radius: 12px !important;
    padding: 12px 14px !important;
    margin-top: 8px !important;
}
[data-testid="chatbot"] .placeholder h3 {
    color: #991B1B !important;
    font-size: 1.18rem !important;
    font-weight: 700 !important;
    margin: 0 0 10px 0 !important;
}
[data-testid="chatbot"] .placeholder p {
    color: #374151 !important;
    font-size: 0.92rem !important;
    line-height: 1.55 !important;
    margin: 0 !important;
}
[data-testid="chatbot"] .user {
    background-color: #FEF2F2 !important;
    border: 1px solid #FECACA !important;
    color: #111827 !important;
}
[data-testid="chatbot"] .bot {
    background-color: #FFFFFF !important;
    border: 1px solid #E5E7EB !important;
    color: #111827 !important;
}
.accordion > .label-wrap {
    background-color: #FFFFFF !important;
    color: #991B1B !important;
}
.accordion > .label-wrap span,
.accordion > .label-wrap svg {
    color: #991B1B !important;
}
/* Slim Top Navbar */
.sc-navbar-row {
    background: #FFFFFF !important;
    border: 1px solid #FECACA !important;
    border-top: 3px solid #DC2626 !important;
    border-radius: 12px !important;
    padding: 8px 16px !important;
    margin-bottom: 12px !important;
    align-items: center !important;
    box-shadow: 0 1px 4px rgba(220, 38, 38, 0.06) !important;
}
.sc-brand-wrap {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
}
.sc-brand-left {
    display: flex;
    align-items: center;
    gap: 10px;
}
.sc-logo-box {
    width: 34px;
    height: 34px;
    border-radius: 8px;
    background: #FEF2F2;
    border: 1px solid #FECACA;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}
.sc-brand-title {
    font-size: 1.08rem;
    font-weight: 700;
    color: #991B1B !important;
    letter-spacing: -0.01em;
}
.sc-brand-sub {
    font-size: 0.76rem;
    font-weight: 600;
    color: #B91C1C !important;
    background: #FEF2F2;
    border: 1px solid #FECACA;
    padding: 2px 10px;
    border-radius: 999px;
}
.sc-nav-pills {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}
.sc-nav-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.77rem;
    font-weight: 600;
    color: #1F2937 !important;
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    padding: 4px 10px;
    border-radius: 999px;
}
.sc-dot-green {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #10B981;
    display: inline-block;
}
.sc-dot-amber {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #F59E0B;
    display: inline-block;
}
.sc-dot-red {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #DC2626;
    display: inline-block;
}
.sc-dot-teal {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #DC2626;
    display: inline-block;
}
/* Chat Workspace & Floating Composer */
.sc-chat-stage {
    background: #FFFFFF !important;
    border: 1px solid #E5E7EB !important;
    border-radius: 14px !important;
    padding: 12px 14px !important;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04) !important;
}
.sc-chip-row {
    gap: 6px !important;
    margin-top: 6px !important;
    margin-bottom: 4px !important;
}
.sc-chip-btn button {
    background: #FFFFFF !important;
    border: 1px solid #FCA5A5 !important;
    color: #991B1B !important;
    border-radius: 999px !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    padding: 5px 12px !important;
    box-shadow: none !important;
}
.sc-chip-btn button:hover {
    background: #FEF2F2 !important;
    border-color: #DC2626 !important;
    color: #7F1D1D !important;
}
.sc-primary-btn button {
    background: #DC2626 !important;
    border: 1px solid #DC2626 !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
}
.sc-primary-btn button:hover {
    background: #B91C1C !important;
    border-color: #B91C1C !important;
}
.sc-composer {
    border: 1px solid #FCA5A5 !important;
    border-radius: 12px !important;
    padding: 6px 8px !important;
    background: #FFFFFF !important;
    margin-top: 8px !important;
    align-items: center !important;
    box-shadow: 0 2px 8px rgba(220, 38, 38, 0.05) !important;
}
.sc-composer textarea {
    border: none !important;
    box-shadow: none !important;
    background: #FFFFFF !important;
    color: #111827 !important;
}
/* Right Transparency Inspector */
.sc-inspector-header {
    font-size: 1.02rem;
    font-weight: 700;
    color: #991B1B !important;
    margin: 2px 0 8px 2px;
    letter-spacing: -0.01em;
}
.sc-card {
    background: #FFFFFF !important;
    border: 1px solid #E5E7EB !important;
    border-radius: 12px;
    padding: 12px 14px;
    margin-bottom: 10px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
.sc-card-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
}
.sc-card-title {
    font-size: 0.88rem;
    font-weight: 700;
    color: #991B1B !important;
}
.sc-meta-line {
    font-size: 0.76rem;
    color: #374151 !important;
    margin-bottom: 8px;
}
.sc-chip-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}
.sc-mcp-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid #FECACA;
    background: #FFF5F5;
    font-size: 0.75rem;
    color: #111827 !important;
}
.sc-mcp-chip-name {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-weight: 600;
    font-size: 0.72rem;
    color: #111827 !important;
}
.sc-mcp-chip-state {
    font-size: 0.68rem;
    font-weight: 700;
    color: #991B1B !important;
}
.sc-pill {
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.69rem;
    font-weight: 700;
    white-space: nowrap;
}
.sc-pill-ok { background: #ECFDF5; color: #047857 !important; border: 1px solid #A7F3D0; }
.sc-pill-run { background: #FEFCE8; color: #A16207 !important; border: 1px solid #FDE047; }
.sc-pill-err { background: #FEF2F2; color: #B91C1C !important; border: 1px solid #FECACA; }
.sc-pill-ready { background: #FEF2F2; color: #B91C1C !important; border: 1px solid #FECACA; }
.sc-pill-warn { background: #FFFBEB; color: #B45309 !important; border: 1px solid #FDE68A; }
.sc-cit-card {
    border: 1px solid #FECACA;
    border-left: 3px solid #DC2626;
    background: #FFFDFD;
    border-radius: 8px;
    padding: 9px 11px;
    margin-top: 8px;
    font-size: 0.80rem;
    color: #111827 !important;
}
.sc-sim-banner {
    border: 1px solid #FDE68A;
    border-left: 3px solid #D97706;
    background: #FFFBEB;
    color: #92400E !important;
    border-radius: 8px;
    padding: 8px 10px;
    margin-top: 8px;
    font-size: 0.78rem;
}
.sc-abstain-banner {
    border: 1px solid #FECACA;
    border-left: 3px solid #DC2626;
    background: #FEF2F2;
    color: #991B1B !important;
    border-radius: 8px;
    padding: 8px 10px;
    margin-top: 8px;
    font-size: 0.79rem;
}
details.sc-trace-turn {
    border: 1px solid #FECACA;
    border-radius: 10px;
    padding: 8px 10px;
    margin-bottom: 8px;
    background: #FFFFFF;
    color: #111827 !important;
}
details.sc-trace-turn > summary {
    cursor: pointer;
    font-weight: 600;
    font-size: 0.82rem;
    color: #991B1B !important;
}
.sc-trace-step {
    border: 1px solid #FEE2E2;
    background: #FFFDFD;
    border-radius: 8px;
    margin-top: 7px;
    padding: 7px 9px;
    font-size: 0.78rem;
    color: #111827 !important;
}
.sc-trace-code {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.72rem;
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    padding: 4px 6px;
    border-radius: 6px;
    margin-top: 4px;
    white-space: pre-wrap;
    word-break: break-word;
    color: #1F2937 !important;
}
"""

FORCE_LIGHT_JS = """
() => {
    document.documentElement.classList.remove('dark');
    document.body.classList.remove('dark');
    document.documentElement.style.colorScheme = 'light';
}
"""


_LATEX_RIGHTARROW_RE = re.compile(r"\$\s*\\+rightarrow\s*\$|\\+rightarrow(?=\s|$|[^A-Za-z])")
_LATEX_LEFTARROW_RE = re.compile(r"\$\s*\\+leftarrow\s*\$|\\+leftarrow(?=\s|$|[^A-Za-z])")
_LATEX_LEFTRIGHTARROW_RE = re.compile(r"\$\s*\\+leftrightarrow\s*\$|\\+leftrightarrow(?=\s|$|[^A-Za-z])")
_ASTAR_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])A\\?\*(?![A-Za-z0-9_])")


def format_markdown_display(text: Optional[str]) -> str:
    """Menormalisasi panah LaTeX (menjadi →) dan token `A*` (menjadi `A-star`) agar Markdown Gradio rapi."""
    if not text:
        return ""
    cleaned = _LATEX_LEFTRIGHTARROW_RE.sub("↔", text)
    cleaned = _LATEX_RIGHTARROW_RE.sub("→", cleaned)
    cleaned = _LATEX_LEFTARROW_RE.sub("←", cleaned)
    cleaned = _ASTAR_TOKEN_RE.sub("A-star", cleaned)
    return cleaned


def _default_tool_states() -> Dict[str, str]:
    return {name: "READY" for name, _, _ in MCP_TOOL_CATALOG}


def create_initial_session_state() -> Dict[str, Any]:
    """Membuat state sesi awal yang terisolasi untuk satu sesi browser Gradio."""
    return {
        "history": [],
        "turn_traces": [],
        "tool_states": _default_tool_states(),
        "turn_count": 0,
        "pending_order": None,
    }


def render_pending_order_html(pending_order: Optional[Dict[str, Any]]) -> str:
    """Merender kartu konfirmasi usulan pesanan distribusi sebelum dieksekusi ke SQLite."""
    if not pending_order or not isinstance(pending_order, dict):
        return ""
    preview = pending_order.get("preview") or {}
    args = pending_order.get("tool_args") or {}
    origin = html.escape(str(preview.get("origin_name") or args.get("origin_facility") or "-"))
    dest = html.escape(str(preview.get("destination_name") or args.get("destination_facility") or "-"))
    vehicle = html.escape(str(preview.get("vehicle_name") or args.get("vehicle_id") or "Belum dipilih"))
    route_txt = html.escape(format_markdown_display(str(preview.get("planned_route") or "-")))
    dist_txt = html.escape(str(preview.get("total_distance_km") if preview.get("total_distance_km") is not None else "-"))
    prio = html.escape(str(preview.get("priority_level") or args.get("priority_level") or "NORMAL"))
    weight = html.escape(str(pending_order.get("total_estimated_weight_kg") or "-"))
    items = preview.get("items") or args.get("items") or []
    items_desc = ", ".join(
        f"{html.escape(str(it.get('item_id')))} × {html.escape(str(it.get('quantity')))}"
        for it in items
    ) or "-"
    return f"""
    <div style="font-size:0.86rem;color:#111827;line-height:1.5;">
        <div style="font-weight:700;color:#92400E;margin-bottom:4px;">
            ⏳ Konfirmasi Pembuatan Pesanan Distribusi (DATA SIMULASI)
        </div>
        <div>
            <b>Asal:</b> {origin} &nbsp;→&nbsp; <b>Tujuan:</b> {dest}<br/>
            <b>Armada:</b> {vehicle} &nbsp;·&nbsp; <b>Rute:</b> {route_txt} ({dist_txt} km)<br/>
            <b>Item:</b> {items_desc} &nbsp;·&nbsp; <b>Estimasi Berat:</b> {weight} kg &nbsp;·&nbsp; <b>Prioritas:</b> {prio}
        </div>
        <div style="font-size:0.78rem;color:#78350F;margin-top:4px;">
            Pesanan belum disimpan ke database. Klik <b>Setujui</b> untuk menyimpan pesanan, atau <b>Batal</b> untuk membatalkan.
        </div>
    </div>
    """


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


def _dot_class(status: str) -> str:
    up = (status or "").upper()
    if up in ("OK", "ONLINE", "GROUNDED", "SUCCESS", "COMPLETED"):
        return "sc-dot-green"
    if up in ("RUNNING", "THINKING"):
        return "sc-dot-amber"
    if up in ("ERROR", "FAILED", "TRANSPORT_ERROR", "BUSINESS_ERROR", "OUT_OF_DOMAIN", "INVALID_CITATION"):
        return "sc-dot-red"
    return "sc-dot-teal"


def render_mcp_status_html(
    tool_states: Optional[Dict[str, str]] = None,
    *,
    connected: bool = False,
    transport: str = "in-memory",
    model_name: str = DEFAULT_GEMINI_MODEL,
    turn_count: int = 0,
    read_only_mode: bool = False,
    kb_warning: Optional[str] = None,
) -> str:
    """Merender kartu `MCP Tools Status` bergaya Clinical Minimalist chips dengan dot warna."""
    states = tool_states or _default_tool_states()
    srv_label = "ONLINE" if connected else "STANDBY"
    srv_cls = "sc-pill sc-pill-ok" if connected else "sc-pill sc-pill-ready"
    ro_badge = '<span class="sc-pill sc-pill-warn">READ-ONLY LOCK</span>' if read_only_mode else ""
    kb_warn_html = (
        f'<div class="sc-abstain-banner" style="margin-top:8px;">⚠️ {html.escape(kb_warning)}</div>'
        if kb_warning
        else ""
    )

    chips_html: List[str] = []
    for name, module_tag, desc in MCP_TOOL_CATALOG:
        st = states.get(name, "READY")
        dot_cls = _dot_class(st)
        title_attr = html.escape(f"{module_tag} · {desc} ({st})")
        chips_html.append(
            f"""
            <div class="sc-mcp-chip" title="{title_attr}">
                <span class="{dot_cls}"></span>
                <span class="sc-mcp-chip-name">{html.escape(name)}</span>
                <span class="sc-mcp-chip-state">{html.escape(st)}</span>
            </div>
            """
        )

    return f"""
    <div class="sc-card">
        <div class="sc-card-head">
            <span class="sc-card-title">MCP Tools Status (6 Alat)</span>
            <span style="display:flex;gap:6px;align-items:center;">
                {ro_badge}
                <span class="{srv_cls}">MCP: {html.escape(srv_label)} ({html.escape(transport)})</span>
            </span>
        </div>
        <div class="sc-meta-line">
            Model: <code>{html.escape(model_name)}</code> &nbsp;·&nbsp;
            Turn Sesi: <b>{int(turn_count)}</b>
        </div>
        <div class="sc-chip-grid">
            {''.join(chips_html)}
        </div>
        {kb_warn_html}
    </div>
    """


def render_grounded_sources_html(response: Optional[AgentResponse] = None) -> str:
    """Merender kartu `Grounded Sources` bergaya Clinical Minimalist dengan badge & kutipan."""
    if response is None:
        return """
        <div class="sc-card">
            <div class="sc-card-head">
                <span class="sc-card-title">Grounded Sources</span>
                <span class="sc-pill sc-pill-ready">MENUNGGU KUERI</span>
            </div>
            <div style="font-size:0.80rem;color:#64748B;line-height:1.45;">
                Ajukan pertanyaan untuk memverifikasi rujukan dokumen Permenkes/WHO
                (lengkap dengan halaman dan <code>chunk_id</code>) serta label provenance simulasi.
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
            score_txt = f" · Skor {float(score):.4f}" if isinstance(score, (int, float)) else ""
            excerpt = html.escape(str(cit.get("excerpt", "")).strip())
            if len(excerpt) > 260:
                excerpt = excerpt[:257] + "..."
            blocks.append(
                f"""
                <div class="sc-cit-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
                        <span style="font-weight:700;color:#0F172A;">
                            {idx}. [{doc_id}] {doc_name} — Hal. {page_no}
                        </span>
                        <span class="sc-pill sc-pill-ok">GROUNDED</span>
                    </div>
                    <div style="color:#64748B;font-size:0.73rem;margin:3px 0;">
                        {doc_title} · <code>{chunk_id}</code>{html.escape(score_txt)}
                    </div>
                    {f'<div style="color:#334155;margin-top:4px;line-height:1.4;">&ldquo;{excerpt}&rdquo;</div>' if excerpt else ''}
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
                🛡️ <b>Mitigasi Halusinasi ({html.escape(g_status)}):</b>
                Agen melakukan <i>abstention</i> aman karena bukti korpus tidak ditemukan atau tidak mencukupi.
            </div>
            """
        )

    if not blocks:
        blocks.append(
            '<div style="font-size:0.80rem;color:#64748B;">'
            "Tidak ada sitasi dokumen korpus maupun data operasional MCP yang digunakan pada respons ini."
            "</div>"
        )

    return f"""
    <div class="sc-card">
        <div class="sc-card-head">
            <span class="sc-card-title">Grounded Sources</span>
            <span class="{pill_cls}">{html.escape(g_status)}</span>
        </div>
        <div class="sc-meta-line">
            Sumber: <b>{html.escape(', '.join(response.source_types) if response.source_types else 'NONE')}</b>
            &nbsp;·&nbsp; Sitasi Terverifikasi: <b>{len(response.verified_citations)}</b>
        </div>
        {''.join(blocks)}
    </div>
    """


def render_reasoning_trace_html(
    turn_traces: Optional[List[Dict[str, Any]]] = None,
    *,
    live_events: Optional[List[str]] = None,
) -> str:
    """Merender accordion `<details>` jejak penalaran ReAct bergaya timeline bersih."""
    sections: List[str] = []

    if live_events:
        items = "".join(f"<li>{html.escape(format_markdown_display(ev))}</li>" for ev in live_events[-8:])
        sections.append(
            f"""
            <details class="sc-trace-turn" open>
                <summary>⚡ Siklus ReAct Sedang Berjalan...</summary>
                <ul style="margin:6px 0 0 18px;padding:0;font-size:0.78rem;color:#B91C1C;">
                    {items}
                </ul>
            </details>
            """
        )

    traces = list(turn_traces or [])
    if not traces and not live_events:
        return (
            '<div style="font-size:0.80rem;color:#4B5563;padding:4px 2px;line-height:1.45;">'
            "Belum ada jejak penalaran. Kirim pertanyaan untuk memeriksa langkah "
            "<i>Thought → Action → Observation → Self-Correction</i> secara transparan."
            "</div>"
        )

    total = len(traces)
    for idx in range(total - 1, -1, -1):
        entry = traces[idx]
        is_latest = idx == total - 1 and not live_events
        open_attr = " open" if is_latest else ""
        turn_no = entry.get("turn_number", idx + 1)
        q_preview = html.escape(str(entry.get("user_query", ""))[:85])
        final_status = html.escape(str(entry.get("final_status", "-")))
        g_status = html.escape(str(entry.get("grounding_status", "-")))
        steps = entry.get("steps") or []

        steps_html: List[str] = []
        for st in steps:
            act = html.escape(str(st.get("action_type", "")))
            tool = html.escape(str(st.get("tool_name") or "-"))
            obs_st = html.escape(str(st.get("observation_status", "")))
            step_g = html.escape(str(st.get("grounding_status") or ""))
            summary = html.escape(format_markdown_display(str(st.get("observation_summary") or "")))
            corr = html.escape(format_markdown_display(str(st.get("self_correction_note") or "")))
            args_obj = st.get("tool_args")
            args_str = ""
            if args_obj is not None:
                args_str = html.escape(json.dumps(args_obj, ensure_ascii=False))

            pill_cls = _status_pill_class(obs_st if obs_st else act)
            steps_html.append(
                f"""
                <div class="sc-trace-step">
                    <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
                        <span>
                            <b>[{html.escape(str(st.get('step_index', '?')))}] {act}</b>
                            {f' · <code>{tool}</code>' if tool != '-' else ''}
                        </span>
                        <span style="display:inline-flex;gap:4px;align-items:center;">
                            <span class="{pill_cls}">{obs_st}</span>
                            {f'<span class="sc-pill sc-pill-ready">{step_g}</span>' if step_g else ''}
                        </span>
                    </div>
                    {f'<div class="sc-trace-code">Args: {args_str}</div>' if args_str else ''}
                    {f'<div style="color:#334155;margin-top:4px;"><b>Observation:</b> {summary}</div>' if summary else ''}
                    {f'<div style="color:#B45309;margin-top:3px;"><b>Self-Correction:</b> {corr}</div>' if corr else ''}
                </div>
                """
            )

        sections.append(
            f"""
            <details class="sc-trace-turn"{open_attr}>
                <summary>
                    Turn #{turn_no} · {final_status} ({g_status}) — &ldquo;{q_preview}&rdquo;
                </summary>
                <div style="font-size:0.73rem;color:#64748B;margin-top:4px;">
                    Session: <code>{html.escape(str(entry.get('session_id', '-')))}</code>
                    &nbsp;·&nbsp; Iterasi: {html.escape(str(entry.get('iterations_used', 0)))}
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
        preload_kb: bool = False,
        trace_log_path: Optional[Path] = None,
    ) -> None:
        self.environ = dict(environ) if environ is not None else load_dotenv_file()
        self.base_config = base_config or AgentConfig.from_env(
            environ=self.environ,
            require_api_key=False,
        )
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_WEB_DB_PATH
        if trace_log_path is not None:
            resolved_log_path = Path(trace_log_path)
        elif self.environ.get("SMARTCARE_TRACE_LOG_PATH", "").strip():
            resolved_log_path = Path(self.environ["SMARTCARE_TRACE_LOG_PATH"].strip())
        elif db_path is None:
            resolved_log_path = DEFAULT_TRACE_LOG_PATH
        else:
            resolved_log_path = self.db_path.parent / "trace.jsonl"
        self.trace_logger = StructuredTraceLogger(log_path=resolved_log_path)
        self.llm_client = llm_client
        self.stream_delay_seconds = float(stream_delay_seconds)
        self.kb_startup_error: Optional[str] = None
        self.kb_model_status: Dict[str, Any] = (
            {"available": True, "source": "injected", "message": "Retriever terinjeksi."}
            if retriever is not None
            else check_embedding_model_availability()
        )
        should_preload = bool(preload_kb and retriever is None)
        if should_preload and not self.kb_model_status["available"]:
            self.kb_startup_error = str(self.kb_model_status["message"])
            should_preload = False

        try:
            self._mcp_server = create_mcp_server(
                db_path=self.db_path,
                retriever=retriever,
                auto_seed=True,
                preload_kb=should_preload,
            )
        except Exception as exc:
            self.kb_startup_error = sanitize_error_text(str(exc), self.base_config.gemini_api_key)
            self._mcp_server = create_mcp_server(
                db_path=self.db_path,
                retriever=retriever,
                auto_seed=True,
                preload_kb=False,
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
            "Silakan ketik pertanyaan atau pilih salah satu contoh pertanyaan sebelum menekan Kirim."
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
        trace_logger=runtime.trace_logger,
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
                require_order_confirmation=True,
                stream_tokens=True,
            )
        finally:
            await event_queue.put(None)

    agent_task = asyncio.create_task(_run_agent())
    response: Optional[AgentResponse] = None
    streamed_live_tokens = False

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
            elif ev_type == "token":
                acc_text = str(ev.get("text") or "")
                if acc_text.strip():
                    streamed_live_tokens = True
                    preview = format_markdown_display(
                        _format_cit_tags_for_display(
                            sanitize_error_text(acc_text, config.gemini_api_key)
                        )
                    )
                    messages[-1] = {"role": "assistant", "content": preview}
            elif ev_type == "guardrail_block":
                live_events.append(
                    f"Guardrail Keamanan: {ev.get('reason') or 'Permintaan diblokir.'}"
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
    display_text = format_markdown_display(display_text)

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
    state["pending_order"] = response.pending_order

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

    if streamed_live_tokens:
        messages[-1] = {"role": "assistant", "content": display_text}
        yield ("", messages, state, sources_html, trace_html, mcp_html)
    else:
        stream_chunks = _chunk_text_for_streaming(display_text, words_per_chunk=8)
        for idx, chunk in enumerate(stream_chunks):
            messages[-1] = {"role": "assistant", "content": chunk}
            yield ("", messages, state, sources_html, trace_html, mcp_html)
            if runtime.stream_delay_seconds > 0 and idx < len(stream_chunks) - 1:
                await asyncio.sleep(runtime.stream_delay_seconds)


async def approve_pending_order(
    runtime: SmartCareWebRuntime,
    chat_history: Optional[List[Dict[str, str]]],
    session_state: Optional[Dict[str, Any]],
    *,
    model_name: str = DEFAULT_GEMINI_MODEL,
    read_only_mode: bool = False,
) -> Tuple[List[Dict[str, str]], Dict[str, Any], str, str, str]:
    """Menjalankan `create_distribution_order` (dry_run=False) HANYA setelah pengguna menekan Setujui."""
    state = copy.deepcopy(session_state) if session_state else create_initial_session_state()
    messages: List[Dict[str, str]] = list(chat_history or [])
    pending = state.get("pending_order")
    tool_states = dict(state.get("tool_states") or _default_tool_states())

    if not pending or not isinstance(pending, dict) or not isinstance(pending.get("tool_args"), dict):
        messages.append({
            "role": "assistant",
            "content": "ℹ️ Tidak ada usulan pesanan distribusi yang menunggu persetujuan.",
        })
        return (
            messages,
            state,
            render_grounded_sources_html(None),
            render_reasoning_trace_html(state.get("turn_traces")),
            render_mcp_status_html(
                tool_states,
                connected=False,
                model_name=model_name or runtime.base_config.model_name,
                turn_count=state.get("turn_count", 0),
                read_only_mode=read_only_mode,
            ),
        )

    if read_only_mode:
        messages.append({
            "role": "assistant",
            "content": "⛔ **[ORDER_NOT_AUTHORIZED]** Mode Read-Only aktif. Nonaktifkan Mode Read-Only jika ingin menyetujui pesanan.",
        })
        return (
            messages,
            state,
            render_grounded_sources_html(None),
            render_reasoning_trace_html(state.get("turn_traces")),
            render_mcp_status_html(
                tool_states,
                connected=False,
                model_name=model_name or runtime.base_config.model_name,
                turn_count=state.get("turn_count", 0),
                read_only_mode=True,
            ),
        )

    config = runtime.build_turn_config(model_name=model_name, require_api_key=False)
    bridge = runtime.create_bridge(config)
    exec_args = dict(pending["tool_args"])
    exec_args["dry_run"] = False
    async with bridge:
        call_res = await bridge.call_tool(
            "create_distribution_order",
            exec_args,
            timeout=config.mcp_call_timeout_seconds,
        )

    state["pending_order"] = None
    data = call_res.get("data") or {}
    if call_res.get("ok"):
        shp = data.get("shipment") or {}
        shp_id = shp.get("shipment_id", "-")
        route_txt = format_markdown_display(str(shp.get("planned_route") or "-"))
        msg = (
            f"✅ **Pesanan Distribusi Disetujui & Dibuat (`{shp_id}`)**\n"
            f"- Tujuan: `{shp.get('destination_facility_id', '-')}` · Armada: `{shp.get('vehicle_id', '-')}`\n"
            f"- Rute: {route_txt} ({shp.get('total_distance_km', '-')} km)\n\n"
            f"[DATA SIMULASI — Informasi berasal dari SQLite simulasi SmartCare Logistics.]"
        )
        tool_states["create_distribution_order"] = "OK"
    else:
        err_msg = sanitize_error_text(
            str(call_res.get("message") or data.get("message") or "Gagal membuat pesanan."),
            config.gemini_api_key,
        )
        msg = f"❌ **Pembuatan pesanan gagal setelah persetujuan:** {err_msg}"
        tool_states["create_distribution_order"] = "ERROR"

    messages.append({"role": "assistant", "content": format_markdown_display(msg)})
    state_history: List[Dict[str, str]] = list(state.get("history") or [])
    state_history.append({"role": "assistant", "content": msg})
    state["history"] = state_history[-20:]
    state["tool_states"] = tool_states

    return (
        messages,
        state,
        render_grounded_sources_html(None),
        render_reasoning_trace_html(state.get("turn_traces")),
        render_mcp_status_html(
            tool_states,
            connected=True,
            transport=bridge.transport_mode,
            model_name=config.model_name,
            turn_count=state.get("turn_count", 0),
            read_only_mode=read_only_mode,
        ),
    )


def cancel_pending_order(
    runtime: SmartCareWebRuntime,
    chat_history: Optional[List[Dict[str, str]]],
    session_state: Optional[Dict[str, Any]],
    *,
    model_name: str = DEFAULT_GEMINI_MODEL,
    read_only_mode: bool = False,
) -> Tuple[List[Dict[str, str]], Dict[str, Any], str, str, str]:
    """Membatalkan usulan pesanan tanpa menulis apa pun ke SQLite."""
    state = copy.deepcopy(session_state) if session_state else create_initial_session_state()
    messages: List[Dict[str, str]] = list(chat_history or [])
    state["pending_order"] = None
    tool_states = dict(state.get("tool_states") or _default_tool_states())
    messages.append({
        "role": "assistant",
        "content": "❌ **Pesanan dibatalkan oleh pengguna.** Tidak ada perubahan pada stok atau database pengiriman.",
    })
    return (
        messages,
        state,
        render_grounded_sources_html(None),
        render_reasoning_trace_html(state.get("turn_traces")),
        render_mcp_status_html(
            tool_states,
            connected=False,
            model_name=model_name or runtime.base_config.model_name,
            turn_count=state.get("turn_count", 0),
            read_only_mode=read_only_mode,
        ),
    )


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
    """Membangun purwarupa dashboard web Gradio SmartCare Logistics bergaya Clinical Minimalist Light."""
    rt = runtime or SmartCareWebRuntime()
    initial_state = create_initial_session_state()
    safe_model_label = html.escape(rt.base_config.model_name)

    with gr.Blocks(title="SmartCare Logistics — Medical AI Copilot (Toba)", fill_width=True) as demo:
        session_state = gr.State(value=initial_state)

        # Slim Top Navigation Bar (Putih - Merah Medis)
        with gr.Row(elem_classes=["sc-navbar-row"]):
            with gr.Column(scale=9):
                gr.HTML(
                    f"""
                    <div class="sc-brand-wrap">
                        <div class="sc-brand-left">
                            <span class="sc-logo-box" aria-hidden="true">
                                <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
                                    <path d="M12 4v16M4 12h16" stroke="#DC2626" stroke-width="2.8" stroke-linecap="round"/>
                                </svg>
                            </span>
                            <span class="sc-brand-title">SmartCare Logistics</span>
                            <span class="sc-brand-sub">Medical AI Copilot (Toba)</span>
                        </div>
                        <div class="sc-nav-pills">
                            <span class="sc-nav-pill"><span class="sc-dot-green"></span>MCP Active (6 Tools)</span>
                            <span class="sc-nav-pill">Model: {safe_model_label}</span>
                            <span class="sc-nav-pill">M1 · M2 · M3 · M4 · M5</span>
                        </div>
                    </div>
                    """
                )
            with gr.Column(scale=2, min_width=130):
                reset_btn = gr.Button("+ Sesi Baru", variant="primary", size="sm", elem_classes=["sc-primary-btn"])

        # Main 2-Column Workspace (Left ~62% Chat, Right ~38% Transparency Inspector)
        with gr.Row():
            with gr.Column(scale=8, elem_classes=["sc-chat-stage"]):
                with gr.Column(visible=True, elem_classes=["sc-welcome-card"]) as welcome_card:
                    gr.HTML(
                        """
                        <div class="sc-welcome-head">
                            <span class="sc-welcome-badge">Kabupaten Toba · Depot Simulasi Pasar Balige</span>
                            <h2 class="sc-welcome-title">Asisten Logistik Farmasi RS Kabupaten Toba</h2>
                            <p class="sc-welcome-desc">
                                Cek stok vaksin simulasi, optimasi rute ke 7 faskes tujuan Toba, alokasi armada rantai dingin, serta verifikasi SOP Kemenkes dan WHO bersitasi resmi.
                            </p>
                        </div>
                        """
                    )
                    example_bindings: List[Tuple[gr.Button, str]] = []
                    with gr.Row(elem_classes=["sc-example-grid"]):
                        for prompt_text in WELCOME_EXAMPLES[:2]:
                            ex_btn = gr.Button(prompt_text, size="sm", elem_classes=["sc-example-card-btn"])
                            example_bindings.append((ex_btn, prompt_text))
                    with gr.Row(elem_classes=["sc-example-grid"]):
                        for prompt_text in WELCOME_EXAMPLES[2:4]:
                            ex_btn = gr.Button(prompt_text, size="sm", elem_classes=["sc-example-card-btn"])
                            example_bindings.append((ex_btn, prompt_text))

                chatbot = gr.Chatbot(
                    value=[],
                    visible=False,
                    show_label=False,
                    height=520,
                    layout="bubble",
                    buttons=["copy", "copy_all"],
                    placeholder="Mulai percakapan logistik farmasi Kabupaten Toba.",
                )

                with gr.Column(visible=False, elem_classes=["sc-confirm-card"]) as order_confirm_box:
                    order_confirm_html = gr.HTML(value="")
                    with gr.Row():
                        approve_order_btn = gr.Button(
                            "Setujui", variant="primary", size="sm", elem_classes=["sc-primary-btn"]
                        )
                        cancel_order_btn = gr.Button(
                            "Batal", variant="secondary", size="sm", elem_classes=["sc-chip-btn"]
                        )

                with gr.Row(elem_classes=["sc-composer"]):
                    query_box = gr.Textbox(
                        placeholder="Tanyakan stok vaksin di Pasar Balige, rute UCS atau A-star, alokasi armada, atau SOP rantai dingin...",
                        lines=2,
                        scale=6,
                        show_label=False,
                        container=False,
                    )
                    send_btn = gr.Button("Kirim", variant="primary", scale=1, min_width=90, elem_classes=["sc-primary-btn"])

                demo_bindings: List[Tuple[gr.Button, str]] = []
                with gr.Accordion("Template Pertanyaan Uji", open=False):
                    with gr.Row(elem_classes=["sc-chip-row"]):
                        for btn_label, prompt_text in DEMO_SCENARIOS[:3]:
                            btn = gr.Button(btn_label, size="sm", elem_classes=["sc-chip-btn"])
                            demo_bindings.append((btn, prompt_text))
                    with gr.Row(elem_classes=["sc-chip-row"]):
                        for btn_label, prompt_text in DEMO_SCENARIOS[3:]:
                            btn = gr.Button(btn_label, size="sm", elem_classes=["sc-chip-btn"])
                            demo_bindings.append((btn, prompt_text))

                for ex_btn, prompt_text in example_bindings:
                    ex_btn.click(lambda p=prompt_text: p, inputs=None, outputs=query_box)
                for btn, prompt_text in demo_bindings:
                    btn.click(lambda p=prompt_text: p, inputs=None, outputs=query_box)

            with gr.Column(scale=5):
                gr.HTML('<div class="sc-inspector-header">Transparency Inspector</div>')
                mcp_status_panel = gr.HTML(
                    value=render_mcp_status_html(
                        initial_state["tool_states"],
                        connected=False,
                        model_name=rt.base_config.model_name,
                        turn_count=0,
                        kb_warning=rt.kb_startup_error,
                    )
                )
                sources_panel = gr.HTML(value=render_grounded_sources_html(None))
                with gr.Accordion("ReAct Reasoning Trace", open=True):
                    trace_panel = gr.HTML(value=render_reasoning_trace_html([]))

                with gr.Accordion("Pengaturan & Kontrol Human-in-the-Loop", open=False):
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
            async for q_val, chat_val, st_val, src_val, tr_val, mcp_val in stream_chat_turn(
                rt,
                msg,
                hist,
                st,
                model_name=mdl,
                max_iterations=int(mx_it),
                read_only_mode=bool(ro_mode),
            ):
                pending = (st_val or {}).get("pending_order")
                yield (
                    q_val,
                    gr.update(value=chat_val, visible=True),
                    gr.update(visible=False),
                    gr.update(visible=bool(pending)),
                    render_pending_order_html(pending),
                    st_val,
                    src_val,
                    tr_val,
                    mcp_val,
                )

        def _on_reset(mdl: str, ro_mode: bool):
            q_val, chat_val, st_val, src_val, tr_val, mcp_val = reset_session(
                rt, model_name=mdl, read_only_mode=bool(ro_mode)
            )
            return (
                q_val,
                gr.update(value=chat_val, visible=False),
                gr.update(visible=True),
                gr.update(visible=False),
                "",
                st_val,
                src_val,
                tr_val,
                mcp_val,
            )

        async def _on_approve_order(
            hist: List[Dict[str, str]],
            st: Dict[str, Any],
            mdl: str,
            ro_mode: bool,
        ):
            chat_val, st_val, src_val, tr_val, mcp_val = await approve_pending_order(
                rt,
                hist,
                st,
                model_name=mdl,
                read_only_mode=bool(ro_mode),
            )
            pending = (st_val or {}).get("pending_order")
            return (
                gr.update(value=chat_val, visible=True),
                gr.update(visible=bool(pending)),
                render_pending_order_html(pending),
                st_val,
                src_val,
                tr_val,
                mcp_val,
            )

        def _on_cancel_order(
            hist: List[Dict[str, str]],
            st: Dict[str, Any],
            mdl: str,
            ro_mode: bool,
        ):
            chat_val, st_val, src_val, tr_val, mcp_val = cancel_pending_order(
                rt,
                hist,
                st,
                model_name=mdl,
                read_only_mode=bool(ro_mode),
            )
            return (
                gr.update(value=chat_val, visible=True),
                gr.update(visible=False),
                "",
                st_val,
                src_val,
                tr_val,
                mcp_val,
            )

        outputs = [
            query_box,
            chatbot,
            welcome_card,
            order_confirm_box,
            order_confirm_html,
            session_state,
            sources_panel,
            trace_panel,
            mcp_status_panel,
        ]
        confirm_outputs = [
            chatbot,
            order_confirm_box,
            order_confirm_html,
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
        approve_order_btn.click(
            _on_approve_order,
            inputs=[chatbot, session_state, model_input, read_only_checkbox],
            outputs=confirm_outputs,
        )
        cancel_order_btn.click(
            _on_cancel_order,
            inputs=[chatbot, session_state, model_input, read_only_checkbox],
            outputs=confirm_outputs,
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
    preload_kb: bool = True,
) -> Tuple[Any, str, str]:
    """Meluncurkan dashboard web Gradio SmartCare Logistics pada host dan port lokal."""
    active_runtime = runtime or SmartCareWebRuntime(preload_kb=preload_kb)
    if not quiet:
        if active_runtime.kb_startup_error:
            print(f"[WARN] Knowledge Base M3: {active_runtime.kb_startup_error}")
        elif active_runtime.kb_model_status.get("available"):
            print(f"[INFO] Knowledge Base M3: {active_runtime.kb_model_status.get('message')}")
    demo = create_gradio_app(runtime=active_runtime)
    theme = gr.themes.Soft(primary_hue="red", neutral_hue="slate")
    return demo.launch(
        server_name=server_name,
        server_port=server_port,
        share=share,
        prevent_thread_lock=prevent_thread_lock,
        quiet=quiet,
        theme=theme,
        css=CUSTOM_CSS,
        js=FORCE_LIGHT_JS,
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
