"""
Pengujian Sub-tahap 3D: Antarmuka CLI (`smartcare_logistics.cli`).

Menguji secara deterministik (tanpa memanggil Gemini API nyata):
1. CLI berhasil memulai agent dengan konfigurasi valid (termasuk dukungan `.env`).
2. CLI menolak ketika `GEMINI_API_KEY` tidak tersedia atau placeholder.
3. CLI menerima pertanyaan dan menampilkan jawaban agent.
4. CLI menampilkan sitasi terverifikasi.
5. CLI mempertahankan label DATA SIMULASI.
6. CLI menampilkan `AgentTrace` yang aman (`--show-trace`).
7. CLI tidak menampilkan private chain-of-thought (`part.thought`) maupun API key.
8. CLI menangani kegagalan Gemini API secara aman tanpa traceback mentah.
9. CLI menangani kegagalan MCP Server secara aman tanpa traceback mentah.
10. CLI menutup koneksi MCP Client dengan benar (`bridge.close()` dipanggil selalu).
11. CLI menangani Ctrl+C (`KeyboardInterrupt`) serta perintah keluar (`exit`/`quit`).
12. Opsi `--help`, `--model`, dan `--max-iterations` berfungsi.
"""

import io
import os
import subprocess
import sys
from pathlib import Path

import pytest
from google.genai import errors as genai_errors
from google.genai import types

from smartcare_logistics.cli import build_arg_parser, load_dotenv_file, run_cli_session
from smartcare_logistics.mcp_client import MCPToolBridge
from smartcare_logistics.mcp_server import create_mcp_server


class _ReplayCLIAdapter:
    def __init__(self, callbacks):
        self._callbacks = list(callbacks)
        self.calls = []

    async def generate_content(self, *, model, contents, config):
        idx = len(self.calls)
        self.calls.append(
            {"model": model, "contents": list(contents), "config": config}
        )
        fn = self._callbacks[idx]
        res = fn(idx, contents)
        if isinstance(res, Exception):
            raise res
        return res


def _fc(name, args, *, thought_secret=None):
    parts = []
    if thought_secret:
        parts.append(types.Part(text=thought_secret, thought=True))
    parts.append(types.Part.from_function_call(name=name, args=args))
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts))]
    )


def _txt(text, *, thought_secret=None):
    parts = []
    if thought_secret:
        parts.append(types.Part(text=thought_secret, thought=True))
    parts.append(types.Part.from_text(text=text))
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts))]
    )


class _StubRetriever:
    def search(
        self, query: str, mode: str = "hybrid", top_k: int = 5, where_filter=None
    ):
        return {
            "query": query,
            "mode": mode,
            "status": "OK",
            "is_out_of_domain": False,
            "rejected": False,
            "has_sufficient_evidence": True,
            "top_similarity": 0.90,
            "latency_ms": 4.0,
            "results": [
                {
                    "chunk_id": "DOC06_P112_C001",
                    "text": (
                        "Suhu bagian dalam cold room berkisar antara 2°C s.d 8°C untuk "
                        "menyimpan vaksin freeze sensitive (vaksin sensitif beku)."
                    ),
                    "rrf_score": 0.99,
                    "dense_similarity": 0.90,
                    "bm25_score": 31.0,
                    "metadata": {
                        "document_id": "DOC06",
                        "file_name": "DOC06_Modul_Pelatihan_Imunisasi.pdf",
                        "title": "Modul Pelatihan Imunisasi",
                        "page_start": 112,
                    },
                }
            ],
        }


class _TrackingBridge(MCPToolBridge):
    """MCPToolBridge terisolasi yang melacak apakah `close()` dipanggil saat CLI berakhir."""

    def __init__(self, server):
        super().__init__(server=server)
        self.close_called = 0

    async def close(self) -> None:
        self.close_called += 1
        await super().close()


# ----------------------------------------------------------------------
# 1 & 12. --help, KONFIGURASI VALID, .env, & PENOLAKAN API KEY KOSONG
# ----------------------------------------------------------------------


def test_cli_help_and_argparse_options():
    """Skenario 12: Opsi --help, --model, --max-iterations, dan --show-trace tersedia."""
    parser = build_arg_parser()
    help_text = parser.format_help()
    assert "--model" in help_text
    assert "--max-iterations" in help_text
    assert "--show-trace" in help_text
    assert "--query" in help_text

    proc = subprocess.run(
        [sys.executable, "-m", "smartcare_logistics.cli", "--help"],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parent.parent / "src"),
        },
        check=False,
    )
    assert proc.returncode == 0
    assert "smartcare-agent" in proc.stdout


@pytest.mark.anyio
async def test_cli_rejects_missing_api_key_without_traceback():
    """Skenario 2: CLI menolak ketika GEMINI_API_KEY tidak diset tanpa mencetak traceback."""
    out = io.StringIO()
    err = io.StringIO()
    code = await run_cli_session(
        ["--query", "Apa standar suhu vaksin?"],
        environ={},
        stdout=out,
        stderr=err,
        llm_client=None,
    )
    assert code == 1
    assert "GEMINI_API_KEY" in err.getvalue()
    assert "Traceback" not in err.getvalue()


def test_cli_loads_dotenv_safely_without_overriding_env(tmp_path):
    """Skenario 1: Pemuatan `.env` berjalan memakai stdlib tanpa menimpa env yang sudah diset."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        'GEMINI_API_KEY="placeholder_from_dotenv"\nSMARTCARE_AGENT_MAX_ITERATIONS=5\n',
        encoding="utf-8",
    )
    loaded = load_dotenv_file(dotenv_path=env_file, base_environ={"EXISTING_VAR": "1"})
    assert loaded["GEMINI_API_KEY"] == "placeholder_from_dotenv"
    assert loaded["SMARTCARE_AGENT_MAX_ITERATIONS"] == "5"
    assert loaded["EXISTING_VAR"] == "1"

    # Env eksplisit tidak tertimpa oleh .env
    overridden = load_dotenv_file(
        dotenv_path=env_file,
        base_environ={"GEMINI_API_KEY": "explicit_env_value"},
    )
    assert overridden["GEMINI_API_KEY"] == "explicit_env_value"

    # Komentar inline pada nilai tak berpetik tetap bersih
    env_inline = tmp_path / ".env.inline"
    env_inline.write_text(
        "SMARTCARE_AGENT_MAX_ITERATIONS=6 # batas iterasi\nGEMINI_API_KEY=tok_abc # komentar\n",
        encoding="utf-8",
    )
    loaded_inline = load_dotenv_file(dotenv_path=env_inline, base_environ={})
    assert loaded_inline["SMARTCARE_AGENT_MAX_ITERATIONS"] == "6"
    assert loaded_inline["GEMINI_API_KEY"] == "tok_abc"


# ----------------------------------------------------------------------
# 3, 4, 6, 7, 10. PERTANYAAN RAG, SITASI, TRACE, PRIVATE THOUGHT, & CLOSE
# ----------------------------------------------------------------------


@pytest.mark.anyio
async def test_cli_rag_question_displays_citations_trace_and_hides_private_thought(
    tmp_path,
):
    """Skenario 1, 3, 4, 6, 7, 10: CLI menampilkan jawaban, sitasi, trace aman, & menutup MCP."""
    server = create_mcp_server(
        db_path=tmp_path / "cli_rag.db", retriever=_StubRetriever(), auto_seed=True
    )
    bridge = _TrackingBridge(server=server)
    secret_cot = "SECRET_CLI_THOUGHT_DO_NOT_PRINT"
    sentinel_key = "sentinel_cli_key_9988"

    adapter = _ReplayCLIAdapter(
        [
            lambda _i, _c: _fc(
                "search_policy_knowledge_base",
                {
                    "query": "Berapa suhu penyimpanan vaksin yang sensitif terhadap pembekuan?"
                },
                thought_secret=secret_cot,
            ),
            lambda _i, _c: _txt(
                "Vaksin sensitif beku disimpan pada 2°C s.d. 8°C [CIT:DOC06_P112_C001|DOC06|112].",
                thought_secret=secret_cot,
            ),
        ]
    )

    out = io.StringIO()
    err = io.StringIO()
    code = await run_cli_session(
        [
            "--model",
            "gemini-2.5-flash",
            "--max-iterations",
            "5",
            "--show-trace",
            "--query",
            "Berapa suhu penyimpanan vaksin yang sensitif terhadap pembekuan?",
        ],
        environ={"GEMINI_API_KEY": sentinel_key},
        stdout=out,
        stderr=err,
        mcp_bridge=bridge,
        llm_client=adapter,
    )
    output_text = out.getvalue()
    assert code == 0
    assert adapter.calls[0]["model"] == "gemini-2.5-flash"
    assert "2°C s.d. 8°C" in output_text
    assert "Sitasi Terverifikasi:" in output_text
    assert "DOC06_Modul_Pelatihan_Imunisasi.pdf" in output_text
    assert "Hal. 112" in output_text
    assert "ReAct Agent Trace" in output_text
    assert "search_policy_knowledge_base" in output_text
    assert secret_cot not in output_text
    assert sentinel_key not in output_text
    assert bridge.close_called >= 1


# ----------------------------------------------------------------------
# 5. LABEL DATA SIMULASI DIPERTAHANKAN
# ----------------------------------------------------------------------


@pytest.mark.anyio
async def test_cli_preserves_simulation_data_label(tmp_path):
    """Skenario 5: CLI menampilkan label DATA SIMULASI untuk hasil operasional & M1/M2."""
    server = create_mcp_server(
        db_path=tmp_path / "cli_sim.db", retriever=_StubRetriever(), auto_seed=True
    )
    bridge = _TrackingBridge(server=server)
    adapter = _ReplayCLIAdapter(
        [
            lambda _i, _c: _fc(
                "check_inventory_stock",
                {"facility": "FAC_S0_BALIGE", "item_query": "Vaksin"},
            ),
            lambda _i, _c: _txt("Stok DPT di Balige saat ini tersedia 320 vial."),
        ]
    )

    out = io.StringIO()
    code = await run_cli_session(
        ["--query", "Cek stok vaksin DPT di Balige."],
        environ={"GEMINI_API_KEY": "non-live-test-key"},
        stdout=out,
        stderr=io.StringIO(),
        mcp_bridge=bridge,
        llm_client=adapter,
    )
    assert code == 0
    assert "DATA SIMULASI" in out.getvalue()
    assert bridge.close_called >= 1


# ----------------------------------------------------------------------
# 8 & 9. KEGAGALAN GEMINI & MCP SERVER DITANGANI AMAN + TUTUP KONEKSI
# ----------------------------------------------------------------------


@pytest.mark.anyio
async def test_cli_handles_gemini_and_mcp_errors_safely_and_closes_bridge(tmp_path):
    """Skenario 8, 9, 10: Error Gemini & MCP tidak membocorkan traceback dan tetap menutup koneksi."""
    sentinel_key = "secret_key_must_stay_hidden_cli"

    # 8. Error Gemini API (429 rate limit)
    server_g = create_mcp_server(
        db_path=tmp_path / "cli_g_err.db", retriever=_StubRetriever(), auto_seed=True
    )
    bridge_g = _TrackingBridge(server=server_g)
    err_429 = genai_errors.ClientError(
        429, {"error": {"message": f"Quota exceeded for {sentinel_key}"}}
    )
    adapter_err = _ReplayCLIAdapter([lambda _i, _c: err_429])

    out_g = io.StringIO()
    err_g = io.StringIO()
    code_g = await run_cli_session(
        ["--query", "Cek stok vaksin"],
        environ={"GEMINI_API_KEY": sentinel_key},
        stdout=out_g,
        stderr=err_g,
        mcp_bridge=bridge_g,
        llm_client=adapter_err,
    )
    assert code_g == 1
    assert "GEMINI_RATE_LIMIT" in out_g.getvalue()
    assert "Traceback" not in out_g.getvalue() + err_g.getvalue()
    assert sentinel_key not in out_g.getvalue() + err_g.getvalue()
    assert bridge_g.close_called >= 1

    # 9. Error MCP Server (script tidak ada -> MCP_CONNECTION_ERROR)
    bad_bridge = MCPToolBridge(
        script_path=tmp_path / "nonexistent_mcp.py", python_cmd=sys.executable
    )
    out_m = io.StringIO()
    code_m = await run_cli_session(
        ["--query", "Cek stok vaksin"],
        environ={"GEMINI_API_KEY": sentinel_key},
        stdout=out_m,
        stderr=io.StringIO(),
        mcp_bridge=bad_bridge,
        llm_client=_ReplayCLIAdapter([lambda _i, _c: _txt("ok")]),
    )
    assert code_m == 1
    assert "MCP_CONNECTION_ERROR" in out_m.getvalue()
    assert "Traceback" not in out_m.getvalue()


# ----------------------------------------------------------------------
# 11. INTERAKTIF EXIT COMMAND & CTRL+C (KeyboardInterrupt)
# ----------------------------------------------------------------------


@pytest.mark.anyio
async def test_cli_interactive_exit_and_ctrl_c_shutdown_cleanly(tmp_path):
    """Skenario 10 & 11: Perintah `exit` dan `KeyboardInterrupt` (Ctrl+C) berhenti bersih & menutup bridge."""
    # 11a. Perintah `exit` setelah 1 pertanyaan
    server_1 = create_mcp_server(
        db_path=tmp_path / "cli_exit.db", retriever=_StubRetriever(), auto_seed=True
    )
    bridge_1 = _TrackingBridge(server=server_1)
    adapter_1 = _ReplayCLIAdapter(
        [
            lambda _i, _c: _fc(
                "optimize_delivery_route",
                {"origin_node": "S0", "destination_node": "S1"},
            ),
            lambda _i, _c: _txt("Rute terpendek S0 -> S1 berjarak 19.0 km."),
        ]
    )
    out_1 = io.StringIO()
    code_1 = await run_cli_session(
        [],
        environ={"GEMINI_API_KEY": "non-live-key"},
        stdin_lines=["Cek rute S0 ke S1", "exit"],
        stdout=out_1,
        stderr=io.StringIO(),
        mcp_bridge=bridge_1,
        llm_client=adapter_1,
    )
    assert code_1 == 0
    assert "S0 -> S1" in out_1.getvalue()
    assert "Sampai jumpa" in out_1.getvalue()
    assert bridge_1.close_called >= 1

    # 11b. Ctrl+C (KeyboardInterrupt) saat menunggu input
    server_2 = create_mcp_server(
        db_path=tmp_path / "cli_ctrlc.db", retriever=_StubRetriever(), auto_seed=True
    )
    bridge_2 = _TrackingBridge(server=server_2)

    def _raise_ctrl_c(_prompt: str) -> str:
        raise KeyboardInterrupt()

    out_2 = io.StringIO()
    code_2 = await run_cli_session(
        [],
        environ={"GEMINI_API_KEY": "non-live-key"},
        input_fn=_raise_ctrl_c,
        stdout=out_2,
        stderr=io.StringIO(),
        mcp_bridge=bridge_2,
        llm_client=_ReplayCLIAdapter([]),
    )
    assert code_2 == 0
    assert "Ctrl+C" in out_2.getvalue()
    assert bridge_2.close_called >= 1

    # 11c. Exception runtime tak terduga saat run() tetap menutup bridge & tidak bocorkan traceback
    server_3 = create_mcp_server(
        db_path=tmp_path / "cli_err_close.db",
        retriever=_StubRetriever(),
        auto_seed=True,
    )
    bridge_3 = _TrackingBridge(server=server_3)

    class _RuntimeBoomAdapter:
        async def generate_content(self, **_kwargs):
            raise RuntimeError("Kegagalan mendadak di tengah sesi")

    out_3 = io.StringIO()
    err_3 = io.StringIO()
    code_3 = await run_cli_session(
        ["--query", "Cek stok vaksin"],
        environ={"GEMINI_API_KEY": "non-live-key"},
        stdout=out_3,
        stderr=err_3,
        mcp_bridge=bridge_3,
        llm_client=_RuntimeBoomAdapter(),
    )
    assert code_3 == 1
    assert "Traceback" not in out_3.getvalue() + err_3.getvalue()
    assert bridge_3.close_called >= 1
