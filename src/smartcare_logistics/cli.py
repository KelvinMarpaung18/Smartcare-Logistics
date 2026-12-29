"""
SmartCare Logistics - Sub-tahap 3D: Antarmuka CLI (`smartcare-agent`).

Menyediakan antarmuka terminal interaktif dan mode satu-pertanyaan (`--query`)
untuk menjalankan `SmartCareReActAgent` dengan konfigurasi environment aman,
dukungan file `.env` lokal tanpa dependensi tambahan, tampilan sitasi terverifikasi,
label DATA SIMULASI, tampilan `AgentTrace` yang dapat diaudit, serta penutupan
koneksi `MCPToolBridge` secara bersih dalam segala kondisi (termasuk Ctrl+C).
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, TextIO

from smartcare_logistics.agent_config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MAX_ITERATIONS,
    AgentConfig,
    GeminiConfigurationError,
    sanitize_error_text,
)
from smartcare_logistics.agent_core import (
    AgentResponse,
    AgentTrace,
    GeminiLLMProtocol,
    SmartCareReActAgent,
)
from smartcare_logistics.mcp_client import MCPToolBridge

EXIT_COMMANDS = frozenset({"exit", "quit", "/exit", "/quit", ":q", "keluar"})
_SENSITIVE_KEY_MARKERS = ("api_key", "secret", "token", "password")


def load_dotenv_file(
    dotenv_path: Optional[Path] = None,
    base_environ: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """
    Memuat variabel dari file `.env` sederhana menggunakan library standar Python.
    Variabel yang sudah diset pada `base_environ` / `os.environ` tidak ditimpa.
    """
    merged = dict(base_environ if base_environ is not None else os.environ)
    candidates: List[Path] = []
    if dotenv_path is not None:
        candidates.append(Path(dotenv_path))
    else:
        candidates.append(Path.cwd() / ".env")
        repo_env = Path(__file__).resolve().parent.parent.parent / ".env"
        if repo_env not in candidates:
            candidates.append(repo_env)

    chosen: Optional[Path] = next((p for p in candidates if p.is_file()), None)
    if chosen is None:
        return merged

    try:
        raw_lines = chosen.read_text(encoding="utf-8").splitlines()
    except OSError:
        return merged

    for raw_line in raw_lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        k = key.strip()
        v = val.strip()
        if len(v) >= 2 and ((v[0] == v[-1] == '"') or (v[0] == v[-1] == "'")):
            v = v[1:-1]
        elif " #" in v:
            v = v.split(" #", 1)[0].strip()
        if k and k not in merged:
            merged[k] = v

    return merged


def _sanitize_args_for_display(
    args: Optional[Dict[str, Any]], api_key: Optional[str]
) -> str:
    if not args:
        return "{}"
    safe: Dict[str, Any] = {}
    for k, v in args.items():
        if any(marker in str(k).lower() for marker in _SENSITIVE_KEY_MARKERS):
            safe[k] = "***REDACTED***"
        elif isinstance(v, str):
            safe[k] = sanitize_error_text(v, api_key)
        else:
            safe[k] = v
    return sanitize_error_text(
        json.dumps(safe, ensure_ascii=False, default=str), api_key
    )


def format_agent_trace(trace: AgentTrace, *, api_key: Optional[str] = None) -> str:
    """Memformat `AgentTrace` menjadi tampilan audit yang aman dan mudah dibaca."""
    lines: List[str] = [
        "--- ReAct Agent Trace (Terverifikasi & Tanpa Private CoT) ---",
        f"Session ID       : {trace.session_id}",
        f"Final Status     : {trace.final_status}",
        f"Termination      : {trace.termination_reason}",
    ]
    if not trace.steps:
        lines.append("(Belum ada langkah ReAct yang tercatat.)")
        return "\n".join(lines)

    for step in trace.steps:
        lines.append(
            f"[{step.step_index}] Action={step.action_type}"
            + (f" | Tool={step.tool_name}" if step.tool_name else "")
            + f" | ObsStatus={step.observation_status}"
            + (f" | Grounding={step.grounding_status}" if step.grounding_status else "")
        )
        if step.tool_args is not None:
            lines.append(
                f"    Args       : {_sanitize_args_for_display(step.tool_args, api_key)}"
            )
        if step.observation_summary:
            lines.append(
                f"    Observasi  : {sanitize_error_text(step.observation_summary, api_key)}"
            )
        if step.self_correction_note:
            lines.append(
                f"    Koreksi    : {sanitize_error_text(step.self_correction_note, api_key)}"
            )
        if step.citation_ids:
            lines.append(f"    Sitasi IDs : {', '.join(step.citation_ids)}")

    return "\n".join(lines)


def format_agent_response(
    response: AgentResponse,
    *,
    show_trace: bool = False,
    api_key: Optional[str] = None,
) -> str:
    """Memformat jawaban akhir agent beserta sitasi terverifikasi, label simulasi, dan trace."""
    lines: List[str] = []
    lines.append(
        f"[Status: {response.status} | Grounding: {response.grounding_status} | "
        f"Iterasi: {response.iterations_used}]"
    )
    if response.error_code:
        lines.append(f"[Kode Error: {response.error_code}]")

    lines.append("")
    lines.append(sanitize_error_text(response.answer, api_key))

    if response.verified_citations:
        lines.append("")
        lines.append("Sitasi Terverifikasi:")
        for idx, cit in enumerate(response.verified_citations, start=1):
            lines.append(
                f"  {idx}. [{cit.get('document_id')}] {cit.get('document_name')} "
                f"— Hal. {cit.get('page_number')} (chunk: {cit.get('chunk_id')})"
            )

    if response.simulation_labels:
        missing_in_answer = [
            lbl for lbl in response.simulation_labels if lbl not in response.answer
        ]
        if missing_in_answer:
            lines.append("")
            lines.append("Keterangan Sumber Operasional/Algoritma:")
            for lbl in missing_in_answer:
                lines.append(f"  - {lbl}")

    if show_trace:
        lines.append("")
        lines.append(format_agent_trace(response.trace, api_key=api_key))

    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="smartcare-agent",
        description=(
            f"SmartCare Logistics Enterprise AI Agent CLI ({DEFAULT_GEMINI_MODEL} + FastMCP + RAG T03). "
            "Memerlukan environment variable GEMINI_API_KEY."
        ),
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Nama model Gemini yang digunakan (default: {DEFAULT_GEMINI_MODEL}).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help=f"Batas maksimum iterasi ReAct loop (default: {DEFAULT_MAX_ITERATIONS}).",
    )
    parser.add_argument(
        "--show-trace",
        action="store_true",
        help="Tampilkan ringkasan AgentTrace yang dapat diaudit (tanpa private chain-of-thought).",
    )
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        default=None,
        help="Jalankan satu pertanyaan secara langsung lalu keluar.",
    )
    parser.add_argument(
        "--env-file",
        type=str,
        default=None,
        help="Path opsional ke file .env lokal (tidak pernah di-commit ke Git).",
    )
    return parser


def _build_runtime_config(
    args: argparse.Namespace,
    environ: Dict[str, str],
    *,
    require_api_key: bool,
) -> AgentConfig:
    env_copy = dict(environ)
    if args.model is not None:
        env_copy["SMARTCARE_GEMINI_MODEL"] = args.model
    if args.max_iterations is not None:
        env_copy["SMARTCARE_AGENT_MAX_ITERATIONS"] = str(args.max_iterations)
    return AgentConfig.from_env(environ=env_copy, require_api_key=require_api_key)


async def run_cli_session(
    argv: Optional[Sequence[str]] = None,
    *,
    environ: Optional[Dict[str, str]] = None,
    stdin_lines: Optional[Iterable[str]] = None,
    input_fn: Optional[Callable[[str], str]] = None,
    stdout: Optional[TextIO] = None,
    stderr: Optional[TextIO] = None,
    mcp_bridge: Optional[MCPToolBridge] = None,
    llm_client: Optional[GeminiLLMProtocol] = None,
) -> int:
    """
    Menjalankan sesi CLI SmartCare ReAct Agent secara async dengan manajemen
    penutupan MCP client yang aman (`try ... finally`).
    """
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    parser = build_arg_parser()
    parsed = parser.parse_args(list(argv) if argv is not None else None)

    env_path = Path(parsed.env_file) if parsed.env_file else None
    if env_path is not None or environ is None:
        resolved_env = load_dotenv_file(dotenv_path=env_path, base_environ=environ)
    else:
        resolved_env = dict(environ)

    # API key wajib tersedia saat menggunakan Gemini API nyata (llm_client is None)
    require_key = llm_client is None
    try:
        config = _build_runtime_config(
            parsed, resolved_env, require_api_key=require_key
        )
    except GeminiConfigurationError as exc:
        print(f"[Konfigurasi Error] {exc}", file=err)
        return 1

    bridge = mcp_bridge or MCPToolBridge(
        startup_timeout_seconds=config.mcp_startup_timeout_seconds,
        call_timeout_seconds=config.mcp_call_timeout_seconds,
    )
    agent = SmartCareReActAgent(
        config=config,
        mcp_bridge=bridge,
        llm_client=llm_client,
    )

    api_key_for_mask = config.gemini_api_key

    try:
        if parsed.query is not None:
            response = await agent.run(parsed.query)
            print(
                format_agent_response(
                    response,
                    show_trace=parsed.show_trace,
                    api_key=api_key_for_mask,
                ),
                file=out,
            )
            return 0 if response.status in ("SUCCESS", "ABSTAINED") else 1

        print("SmartCare Logistics Enterprise AI Agent CLI", file=out)
        print(
            f"Model: {config.model_name} | Max Iterations: {config.max_iterations} "
            "| Ketik 'exit' atau 'quit' untuk keluar.",
            file=out,
        )

        line_iter = iter(stdin_lines) if stdin_lines is not None else None
        prompt_reader = input_fn if input_fn is not None else input

        while True:
            try:
                if line_iter is not None:
                    raw_query = next(line_iter)
                else:
                    raw_query = prompt_reader("\nUser > ")
            except (StopIteration, EOFError):
                print("\nKeluar dari SmartCare Agent CLI.", file=out)
                break
            except KeyboardInterrupt:
                print(
                    "\nSesi dihentikan oleh pengguna (Ctrl+C). Menutup koneksi...",
                    file=out,
                )
                break

            q_clean = (raw_query or "").strip()
            if not q_clean:
                continue
            if q_clean.lower() in EXIT_COMMANDS:
                print("Sampai jumpa. Koneksi SmartCare Agent ditutup.", file=out)
                break

            response = await agent.run(q_clean)
            print("", file=out)
            print(
                format_agent_response(
                    response,
                    show_trace=parsed.show_trace,
                    api_key=api_key_for_mask,
                ),
                file=out,
            )
        return 0
    except KeyboardInterrupt:
        print("\nSesi dihentikan oleh pengguna (Ctrl+C). Menutup koneksi...", file=out)
        return 0
    except Exception as exc:
        safe_msg = sanitize_error_text(str(exc), api_key_for_mask)
        print(f"[Kesalahan CLI] Operasi tidak dapat dilanjutkan: {safe_msg}", file=err)
        return 1
    finally:
        await bridge.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entrypoint sinkron untuk script CLI `smartcare-agent`."""
    try:
        return asyncio.run(run_cli_session(argv))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
