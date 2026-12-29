"""
SmartCare Logistics - Sub-tahap 3A: MCP Client Bridge & Gemini FunctionDeclaration Adapter.

Menghubungkan lapisan LLM Gemini 2.5 Flash ke FastMCP Server melalui protokol MCP:
- Mendukung koneksi in-memory (FastMCP server instance) untuk pengujian terisolasi
- Mendukung koneksi subprocess nyata via `PythonStdioTransport` untuk runtime
- Melakukan discovery 6 MCP tools (`list_tools`)
- Menormalisasi JSON Schema (termasuk dereferencing `$defs`/`$ref` serta pelestarian
  `required`, tipe data, `additionalProperties`, dan batasan validasi) menjadi
  `google.genai.types.FunctionDeclaration`
- Menjalankan tool secara aman dengan `call_tool(..., raise_on_error=False)` tanpa
  menulis ulang logika bisnis M1, M2, M3, atau SQLite di sisi client.
"""

import copy
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from urllib.parse import unquote

from fastmcp import Client, FastMCP
from fastmcp.client.transports import PythonStdioTransport
from google.genai import types

from smartcare_logistics.agent_config import (
    DEFAULT_MCP_CALL_TIMEOUT_SECONDS,
    DEFAULT_MCP_STARTUP_TIMEOUT_SECONDS,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MCP_SERVER_SCRIPT = Path(__file__).resolve().parent / "mcp_server.py"

_METADATA_KEYS_TO_STRIP = frozenset({"$defs", "definitions", "$schema", "$id", "title"})


class MCPBridgeError(RuntimeError):
    """Base exception untuk kesalahan pada MCPToolBridge."""


class MCPConnectionError(MCPBridgeError):
    """Dilempar ketika koneksi atau discovery terhadap MCP Server gagal."""


class MCPSchemaConversionError(MCPBridgeError):
    """Dilempar ketika JSON Schema tool tidak dapat dikonversi ke FunctionDeclaration."""


@dataclass(frozen=True)
class MCPToolSpec:
    """Representasi hasil discovery satu MCP tool beserta schema asli & terkonversi."""

    name: str
    description: str
    raw_input_schema: Dict[str, Any]
    gemini_parameters_schema: Dict[str, Any]

    def to_function_declaration(self) -> types.FunctionDeclaration:
        """Mengonversi tool menjadi `google.genai.types.FunctionDeclaration`."""
        try:
            return types.FunctionDeclaration(
                name=self.name,
                description=self.description,
                parameters_json_schema=copy.deepcopy(self.gemini_parameters_schema),
            )
        except Exception as exc:
            raise MCPSchemaConversionError(
                f"Gagal membentuk FunctionDeclaration Gemini untuk tool '{self.name}'."
            ) from exc


def _resolve_json_pointer(root: Dict[str, Any], ref: str) -> Dict[str, Any]:
    """Menelusuri local JSON Pointer seperti `#/$defs/OrderItemInput` atau `#/definitions/Item`."""
    if not isinstance(ref, str) or not ref.startswith("#/"):
        raise MCPSchemaConversionError(
            f"Referensi schema eksternal/tidak didukung: '{ref}'."
        )
    parts = [
        unquote(p).replace("~1", "/").replace("~0", "~") for p in ref[2:].split("/")
    ]
    node: Any = root
    for part in parts:
        if not isinstance(node, dict) or part not in node:
            raise MCPSchemaConversionError(
                f"Referensi '$ref' tidak ditemukan di schema: '{ref}'."
            )
        node = node[part]
    if not isinstance(node, dict):
        raise MCPSchemaConversionError(f"Target '$ref' bukan object schema: '{ref}'.")
    return node


def _dereference_schema_node(
    node: Any,
    root: Dict[str, Any],
    active_refs: Set[str],
) -> Any:
    """
    Menyelesaikan `$ref` dan `$defs`/`definitions` secara rekursif sambil mempertahankan
    seluruh aturan validasi (`required`, `type`, `additionalProperties`, `exclusiveMinimum`,
    `minLength`, `minItems`, `enum`, `anyOf`, `default`, dll.).
    """
    if isinstance(node, list):
        return [_dereference_schema_node(item, root, active_refs) for item in node]
    if not isinstance(node, dict):
        return node

    # Gabungkan defs lokal (bila ada sub-schema yang membawa $defs sendiri) ke lookup root sementara
    local_root = root
    if "$defs" in node or "definitions" in node:
        merged_root = dict(root)
        if isinstance(node.get("$defs"), dict):
            merged_root["$defs"] = {**root.get("$defs", {}), **node["$defs"]}
        if isinstance(node.get("definitions"), dict):
            merged_root["definitions"] = {
                **root.get("definitions", {}),
                **node["definitions"],
            }
        local_root = merged_root

    if "$ref" in node:
        ref = str(node["$ref"])
        if ref in active_refs:
            raise MCPSchemaConversionError(
                f"Siklus '$ref' terdeteksi pada JSON Schema: '{ref}'."
            )
        target = copy.deepcopy(_resolve_json_pointer(local_root, ref))
        expanded = _dereference_schema_node(target, local_root, active_refs | {ref})
        # Pertahankan anotasi saudara di luar $ref (mis. description atau default)
        siblings = {
            k: _dereference_schema_node(v, local_root, active_refs)
            for k, v in node.items()
            if k != "$ref" and k not in _METADATA_KEYS_TO_STRIP
        }
        if isinstance(expanded, dict):
            expanded.update(siblings)
        return expanded

    cleaned: Dict[str, Any] = {}
    for key, val in node.items():
        if key in _METADATA_KEYS_TO_STRIP:
            continue
        cleaned[key] = _dereference_schema_node(val, local_root, active_refs)
    return cleaned


def normalize_json_schema_for_gemini(
    raw_schema: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Menormalisasi JSON Schema dari MCP Tool menjadi JSON Schema yang siap dipakai oleh
    `google.genai.types.FunctionDeclaration(parameters_json_schema=...)` tanpa mengubah
    schema asli server maupun melonggarkan validasi apa pun.
    """
    if raw_schema is None:
        return {"type": "object", "properties": {}, "required": []}
    if not isinstance(raw_schema, dict):
        raise MCPSchemaConversionError("Input schema MCP tool harus berupa dictionary.")

    schema_copy = copy.deepcopy(raw_schema)
    normalized = _dereference_schema_node(schema_copy, schema_copy, set())
    if not isinstance(normalized, dict):
        raise MCPSchemaConversionError(
            "Hasil normalisasi JSON Schema bukan object dictionary."
        )

    normalized.setdefault("type", "object")
    if "properties" not in normalized or not isinstance(normalized["properties"], dict):
        normalized["properties"] = {}
    if "required" not in normalized or not isinstance(normalized["required"], list):
        normalized["required"] = []

    return normalized


class MCPToolBridge:
    """
    Jembatan protokol antara komponen Gemini LLM dengan FastMCP Server.

    Mendukung dua mode transport:
    1. In-memory (`server=FastMCP(...)`) — ideal untuk pengujian deterministik terisolasi.
    2. Subprocess stdio (`PythonStdioTransport`) — menjalankan `mcp_server.py` di proses terpisah.
    """

    def __init__(
        self,
        server: Optional[FastMCP] = None,
        *,
        script_path: Optional[Path] = None,
        python_cmd: Optional[str] = None,
        cwd: Optional[Path] = None,
        env: Optional[Dict[str, str]] = None,
        startup_timeout_seconds: float = DEFAULT_MCP_STARTUP_TIMEOUT_SECONDS,
        call_timeout_seconds: float = DEFAULT_MCP_CALL_TIMEOUT_SECONDS,
    ) -> None:
        self._server = server
        self._script_path = (
            Path(script_path) if script_path is not None else DEFAULT_MCP_SERVER_SCRIPT
        )
        self._python_cmd = python_cmd or sys.executable
        self._cwd = Path(cwd) if cwd is not None else REPO_ROOT
        self._extra_env = dict(env) if env is not None else None
        self.startup_timeout_seconds = float(startup_timeout_seconds)
        self.call_timeout_seconds = float(call_timeout_seconds)

        self._client: Optional[Client] = None
        self._tools_by_name: Dict[str, MCPToolSpec] = {}
        self._connected: bool = False

    @property
    def transport_mode(self) -> str:
        """Mengembalikan mode transport aktif ('in-memory' atau 'stdio')."""
        return "in-memory" if self._server is not None else "stdio"

    @property
    def is_connected(self) -> bool:
        """True apabila client sedang terhubung ke MCP server."""
        return self._connected and self._client is not None

    def _build_stdio_transport(self) -> PythonStdioTransport:
        if not self._script_path.exists():
            raise MCPConnectionError(
                f"Skrip MCP Server tidak ditemukan pada path: '{self._script_path}'."
            )
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"GEMINI_API_KEY", "GOOGLE_API_KEY"}
        }
        src_dir = str(REPO_ROOT / "src")
        existing_pp = env.get("PYTHONPATH", "")
        if src_dir not in existing_pp.split(os.pathsep):
            env["PYTHONPATH"] = (
                f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir
            )
        if self._extra_env:
            env.update(self._extra_env)

        return PythonStdioTransport(
            script_path=self._script_path,
            env=env,
            cwd=str(self._cwd),
            python_cmd=self._python_cmd,
        )

    async def connect(self) -> None:
        """Membuka koneksi ke FastMCP Server dan melakukan discovery tools awal."""
        if self.is_connected:
            return
        try:
            transport: Any = (
                self._server
                if self._server is not None
                else self._build_stdio_transport()
            )
            client = Client(
                transport,
                timeout=self.call_timeout_seconds,
                init_timeout=self.startup_timeout_seconds,
            )
            await client.__aenter__()
            self._client = client
            self._connected = True
            await self.discover_tools(refresh=True)
        except MCPBridgeError:
            await self.close()
            raise
        except Exception as exc:
            logger.exception(
                "Gagal menghubungkan MCPToolBridge (%s)", self.transport_mode
            )
            await self.close()
            raise MCPConnectionError(
                f"Gagal terhubung ke FastMCP Server melalui transport {self.transport_mode}: {exc}"
            ) from exc

    async def close(self) -> None:
        """Menutup koneksi FastMCP Client dengan aman."""
        client = self._client
        self._client = None
        self._connected = False
        if client is not None:
            try:
                await client.__aexit__(None, None, None)
            except Exception:
                logger.exception("Terjadi kesalahan saat menutup FastMCP Client")

    async def __aenter__(self) -> "MCPToolBridge":
        await self.connect()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def discover_tools(self, *, refresh: bool = False) -> List[MCPToolSpec]:
        """Menemukan daftar tools dari FastMCP Server via `list_tools()`."""
        if not self.is_connected or self._client is None:
            raise MCPConnectionError("MCPToolBridge belum terhubung ke server MCP.")
        if self._tools_by_name and not refresh:
            return list(self._tools_by_name.values())

        try:
            raw_tools = await self._client.list_tools()
        except Exception as exc:
            logger.exception("Gagal memanggil list_tools() pada MCP Server")
            raise MCPConnectionError(
                f"Gagal melakukan discovery MCP tools: {exc}"
            ) from exc

        discovered: Dict[str, MCPToolSpec] = {}
        for tool in raw_tools:
            raw_schema = copy.deepcopy(
                tool.input_schema if isinstance(tool.input_schema, dict) else {}
            )
            gemini_schema = normalize_json_schema_for_gemini(raw_schema)
            spec = MCPToolSpec(
                name=str(tool.name),
                description=str(tool.description or "").strip(),
                raw_input_schema=raw_schema,
                gemini_parameters_schema=gemini_schema,
            )
            # Validasi dini agar FunctionDeclaration langsung terverifikasi saat discovery
            spec.to_function_declaration()
            discovered[spec.name] = spec

        self._tools_by_name = discovered
        return list(self._tools_by_name.values())

    def list_discovered_tools(self) -> List[MCPToolSpec]:
        """Mengembalikan daftar tool hasil discovery dalam cache."""
        return list(self._tools_by_name.values())

    def get_tool_spec(self, tool_name: str) -> MCPToolSpec:
        """Mengambil spesifikasi satu tool hasil discovery."""
        if tool_name not in self._tools_by_name:
            raise MCPBridgeError(
                f"Tool '{tool_name}' tidak ditemukan dalam daftar discovery MCP."
            )
        return self._tools_by_name[tool_name]

    def to_gemini_function_declarations(self) -> List[types.FunctionDeclaration]:
        """Mengonversi seluruh tool terdiscovery menjadi daftar `FunctionDeclaration` Gemini."""
        if not self._tools_by_name:
            raise MCPBridgeError(
                "Belum ada tool terdiscovery. Hubungkan bridge atau panggil `discover_tools()` terlebih dahulu."
            )
        return [spec.to_function_declaration() for spec in self._tools_by_name.values()]

    def to_gemini_tools(self) -> List[types.Tool]:
        """Membungkus seluruh `FunctionDeclaration` ke dalam `types.Tool` untuk `GenerateContentConfig`."""
        return [
            types.Tool(function_declarations=self.to_gemini_function_declarations())
        ]

    @staticmethod
    def _extract_content_text(content_blocks: Any) -> str:
        if not content_blocks:
            return ""
        parts: List[str] = []
        for block in content_blocks:
            text = getattr(block, "text", None)
            if text:
                parts.append(str(text))
        return "\n".join(parts).strip()

    async def call_tool(
        self,
        name: str,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Menjalankan tool MCP secara aman dengan `raise_on_error=False`.
        Tidak pernah melempar exception ke loop pemanggil saat tool error atau transport gagal;
        seluruh kondisi dikembalikan dalam struktur terstandar untuk `Observation`.
        """
        tool_name = (name or "").strip()
        if not tool_name:
            return {
                "ok": False,
                "tool_name": name,
                "is_error": True,
                "transport_error": False,
                "error_code": "INVALID_TOOL_NAME",
                "message": "Nama tool tidak boleh kosong.",
                "data": None,
            }

        if arguments is None:
            args_dict: Dict[str, Any] = {}
        elif isinstance(arguments, dict):
            args_dict = dict(arguments)
        else:
            return {
                "ok": False,
                "tool_name": tool_name,
                "is_error": True,
                "transport_error": False,
                "error_code": "INVALID_ARGUMENTS_TYPE",
                "message": "Argumen tool harus berupa dictionary JSON object.",
                "data": None,
            }

        if not self.is_connected or self._client is None:
            return {
                "ok": False,
                "tool_name": tool_name,
                "is_error": True,
                "transport_error": True,
                "error_code": "MCP_NOT_CONNECTED",
                "message": "MCPToolBridge tidak terhubung ke FastMCP Server.",
                "data": None,
            }

        effective_timeout = (
            float(timeout) if timeout is not None else self.call_timeout_seconds
        )
        try:
            result = await self._client.call_tool(
                tool_name,
                args_dict,
                timeout=effective_timeout,
                raise_on_error=False,
            )
        except Exception as exc:
            logger.exception(
                "Kegagalan transport/eksekusi saat memanggil MCP tool '%s'", tool_name
            )
            exc_text = str(exc)
            is_timeout = (
                isinstance(exc, TimeoutError)
                or "timed out" in exc_text.lower()
                or "timeout" in exc_text.lower()
            )
            if is_timeout:
                if tool_name == "search_policy_knowledge_base":
                    friendly_msg = (
                        f"Pencarian dokumen kebijakan ('{tool_name}') melebihi batas waktu "
                        f"({effective_timeout:.0f} detik). Kemungkinan model embedding "
                        "'intfloat/multilingual-e5-base' belum terunduh di cache lokal atau "
                        "masih dimuat. Siapkan model terlebih dahulu sesuai panduan di README."
                    )
                else:
                    friendly_msg = f"Eksekusi alat '{tool_name}' melebihi batas waktu ({effective_timeout:.0f} detik)."
                return {
                    "ok": False,
                    "tool_name": tool_name,
                    "is_error": True,
                    "transport_error": True,
                    "error_code": "MCP_TOOL_TIMEOUT",
                    "message": friendly_msg,
                    "data": None,
                }
            return {
                "ok": False,
                "tool_name": tool_name,
                "is_error": True,
                "transport_error": True,
                "error_code": "MCP_TRANSPORT_ERROR",
                "message": f"Gagal mengeksekusi tool '{tool_name}' melalui transport MCP: {exc}",
                "data": None,
            }

        text_fallback = self._extract_content_text(getattr(result, "content", None))
        if getattr(result, "is_error", False):
            return {
                "ok": False,
                "tool_name": tool_name,
                "is_error": True,
                "transport_error": False,
                "error_code": "MCP_TOOL_ERROR",
                "message": text_fallback
                or f"Tool '{tool_name}' mengembalikan error eksekusi.",
                "data": None,
            }

        data = getattr(result, "data", None)
        if data is None and text_fallback:
            try:
                data = json.loads(text_fallback)
            except json.JSONDecodeError:
                data = {"raw_text": text_fallback}

        if isinstance(data, dict):
            payload_ok = bool(data.get("ok", True))
            return {
                "ok": payload_ok,
                "tool_name": tool_name,
                "is_error": False,
                "transport_error": False,
                "error_code": None if payload_ok else data.get("error_code"),
                "message": None if payload_ok else data.get("message"),
                "data": data,
            }

        return {
            "ok": True,
            "tool_name": tool_name,
            "is_error": False,
            "transport_error": False,
            "error_code": None,
            "message": None,
            "data": data,
        }
