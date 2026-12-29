"""
Pengujian Sub-tahap 3A: Konfigurasi Gemini API & MCP Client Bridge.

Memverifikasi secara deterministik (tanpa memerlukan panggilan API Gemini nyata):
1. Validasi & keamanan `AgentConfig` (`GEMINI_API_KEY`, masking log/repr, error jelas).
2. Koneksi `MCPToolBridge` ke FastMCP Server in-memory & subprocess `PythonStdioTransport`.
3. Discovery keenam MCP tools beserta nama dan deskripsi yang utuh.
4. Konversi JSON Schema seluruh 6 tools -> `google.genai.types.FunctionDeclaration`.
5. Penanganan nested schema `create_distribution_order` serta dereferencing `$defs`/`$ref`.
6. Pelestarian `required`, tipe data, dan batasan validasi input.
7. Eksekusi tool sukses, penanganan error validasi/tool, serta penanganan error koneksi/transport tanpa crash.
"""

import copy
import sys

import pytest
from google.genai import types

from smartcare_logistics.agent_config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GEMINI_TEMPERATURE,
    DEFAULT_GEMINI_TOP_P,
    DEFAULT_MAX_ITERATIONS,
    AgentConfig,
    GeminiConfigurationError,
    create_gemini_client,
    mask_api_key,
    sanitize_error_text,
)
from smartcare_logistics.mcp_client import (
    MCPConnectionError,
    MCPSchemaConversionError,
    MCPToolBridge,
    normalize_json_schema_for_gemini,
)
from smartcare_logistics.mcp_server import create_mcp_server

EXPECTED_SIX_TOOLS = {
    "check_inventory_stock",
    "get_shipment_status",
    "create_distribution_order",
    "optimize_delivery_route",
    "allocate_coldchain_fleet",
    "search_policy_knowledge_base",
}


class _StubRetriever:
    def search(
        self, query: str, mode: str = "hybrid", top_k: int = 5, where_filter=None
    ):
        return {
            "query": query,
            "mode": mode,
            "status": "OUT_OF_DOMAIN",
            "is_out_of_domain": True,
            "rejected": True,
            "has_sufficient_evidence": False,
            "rejection_reason": "Stub OOD response",
            "top_similarity": 0.70,
            "latency_ms": 1.0,
            "results": [],
        }


# ----------------------------------------------------------------------
# 1. PENGUJIAN KONFIGURASI GEMINI & KEAMANAN API KEY
# ----------------------------------------------------------------------


def test_agent_config_missing_or_placeholder_api_key_raises_safely():
    """API key kosong atau placeholder harus memicu GeminiConfigurationError tanpa membocorkan rahasia."""
    cfg_empty = AgentConfig.from_env(environ={})
    assert cfg_empty.model_name == DEFAULT_GEMINI_MODEL
    assert cfg_empty.max_iterations == DEFAULT_MAX_ITERATIONS
    assert cfg_empty.to_safe_dict()["gemini_api_key"] == "<unset>"
    assert cfg_empty.to_safe_dict()["gemini_api_key_configured"] is False

    with pytest.raises(GeminiConfigurationError) as exc_info:
        cfg_empty.require_api_key()
    assert "GEMINI_API_KEY" in str(exc_info.value)

    with pytest.raises(GeminiConfigurationError):
        create_gemini_client(cfg_empty)

    cfg_placeholder = AgentConfig.from_env(
        environ={"GEMINI_API_KEY": "your_gemini_api_key_here"}
    )
    with pytest.raises(GeminiConfigurationError):
        cfg_placeholder.require_api_key()


def test_agent_config_never_leaks_secret_in_repr_safe_dict_or_logs():
    """Pastikan nilai env key tidak pernah muncul di repr(), to_safe_dict(), atau sanitize_error_text()."""
    sentinel_env_val = "example_non_live_token_value_for_mask_check"
    cfg = AgentConfig.from_env(
        environ={
            "GEMINI_API_KEY": sentinel_env_val,
            "SMARTCARE_AGENT_MAX_ITERATIONS": "6",
            "SMARTCARE_MCP_CALL_TIMEOUT_SECONDS": "45",
        },
        require_api_key=True,
    )
    assert cfg.max_iterations == 6
    assert cfg.mcp_call_timeout_seconds == 45.0
    assert cfg.require_api_key() == sentinel_env_val

    assert sentinel_env_val not in repr(cfg)
    assert sentinel_env_val not in str(cfg.to_safe_dict())
    assert mask_api_key(sentinel_env_val) == "***REDACTED***"
    assert cfg.to_safe_dict()["gemini_api_key_configured"] is True

    masked_msg = sanitize_error_text(
        f"Request gagal dengan token={sentinel_env_val} pada endpoint",
        sentinel_env_val,
    )
    assert sentinel_env_val not in masked_msg
    assert "***REDACTED***" in masked_msg


def test_agent_config_invalid_numeric_env_raises():
    with pytest.raises(GeminiConfigurationError):
        AgentConfig.from_env(environ={"SMARTCARE_AGENT_MAX_ITERATIONS": "bukan_angka"})
    with pytest.raises(GeminiConfigurationError):
        AgentConfig(max_iterations=0)


# ----------------------------------------------------------------------
# 2. PENGUJIAN DISCOVERY, SCHEMA CONVERSION, & NESTED SCHEMA
# ----------------------------------------------------------------------


@pytest.mark.anyio
async def test_mcp_bridge_in_memory_discovery_and_gemini_schema_conversion(tmp_path):
    """Menguji koneksi in-memory, discovery 6 tools, konversi FunctionDeclaration, dan pelestarian constraint."""
    server = create_mcp_server(
        db_path=tmp_path / "bridge_test.db", retriever=_StubRetriever(), auto_seed=True
    )
    bridge = MCPToolBridge(server=server)

    async with bridge:
        assert bridge.is_connected is True
        assert bridge.transport_mode == "in-memory"

        specs = bridge.list_discovered_tools()
        assert {s.name for s in specs} == EXPECTED_SIX_TOOLS

        # Nama, deskripsi, dan objek FunctionDeclaration + Tool harus valid
        declarations = bridge.to_gemini_function_declarations()
        gemini_tools = bridge.to_gemini_tools()
        assert len(declarations) == 6
        assert len(gemini_tools) == 1

        cfg = types.GenerateContentConfig(tools=gemini_tools)
        assert len(cfg.tools[0].function_declarations) == 6

        by_name = {d.name: d for d in declarations}
        for spec in specs:
            decl = by_name[spec.name]
            assert decl.description and len(decl.description) > 20
            assert decl.description == spec.description
            # Pastikan schema asli server pada spec tidak ikut bermutasi
            assert isinstance(spec.raw_input_schema, dict)

        # Verifikasi required fields tetap utuh pada seluruh tool
        assert by_name["check_inventory_stock"].parameters_json_schema["required"] == []
        assert by_name["get_shipment_status"].parameters_json_schema["required"] == [
            "shipment_id"
        ]
        assert set(
            by_name["create_distribution_order"].parameters_json_schema["required"]
        ) == {
            "origin_facility",
            "destination_facility",
            "items",
        }
        assert set(
            by_name["optimize_delivery_route"].parameters_json_schema["required"]
        ) == {
            "origin_node",
            "destination_node",
        }
        assert by_name["allocate_coldchain_fleet"].parameters_json_schema[
            "required"
        ] == ["destination_facilities"]
        assert by_name["search_policy_knowledge_base"].parameters_json_schema[
            "required"
        ] == ["query"]

        # Verifikasi nested schema & batasan validasi pada create_distribution_order
        order_schema = by_name["create_distribution_order"].parameters_json_schema
        assert order_schema.get("additionalProperties") is False
        items_schema = order_schema["properties"]["items"]
        assert items_schema["type"] == "array"
        assert items_schema["minItems"] == 1

        item_obj = items_schema["items"]
        assert item_obj["type"] == "object"
        assert item_obj["additionalProperties"] is False
        assert set(item_obj["required"]) == {"item_id", "quantity"}
        assert item_obj["properties"]["item_id"]["minLength"] == 1
        assert item_obj["properties"]["quantity"]["type"] == "integer"
        assert item_obj["properties"]["quantity"]["exclusiveMinimum"] == 0
        assert "anyOf" in item_obj["properties"]["estimated_unit_weight_kg"]
        assert order_schema["properties"]["priority_level"]["enum"] == [
            "EMERGENCY",
            "URGENT",
            "NORMAL",
        ]

        # Verifikasi batasan numeric pada search_policy_knowledge_base
        kb_schema = by_name["search_policy_knowledge_base"].parameters_json_schema
        assert kb_schema["properties"]["top_k"]["minimum"] == 1
        assert kb_schema["properties"]["top_k"]["maximum"] == 10
        assert kb_schema["properties"]["mode"]["enum"] == ["hybrid", "dense", "bm25"]


def test_normalize_json_schema_dereferences_defs_and_preserves_constraints():
    """Menguji normalisasi schema JSON bila server/tool memakai `$defs`, `$ref`, dan `anyOf`."""
    schema_with_defs = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$defs": {
            "OrderItemInput": {
                "type": "object",
                "title": "OrderItemInput",
                "additionalProperties": False,
                "required": ["item_id", "quantity"],
                "properties": {
                    "item_id": {"type": "string", "minLength": 1},
                    "quantity": {"type": "integer", "exclusiveMinimum": 0},
                    "estimated_unit_weight_kg": {
                        "anyOf": [
                            {"type": "number", "exclusiveMinimum": 0.0},
                            {"type": "null"},
                        ],
                        "default": None,
                    },
                },
            }
        },
        "type": "object",
        "additionalProperties": False,
        "required": ["origin_facility", "destination_facility", "items"],
        "properties": {
            "origin_facility": {"type": "string", "minLength": 1},
            "destination_facility": {"type": "string", "minLength": 1},
            "items": {
                "type": "array",
                "minItems": 1,
                "items": {"$ref": "#/$defs/OrderItemInput"},
            },
        },
    }
    original_snapshot = copy.deepcopy(schema_with_defs)
    normalized = normalize_json_schema_for_gemini(schema_with_defs)

    # Input asli tidak boleh termutasi
    assert schema_with_defs == original_snapshot
    assert "$defs" not in normalized
    assert "$ref" not in str(normalized)

    nested_item = normalized["properties"]["items"]["items"]
    assert nested_item["type"] == "object"
    assert nested_item["additionalProperties"] is False
    assert nested_item["required"] == ["item_id", "quantity"]
    assert nested_item["properties"]["quantity"]["exclusiveMinimum"] == 0

    # Bisa langsung dibungkus ke Gemini FunctionDeclaration
    decl = types.FunctionDeclaration(
        name="create_distribution_order",
        description="Test nested order",
        parameters_json_schema=normalized,
    )
    assert decl.parameters_json_schema["properties"]["items"]["items"]["required"] == [
        "item_id",
        "quantity",
    ]

    # Siklus $ref harus ditolak aman dengan MCPSchemaConversionError
    cyclic_schema = {
        "$defs": {
            "Node": {"type": "object", "properties": {"next": {"$ref": "#/$defs/Node"}}}
        },
        "type": "object",
        "properties": {"root": {"$ref": "#/$defs/Node"}},
    }
    with pytest.raises(MCPSchemaConversionError):
        normalize_json_schema_for_gemini(cyclic_schema)


# ----------------------------------------------------------------------
# 3. PENGUJIAN PEMANGGILAN TOOL, ERROR HANDLING, & TRANSPORT STDIO
# ----------------------------------------------------------------------


@pytest.mark.anyio
async def test_mcp_bridge_call_tool_and_server_validation_preserved(tmp_path):
    """Tool berhasil dieksekusi via MCP Client dan input tidak valid tetap ditolak server tanpa crash."""
    server = create_mcp_server(
        db_path=tmp_path / "call_test.db", retriever=_StubRetriever(), auto_seed=True
    )
    async with MCPToolBridge(server=server) as bridge:
        # 1. Pemanggilan berhasil (M1 route: S0 -> S6 Puskesmas Porsea = 20.7 km)
        route_res = await bridge.call_tool(
            "optimize_delivery_route",
            {"origin_node": "S0", "destination_node": "S6", "algorithm": "astar"},
        )
        assert route_res["ok"] is True
        assert route_res["is_error"] is False
        assert route_res["data"]["recommended_route"]["path"] == ["S0", "S5", "S6"]
        assert route_res["data"]["recommended_route"]["total_distance_km"] == 20.7

        # 2. Pemanggilan berhasil nested object (create_distribution_order)
        order_res = await bridge.call_tool(
            "create_distribution_order",
            {
                "origin_facility": "FAC_S0_BALIGE",
                "destination_facility": "FAC_S1_PORSEA",
                "vehicle_id": "VEH_A1",
                "shipment_id": "SHP-3A-001",
                "items": [{"item_id": "INV_VAC_DPT_01", "quantity": 5}],
            },
        )
        assert order_res["ok"] is True
        assert order_res["is_error"] is False
        assert order_res["data"]["shipment"]["shipment_id"] == "SHP-3A-001"

        # 3. Tool error Pydantic: field tambahan & nilai invalid tetap ditolak server tanpa crash client
        err_extra = await bridge.call_tool(
            "create_distribution_order",
            {
                "origin_facility": "FAC_S0_BALIGE",
                "destination_facility": "FAC_S1_PORSEA",
                "items": [
                    {"item_id": "INV_VAC_DPT_01", "quantity": 5, "rogue_field": 1}
                ],
            },
        )
        assert err_extra["ok"] is False
        assert err_extra["is_error"] is True
        assert err_extra["transport_error"] is False
        assert err_extra["error_code"] == "MCP_TOOL_ERROR"

        err_qty = await bridge.call_tool(
            "create_distribution_order",
            {
                "origin_facility": "FAC_S0_BALIGE",
                "destination_facility": "FAC_S1_PORSEA",
                "items": [{"item_id": "INV_VAC_DPT_01", "quantity": 0}],
            },
        )
        assert err_qty["ok"] is False
        assert err_qty["is_error"] is True
        assert err_qty["error_code"] == "MCP_TOOL_ERROR"

        # 4. Business-level error terstruktur (tidak crash)
        nf_res = await bridge.call_tool(
            "get_shipment_status", {"shipment_id": "SHP-TIDAK-ADA"}
        )
        assert nf_res["ok"] is False
        assert nf_res["is_error"] is False
        assert nf_res["error_code"] == "SHIPMENT_NOT_FOUND"


@pytest.mark.anyio
async def test_mcp_bridge_connection_and_transport_errors_handled_safely(tmp_path):
    """Kegagalan koneksi, panggilan saat terputus, dan error transport ditangani aman tanpa crash."""
    # 1. Script MCP Server tidak ada -> MCPConnectionError yang jelas
    missing_script = tmp_path / "tidak_ada_mcp_server.py"
    bad_bridge = MCPToolBridge(script_path=missing_script, python_cmd=sys.executable)
    with pytest.raises(MCPConnectionError):
        await bad_bridge.connect()

    # 2. call_tool saat bridge belum terhubung -> return struktur error aman
    disconnected_res = await bad_bridge.call_tool(
        "check_inventory_stock", {"facility": "FAC_S0_BALIGE"}
    )
    assert disconnected_res["ok"] is False
    assert disconnected_res["is_error"] is True
    assert disconnected_res["transport_error"] is True
    assert disconnected_res["error_code"] == "MCP_NOT_CONNECTED"

    # 3. Kegagalan transport saat call_tool (simulasi transport/socket putus) -> MCP_TRANSPORT_ERROR aman
    server = create_mcp_server(
        db_path=tmp_path / "transport_err.db",
        retriever=_StubRetriever(),
        auto_seed=True,
    )
    async with MCPToolBridge(server=server) as bridge:

        class _BrokenClient:
            async def call_tool(self, *args, **kwargs):
                raise ConnectionResetError("Simulasi transport stdio terputus")

            async def __aexit__(self, *args):
                return None

        bridge._client = _BrokenClient()  # type: ignore[assignment]
        tr_err = await bridge.call_tool("check_inventory_stock", {})
        assert tr_err["ok"] is False
        assert tr_err["is_error"] is True
        assert tr_err["transport_error"] is True
        assert tr_err["error_code"] == "MCP_TRANSPORT_ERROR"
        assert "Simulasi transport stdio terputus" in tr_err["message"]


@pytest.mark.anyio
async def test_mcp_bridge_real_stdio_subprocess_connection():
    """Menguji koneksi runtime nyata MCPToolBridge ke `mcp_server.py` lewat PythonStdioTransport."""
    bridge = MCPToolBridge(python_cmd=sys.executable)
    async with bridge:
        assert bridge.transport_mode == "stdio"
        assert bridge.is_connected is True
        specs = bridge.list_discovered_tools()
        assert {s.name for s in specs} == EXPECTED_SIX_TOOLS

        declarations = bridge.to_gemini_function_declarations()
        assert len(declarations) == 6

        res = await bridge.call_tool(
            "check_inventory_stock",
            {"facility": "FAC_S0_BALIGE", "item_query": "VAC-DPT-HB"},
        )
        assert res["ok"] is True
        assert res["is_error"] is False
        assert res["data"]["items"][0]["item_id"] == "INV_VAC_DPT_01"


def test_mcp_bridge_stdio_transport_strips_gemini_api_key_from_child_env(monkeypatch):
    """Pastikan subprocess MCP Server tidak mewarisi GEMINI_API_KEY / GOOGLE_API_KEY."""
    monkeypatch.setenv("GEMINI_API_KEY", "should-not-leak-to-mcp-child")
    monkeypatch.setenv("GOOGLE_API_KEY", "should-not-leak-google-key")
    bridge = MCPToolBridge(python_cmd=sys.executable)
    transport = bridge._build_stdio_transport()
    assert "GEMINI_API_KEY" not in (transport.env or {})
    assert "GOOGLE_API_KEY" not in (transport.env or {})


def test_agent_config_temperature_and_top_p_defaults_env_and_validation():
    """Memastikan parameter decoding temperature dan top_p tervalidasi, muncul di repr/safe_dict, dan mendukung env."""
    cfg_default = AgentConfig.from_env(environ={})
    assert cfg_default.temperature == DEFAULT_GEMINI_TEMPERATURE == 0.1
    assert cfg_default.top_p == DEFAULT_GEMINI_TOP_P == 0.9
    assert "top_p=0.9" in repr(cfg_default)
    assert cfg_default.to_safe_dict()["temperature"] == 0.1
    assert cfg_default.to_safe_dict()["top_p"] == 0.9

    cfg_env = AgentConfig.from_env(
        environ={
            "SMARTCARE_GEMINI_TEMPERATURE": "0.25",
            "SMARTCARE_GEMINI_TOP_P": "0.8",
        }
    )
    assert cfg_env.temperature == 0.25
    assert cfg_env.top_p == 0.8
    assert cfg_env.to_safe_dict()["top_p"] == 0.8

    for bad_temp in (-0.1, 2.5):
        with pytest.raises(GeminiConfigurationError):
            AgentConfig(temperature=bad_temp)

    for bad_top_p in (0.0, 1.2):
        with pytest.raises(GeminiConfigurationError):
            AgentConfig(top_p=bad_top_p)

    with pytest.raises(GeminiConfigurationError):
        AgentConfig.from_env(environ={"SMARTCARE_GEMINI_TOP_P": "bukan_angka"})
