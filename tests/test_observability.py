"""
Pengujian Observabilitas & AgentOps (Tahap 1 — Bagian QA, Evaluation & Ethics Lead).

Memverifikasi:
1. Ekstraksi `usage_metadata` token (input, output, thoughts, total) dan pemakaian nilai 0 bila kosong.
2. Perhitungan latensi per komponen (`retrieval_ms`, `mcp_tool_ms`, `llm_ms`, `total_ms`) tanpa hitung ganda.
3. Perhitungan persentil (`p50`, `p95`) dan estimasi biaya per kueri (hanya bila tarif diberikan eksplisit).
4. Pencatatan log JSONL terstruktur (`StructuredTraceLogger`) bebas dari kebocoran API key maupun private CoT.
5. Integrasi end-to-end pada `SmartCareReActAgent.run()` (mode non-streaming & streaming) dan kepatuhan skema Pydantic.
"""

import json

import pytest
from google.genai import types

from smartcare_logistics.agent_config import AgentConfig
from smartcare_logistics.agent_core import AgentResponseSchema, SmartCareReActAgent
from smartcare_logistics.mcp_client import MCPToolBridge
from smartcare_logistics.mcp_server import create_mcp_server
from smartcare_logistics.observability import (
    SessionTelemetryTracker,
    StructuredTraceLogger,
    compute_latency_cost_summary,
    estimate_query_cost_usd,
    extract_usage_metadata,
    load_jsonl_trace_records,
    percentile,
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
            "latency_ms": 12.5,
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


class _ReplayWithUsageAdapter:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    async def generate_content(self, *, model, contents, config):
        resp = self._responses[self.calls]
        self.calls += 1
        return resp


class _StreamingWithUsageAdapter:
    def __init__(self, chunk_batches):
        self._batches = list(chunk_batches)
        self.calls = 0

    async def generate_content(self, *, model, contents, config):
        raise AssertionError(
            "generate_content tidak semestinya dipanggil saat stream_tokens=True"
        )

    async def generate_content_stream(self, *, model, contents, config):
        batch = self._batches[self.calls]
        self.calls += 1

        async def _gen():
            for chunk in batch:
                yield chunk

        return _gen()


def test_extract_usage_metadata_and_cost_estimation():
    """Ekstraksi token aman pada objek Gemini, dict, dan None; biaya dihitung hanya jika tarif diset."""
    assert extract_usage_metadata(None).total_tokens == 0

    resp = types.GenerateContentResponse(
        candidates=[],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=120,
            candidates_token_count=45,
            thoughts_token_count=10,
            total_token_count=175,
        ),
    )
    usage = extract_usage_metadata(resp)
    assert usage.input_tokens == 120
    assert usage.output_tokens == 45
    assert usage.thoughts_tokens == 10
    assert usage.total_tokens == 175

    # Tanpa tarif eksplisit/env, biaya mengembalikan None (tidak mengarang tarif)
    assert estimate_query_cost_usd(120, 45, environ={}) is None
    # Dengan tarif eksplisit
    cost = estimate_query_cost_usd(
        1_000_000,
        500_000,
        input_cost_per_1m_usd=0.10,
        output_cost_per_1m_usd=0.40,
        environ={},
    )
    assert cost == pytest.approx(0.30, rel=1e-6)


def test_session_telemetry_tracker_separates_retrieval_and_mcp_overhead():
    """Pemanggilan KB memisahkan porsi retrieval_ms dari overhead protokol FastMCP tanpa hitung ganda."""
    tracker = SessionTelemetryTracker(
        model_name="gemini-3.5-flash-lite",
        input_cost_per_1m_usd=0.10,
        output_cost_per_1m_usd=0.40,
        environ={},
    )
    tracker.record_tool_call(
        wall_ms=30.0, retrieval_ms=22.0
    )  # retrieval=22, overhead mcp=8
    tracker.record_tool_call(wall_ms=10.0, retrieval_ms=None)  # non-KB mcp=10
    tracker.record_llm_call(
        150.0,
        extract_usage_metadata(
            {"usage_metadata": {"input_tokens": 500, "output_tokens": 100}}
        ),
    )
    summary = tracker.summarize(total_ms=200.0)
    assert summary["retrieval_ms"] == 22.0
    assert summary["mcp_tool_ms"] == 18.0
    assert summary["mcp_total_call_ms"] == 40.0
    assert summary["llm_ms"] == 150.0
    assert summary["total_ms"] == 200.0
    assert summary["input_tokens"] == 500
    assert summary["output_tokens"] == 100
    assert summary["total_tokens"] == 600
    assert summary["llm_calls"] == 1
    assert summary["tool_calls"] == 2
    assert summary["estimated_cost_usd"] == pytest.approx(0.00009, rel=1e-6)


def test_percentile_and_latency_cost_summary():
    """Statistik p50, p95, mean, dan total token terhitung benar."""
    assert percentile([], 50) == 0.0
    assert percentile([10.0], 95) == 10.0
    assert percentile([10.0, 20.0, 30.0, 40.0, 100.0], 50) == 30.0
    assert percentile([10.0, 20.0, 30.0, 40.0, 100.0], 95) == 88.0

    records = [
        {
            "telemetry": {
                "retrieval_ms": 10.0,
                "mcp_tool_ms": 5.0,
                "llm_ms": 100.0,
                "total_ms": 120.0,
                "input_tokens": 100,
                "output_tokens": 20,
                "total_tokens": 120,
                "estimated_cost_usd": 0.0001,
            }
        },
        {
            "telemetry": {
                "retrieval_ms": 20.0,
                "mcp_tool_ms": 15.0,
                "llm_ms": 200.0,
                "total_ms": 250.0,
                "input_tokens": 200,
                "output_tokens": 40,
                "total_tokens": 240,
                "estimated_cost_usd": 0.0002,
            }
        },
        {
            "telemetry": {
                "retrieval_ms": 30.0,
                "mcp_tool_ms": 25.0,
                "llm_ms": 300.0,
                "total_ms": 360.0,
                "input_tokens": 300,
                "output_tokens": 60,
                "total_tokens": 360,
                "estimated_cost_usd": 0.0003,
            }
        },
    ]
    agg = compute_latency_cost_summary(records)
    assert agg["total_queries"] == 3
    assert agg["components"]["retrieval_kb"]["p50_ms"] == 20.0
    assert agg["components"]["mcp_tool"]["mean_ms"] == 15.0
    assert agg["components"]["llm_inference"]["p95_ms"] == 290.0
    assert agg["components"]["end_to_end"]["p50_ms"] == 250.0
    assert agg["tokens"]["total_input_tokens"] == 600
    assert agg["tokens"]["total_output_tokens"] == 120
    assert agg["cost_usd"]["total_cost_usd"] == pytest.approx(0.0006, rel=1e-6)


@pytest.mark.anyio
async def test_agent_records_component_latency_usage_and_sanitized_jsonl_log(tmp_path):
    """SmartCareReActAgent merekam latensi langkah, token usage, skema Pydantic, dan JSONL tanpa rahasia."""
    secret_key = "AIzaTestFakeSecretKeyForMasking123456789"
    secret_cot = "PRIVATE_THOUGHT_MUST_NOT_IN_LOG"
    log_file = tmp_path / "logs" / "trace.jsonl"

    server = create_mcp_server(
        db_path=tmp_path / "obs.db", retriever=_StubRetriever(), auto_seed=True
    )
    bridge = MCPToolBridge(server=server)
    adapter = _ReplayWithUsageAdapter(
        [
            types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        content=types.Content(
                            role="model",
                            parts=[
                                types.Part(text=secret_cot, thought=True),
                                types.Part.from_function_call(
                                    name="search_policy_knowledge_base",
                                    args={"query": "suhu cold room vaksin"},
                                ),
                            ],
                        )
                    )
                ],
                usage_metadata=types.GenerateContentResponseUsageMetadata(
                    prompt_token_count=210,
                    candidates_token_count=25,
                    total_token_count=235,
                ),
            ),
            types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        content=types.Content(
                            role="model",
                            parts=[
                                types.Part.from_text(
                                    text=f"Suhu cold room 2°C s.d. 8°C [CIT:DOC06_P112_C001|DOC06|112] (ref={secret_key})."
                                )
                            ],
                        )
                    )
                ],
                usage_metadata=types.GenerateContentResponseUsageMetadata(
                    prompt_token_count=340,
                    candidates_token_count=35,
                    total_token_count=375,
                ),
            ),
        ]
    )

    cfg = AgentConfig(model_name="gemini-3.5-flash-lite", gemini_api_key=secret_key)
    trace_logger = StructuredTraceLogger(log_path=log_file, emit_python_log=False)
    agent = SmartCareReActAgent(
        config=cfg,
        mcp_bridge=bridge,
        llm_client=adapter,
        trace_logger=trace_logger,
    )

    async with bridge:
        res = await agent.run("Berapa standar suhu penyimpanan cold room vaksin?")

    assert res.status == "SUCCESS"
    # Validasi Pydantic v2 ketat harus lolos bersama telemetry
    validated = res.to_pydantic()
    assert isinstance(validated, AgentResponseSchema)
    assert res.telemetry["llm_calls"] == 2
    assert res.telemetry["tool_calls"] == 1
    assert res.telemetry["input_tokens"] == 550
    assert res.telemetry["output_tokens"] == 60
    assert res.telemetry["total_tokens"] == 610
    assert res.telemetry["total_ms"] >= 0.0
    assert res.telemetry["llm_ms"] >= 0.0
    assert res.telemetry["retrieval_ms"] >= 0.0

    # Langkah tool dan final answer memiliki latency_ms terisi
    tool_steps = [
        s for s in res.trace.steps if s.tool_name == "search_policy_knowledge_base"
    ]
    assert len(tool_steps) == 1
    assert tool_steps[0].latency_ms is not None and tool_steps[0].latency_ms >= 0.0
    assert (
        res.trace.steps[-1].latency_ms is not None
        and res.trace.steps[-1].latency_ms >= 0.0
    )

    # Log JSONL tersimpan rapi dan bebas API key / private CoT
    loaded = load_jsonl_trace_records(log_file)
    assert len(loaded) == 1
    raw_text = log_file.read_text(encoding="utf-8")
    assert secret_key not in raw_text
    assert secret_cot not in raw_text
    assert json.loads(raw_text.splitlines()[0])["telemetry"]["total_tokens"] == 610


@pytest.mark.anyio
async def test_agent_streaming_preserves_usage_metadata_in_telemetry(tmp_path):
    """Mode streaming tetap meneruskan usage_metadata dari chunk terakhir ke telemetry sesi."""
    server = create_mcp_server(
        db_path=tmp_path / "obs_stream.db", retriever=_StubRetriever(), auto_seed=True
    )
    bridge = MCPToolBridge(server=server)
    adapter = _StreamingWithUsageAdapter(
        [
            [
                types.GenerateContentResponse(
                    candidates=[
                        types.Candidate(
                            content=types.Content(
                                role="model",
                                parts=[types.Part.from_text(text="Halo, ")],
                            )
                        )
                    ]
                ),
                types.GenerateContentResponse(
                    candidates=[
                        types.Candidate(
                            content=types.Content(
                                role="model",
                                parts=[
                                    types.Part.from_text(text="saya siap membantu.")
                                ],
                            )
                        )
                    ],
                    usage_metadata=types.GenerateContentResponseUsageMetadata(
                        prompt_token_count=90,
                        candidates_token_count=15,
                        total_token_count=105,
                    ),
                ),
            ]
        ]
    )
    cfg = AgentConfig(
        model_name="gemini-3.5-flash-lite", gemini_api_key="dummy_stream_key_obs"
    )
    trace_logger = StructuredTraceLogger(log_path=None, emit_python_log=False)
    agent = SmartCareReActAgent(
        config=cfg,
        mcp_bridge=bridge,
        llm_client=adapter,
        trace_logger=trace_logger,
    )

    async with bridge:
        res = await agent.run("Halo SmartCare", stream_tokens=True)

    assert res.status == "SUCCESS"
    assert res.telemetry["input_tokens"] == 90
    assert res.telemetry["output_tokens"] == 15
    assert res.telemetry["total_tokens"] == 105
    assert len(trace_logger.records) == 1


@pytest.mark.anyio
async def test_web_ui_runtime_writes_latency_trace_to_jsonl(tmp_path):
    """Aplikasi web menulis trace latensi terstruktur ke trace.jsonl dan default mengarah ke logs/trace.jsonl."""
    from smartcare_logistics.web_ui import (
        DEFAULT_TRACE_LOG_PATH,
        SmartCareWebRuntime,
        create_initial_session_state,
        stream_chat_turn,
    )

    assert DEFAULT_TRACE_LOG_PATH.parent.name == "logs"
    assert DEFAULT_TRACE_LOG_PATH.name == "trace.jsonl"

    adapter = _ReplayWithUsageAdapter(
        [
            types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        content=types.Content(
                            role="model",
                            parts=[types.Part.from_text(text="Halo dari Web UI.")],
                        )
                    )
                ],
                usage_metadata=types.GenerateContentResponseUsageMetadata(
                    prompt_token_count=40,
                    candidates_token_count=10,
                    total_token_count=50,
                ),
            )
        ]
    )
    custom_log = tmp_path / "logs" / "trace.jsonl"
    runtime = SmartCareWebRuntime(
        db_path=tmp_path / "web_obs.db",
        retriever=_StubRetriever(),
        llm_client=adapter,
        environ={"GEMINI_API_KEY": "dummy_web_obs_key"},
        stream_delay_seconds=0.0,
        trace_log_path=custom_log,
    )
    frames = []
    async for frame in stream_chat_turn(
        runtime, "Halo SmartCare", [], create_initial_session_state()
    ):
        frames.append(frame)

    assert len(frames) >= 1
    assert custom_log.is_file()
    records = load_jsonl_trace_records(custom_log)
    assert len(records) == 1
    assert records[0]["telemetry"]["total_tokens"] == 50
    assert records[0]["telemetry"]["total_ms"] >= 0.0
    assert "dummy_web_obs_key" not in custom_log.read_text(encoding="utf-8")
