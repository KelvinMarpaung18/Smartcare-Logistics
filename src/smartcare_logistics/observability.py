"""
SmartCare Logistics - Modul Observabilitas & AgentOps (Tahap 1 Proyek Akhir).

Menyediakan:
1. Ekstraksi `usage_metadata` token Gemini (input, output, thoughts, total) secara aman
   termasuk untuk mode streaming maupun adapter uji offline.
2. Pelacakan latensi per komponen secara non-overlapping:
   - `retrieval_ms` : waktu pencarian Knowledge Base M3 (embedding + ChromaDB + BM25)
   - `mcp_tool_ms`  : waktu eksekusi alat FastMCP (non-KB dan overhead protokol di luar retrieval)
   - `llm_ms`       : total waktu inferensi Gemini API (`generate_content` / stream)
   - `total_ms`     : total waktu eksekusi end-to-end satu giliran `SmartCareReActAgent.run()`
3. Estimasi biaya per kueri berbasis konfigurasi tarif eksplisit (tidak mengarang tarif).
4. Logger observabilitas terstruktur JSONL (`StructuredTraceLogger`) yang menyamarkan API key
   serta membuang private chain-of-thought.
5. Agregasi statistik latensi `p50`, `p95`, rata-rata token, dan biaya untuk laporan Bab 4.6 & Lampiran D.
"""

import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from smartcare_logistics.agent_config import sanitize_error_text

agentops_logger = logging.getLogger("smartcare_logistics.agentops")

_GOOGLE_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z\-_]{20,}")


def _sanitize_for_observability(value: Any, api_key: Optional[str] = None) -> Any:
    """Menyamarkan API key eksplisit maupun pola kunci Google AI pada string/struktur log."""
    if isinstance(value, str):
        cleaned = sanitize_error_text(value, api_key)
        return _GOOGLE_KEY_PATTERN.sub("***REDACTED***", cleaned)
    if isinstance(value, list):
        return [_sanitize_for_observability(item, api_key) for item in value]
    if isinstance(value, dict):
        return {
            str(k): _sanitize_for_observability(v, api_key) for k, v in value.items()
        }
    return value


@dataclass(frozen=True)
class UsageMetrics:
    """Ringkasan pemakaian token dari satu atau beberapa panggilan LLM."""

    input_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0
    total_tokens: int = 0


def extract_usage_metadata(response: Any) -> UsageMetrics:
    """
    Mengekstrak metrik token secara aman dari `GenerateContentResponse` maupun dict mock.
    Mengembalikan angka 0 apabila metadata token tidak tersedia.
    """
    meta = (
        response.get("usage_metadata")
        if isinstance(response, dict)
        else getattr(response, "usage_metadata", None)
    )
    if meta is None:
        return UsageMetrics()

    def _int_field(*names: str) -> int:
        for name in names:
            raw = (
                meta.get(name) if isinstance(meta, dict) else getattr(meta, name, None)
            )
            if raw is not None:
                try:
                    return max(0, int(raw))
                except (TypeError, ValueError):
                    continue
        return 0

    in_tok = _int_field("prompt_token_count", "input_tokens")
    out_tok = _int_field("candidates_token_count", "output_tokens")
    th_tok = _int_field("thoughts_token_count", "thoughts_tokens")
    tot_tok = _int_field("total_token_count", "total_tokens")
    if tot_tok == 0 and (in_tok or out_tok or th_tok):
        tot_tok = in_tok + out_tok + th_tok

    return UsageMetrics(
        input_tokens=in_tok,
        output_tokens=out_tok,
        thoughts_tokens=th_tok,
        total_tokens=tot_tok,
    )


def _read_optional_rate(env: Mapping[str, str], var_name: str) -> Optional[float]:
    raw = env.get(var_name)
    if raw is None or not str(raw).strip():
        return None
    try:
        val = float(str(raw).strip())
        return val if val >= 0.0 else None
    except ValueError:
        return None


def estimate_query_cost_usd(
    input_tokens: int,
    output_tokens: int,
    *,
    input_cost_per_1m_usd: Optional[float] = None,
    output_cost_per_1m_usd: Optional[float] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> Optional[float]:
    """
    Menghitung estimasi biaya USD per kueri hanya jika tarif per 1 juta token
    diberikan secara eksplisit atau melalui `SMARTCARE_INPUT_COST_PER_1M_USD` dan
    `SMARTCARE_OUTPUT_COST_PER_1M_USD`. Mengembalikan None bila tarif tidak dikonfigurasi.
    """
    env = environ if environ is not None else os.environ
    in_rate = (
        input_cost_per_1m_usd
        if input_cost_per_1m_usd is not None
        else _read_optional_rate(env, "SMARTCARE_INPUT_COST_PER_1M_USD")
    )
    out_rate = (
        output_cost_per_1m_usd
        if output_cost_per_1m_usd is not None
        else _read_optional_rate(env, "SMARTCARE_OUTPUT_COST_PER_1M_USD")
    )
    if in_rate is None and out_rate is None:
        return None
    safe_in_rate = max(0.0, float(in_rate or 0.0))
    safe_out_rate = max(0.0, float(out_rate or 0.0))
    cost = (max(0, int(input_tokens)) / 1_000_000.0) * safe_in_rate + (
        max(0, int(output_tokens)) / 1_000_000.0
    ) * safe_out_rate
    return round(cost, 8)


class TelemetrySummarySchema(BaseModel):
    """Schema Pydantic v2 ketat untuk ringkasan latensi, token, dan biaya satu sesi."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = ""
    retrieval_ms: float = Field(default=0.0, ge=0.0)
    mcp_tool_ms: float = Field(default=0.0, ge=0.0)
    mcp_total_call_ms: float = Field(default=0.0, ge=0.0)
    llm_ms: float = Field(default=0.0, ge=0.0)
    total_ms: float = Field(default=0.0, ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    thoughts_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    llm_calls: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    estimated_cost_usd: Optional[float] = Field(default=None, ge=0.0)


class SessionTelemetryTracker:
    """Mengakumulasi metrik latensi per komponen dan token selama satu sesi agent."""

    def __init__(
        self,
        *,
        model_name: str = "",
        input_cost_per_1m_usd: Optional[float] = None,
        output_cost_per_1m_usd: Optional[float] = None,
        environ: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.model_name = model_name
        self._start_perf = time.perf_counter()
        self._input_cost_per_1m_usd = input_cost_per_1m_usd
        self._output_cost_per_1m_usd = output_cost_per_1m_usd
        self._environ = environ

        self.retrieval_ms: float = 0.0
        self.mcp_tool_ms: float = 0.0
        self.mcp_total_call_ms: float = 0.0
        self.llm_ms: float = 0.0
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.thoughts_tokens: int = 0
        self.total_tokens: int = 0
        self.llm_calls: int = 0
        self.tool_calls: int = 0

    def record_llm_call(
        self, wall_ms: float, usage: Optional[UsageMetrics] = None
    ) -> None:
        """Mencatat satu panggilan LLM (berhasil maupun gagal) beserta pemakaian token."""
        self.llm_calls += 1
        self.llm_ms += max(0.0, float(wall_ms))
        if usage is not None:
            self.input_tokens += max(0, int(usage.input_tokens))
            self.output_tokens += max(0, int(usage.output_tokens))
            self.thoughts_tokens += max(0, int(usage.thoughts_tokens))
            self.total_tokens += max(0, int(usage.total_tokens))

    def record_tool_call(
        self,
        *,
        wall_ms: float,
        retrieval_ms: Optional[float] = None,
    ) -> None:
        """
        Mencatat satu panggilan tool FastMCP. Jika alat melaporkan `retrieval_ms`
        internal (Knowledge Base), porsi tersebut dipisahkan ke `retrieval_ms` dan
        sisa overhead protokol dicatat pada `mcp_tool_ms` agar tidak terhitung ganda.
        """
        self.tool_calls += 1
        safe_wall = max(0.0, float(wall_ms))
        self.mcp_total_call_ms += safe_wall
        if retrieval_ms is not None and retrieval_ms >= 0.0:
            bounded_ret = (
                min(safe_wall, float(retrieval_ms))
                if safe_wall > 0.0
                else float(retrieval_ms)
            )
            self.retrieval_ms += bounded_ret
            self.mcp_tool_ms += max(0.0, safe_wall - bounded_ret)
        else:
            self.mcp_tool_ms += safe_wall

    def summarize(self, *, total_ms: Optional[float] = None) -> Dict[str, Any]:
        """Menghasilkan ringkasan telemetri tervalidasi Pydantic sebagai dictionary."""
        elapsed_ms = (
            max(0.0, float(total_ms))
            if total_ms is not None
            else max(0.0, (time.perf_counter() - self._start_perf) * 1000.0)
        )
        cost_usd = estimate_query_cost_usd(
            self.input_tokens,
            self.output_tokens,
            input_cost_per_1m_usd=self._input_cost_per_1m_usd,
            output_cost_per_1m_usd=self._output_cost_per_1m_usd,
            environ=self._environ,
        )
        summary = TelemetrySummarySchema(
            model_name=self.model_name,
            retrieval_ms=round(self.retrieval_ms, 2),
            mcp_tool_ms=round(self.mcp_tool_ms, 2),
            mcp_total_call_ms=round(self.mcp_total_call_ms, 2),
            llm_ms=round(self.llm_ms, 2),
            total_ms=round(elapsed_ms, 2),
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            thoughts_tokens=self.thoughts_tokens,
            total_tokens=self.total_tokens,
            llm_calls=self.llm_calls,
            tool_calls=self.tool_calls,
            estimated_cost_usd=cost_usd,
        )
        return summary.model_dump()


class StructuredTraceLogger:
    """
    Logger observabilitas terstruktur (JSONL) untuk sesi ReAct Agent.
    Selalu menyamarkan kredensial dan tidak pernah menuliskan private CoT.
    """

    def __init__(
        self,
        log_path: Optional[Path] = None,
        *,
        emit_python_log: bool = True,
    ) -> None:
        self.log_path: Optional[Path] = Path(log_path) if log_path is not None else None
        self.emit_python_log = bool(emit_python_log)
        self.records: List[Dict[str, Any]] = []

    def build_session_record(
        self,
        response: Any,
        *,
        model_name: str = "",
        api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Membentuk payload log terstruktur yang ter-sanitasi dari `AgentResponse`."""
        trace = getattr(response, "trace", None)
        raw_steps = list(getattr(trace, "steps", []) or [])
        telemetry = dict(getattr(response, "telemetry", None) or {})
        if not telemetry and trace is not None:
            telemetry = dict(getattr(trace, "telemetry", None) or {})

        safe_steps: List[Dict[str, Any]] = []
        for step in raw_steps:
            step_dict = step.to_dict() if hasattr(step, "to_dict") else dict(step)
            safe_steps.append(
                {
                    "step_index": step_dict.get("step_index"),
                    "action_type": step_dict.get("action_type"),
                    "tool_name": step_dict.get("tool_name"),
                    "observation_status": step_dict.get("observation_status"),
                    "grounding_status": step_dict.get("grounding_status"),
                    "latency_ms": step_dict.get("latency_ms"),
                    "citation_ids": list(step_dict.get("citation_ids") or []),
                }
            )

        record = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "event_type": "agent_session",
            "session_id": getattr(response, "session_id", ""),
            "model_name": model_name or telemetry.get("model_name", ""),
            "status": getattr(response, "status", ""),
            "grounding_status": getattr(response, "grounding_status", ""),
            "termination_reason": getattr(response, "termination_reason", ""),
            "error_code": getattr(response, "error_code", None),
            "iterations_used": getattr(response, "iterations_used", 0),
            "user_query": getattr(trace, "user_query", "") if trace is not None else "",
            "source_types": list(getattr(response, "source_types", []) or []),
            "verified_citation_count": len(
                getattr(response, "verified_citations", []) or []
            ),
            "telemetry": telemetry,
            "steps": safe_steps,
        }
        return _sanitize_for_observability(record, api_key)

    def log_response(
        self,
        response: Any,
        *,
        model_name: str = "",
        api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Mencatat satu sesi eksekusi agen ke memori, logger Python, dan file JSONL bila diset."""
        record = self.build_session_record(
            response, model_name=model_name, api_key=api_key
        )
        self.records.append(record)
        serialized = json.dumps(record, ensure_ascii=False)
        if self.emit_python_log:
            agentops_logger.info(serialized)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(serialized + "\n")
        return record


def resolve_default_trace_log_path(
    environ: Optional[Mapping[str, str]] = None,
) -> Optional[Path]:
    """Mengambil path log observabilitas dari `SMARTCARE_TRACE_LOG_PATH` bila diset."""
    env = environ if environ is not None else os.environ
    raw = env.get("SMARTCARE_TRACE_LOG_PATH")
    if raw is None or not str(raw).strip():
        return None
    return Path(str(raw).strip())


def load_jsonl_trace_records(log_path: Path) -> List[Dict[str, Any]]:
    """Membaca kembali baris-baris log JSONL observabilitas untuk analisis empiris."""
    path = Path(log_path)
    if not path.is_file():
        return []
    records: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        records.append(json.loads(cleaned))
    return records


def percentile(values: Sequence[float], q: float) -> float:
    """Menghitung persentil `q` (0..100) dengan interpolasi linier; mengembalikan 0.0 jika kosong."""
    if not values:
        return 0.0
    if not (0.0 <= q <= 100.0):
        raise ValueError("Persentil q harus berada pada rentang 0..100.")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    pos = (q / 100.0) * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return round(ordered[lo], 2)
    frac = pos - lo
    val = ordered[lo] + frac * (ordered[hi] - ordered[lo])
    return round(val, 2)


def _metric_stats(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0}
    mean_val = sum(values) / len(values)
    return {
        "p50_ms": percentile(values, 50.0),
        "p95_ms": percentile(values, 95.0),
        "mean_ms": round(mean_val, 2),
    }


def compute_latency_cost_summary(
    records: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """
    Menghitung ringkasan latensi per komponen (`p50`, `p95`, `mean`), pemakaian token,
    serta estimasi biaya per kueri dari kumpulan catatan observabilitas atau `AgentResponse`.
    """
    retrieval_vals: List[float] = []
    mcp_vals: List[float] = []
    llm_vals: List[float] = []
    total_vals: List[float] = []
    in_tokens_list: List[int] = []
    out_tokens_list: List[int] = []
    total_tokens_list: List[int] = []
    costs: List[float] = []

    for rec in records:
        tel = (
            rec.get("telemetry")
            if isinstance(rec, Mapping)
            else getattr(rec, "telemetry", None)
        )
        if not isinstance(tel, Mapping):
            continue
        retrieval_vals.append(float(tel.get("retrieval_ms") or 0.0))
        mcp_vals.append(float(tel.get("mcp_tool_ms") or 0.0))
        llm_vals.append(float(tel.get("llm_ms") or 0.0))
        total_vals.append(float(tel.get("total_ms") or 0.0))
        in_tokens_list.append(int(tel.get("input_tokens") or 0))
        out_tokens_list.append(int(tel.get("output_tokens") or 0))
        total_tokens_list.append(int(tel.get("total_tokens") or 0))
        if tel.get("estimated_cost_usd") is not None:
            costs.append(float(tel["estimated_cost_usd"]))

    count = len(total_vals)
    sum_in = sum(in_tokens_list)
    sum_out = sum(out_tokens_list)
    sum_tok = sum(total_tokens_list)
    return {
        "total_queries": count,
        "components": {
            "retrieval_kb": _metric_stats(retrieval_vals),
            "mcp_tool": _metric_stats(mcp_vals),
            "llm_inference": _metric_stats(llm_vals),
            "end_to_end": _metric_stats(total_vals),
        },
        "tokens": {
            "total_input_tokens": sum_in,
            "total_output_tokens": sum_out,
            "total_tokens": sum_tok,
            "mean_input_tokens": round(sum_in / count, 2) if count else 0.0,
            "mean_output_tokens": round(sum_out / count, 2) if count else 0.0,
        },
        "cost_usd": {
            "priced_queries": len(costs),
            "total_cost_usd": round(sum(costs), 8) if costs else None,
            "mean_cost_per_query_usd": round(sum(costs) / len(costs), 8)
            if costs
            else None,
        },
    }
