"""
Skrip Runner Evaluasi Akhir LLM-as-a-Judge & Analisis Latensi/Biaya (Siap Pakai).

CATATAN STATUS:
Skrip ini disiapkan pada Tahap 3 agar siap dijalankan saat seluruh fitur anggota tim
(termasuk modul OCR OpenCV milik Amelia) telah selesai digabungkan. Jangan dijalankan
sebagai penilaian akhir sebelum seluruh komponen terintegrasi.
"""

import asyncio
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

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
    GoogleGenAIModelAdapter,
    SmartCareReActAgent,
)
from smartcare_logistics.cli import load_dotenv_file  # noqa: E402
from smartcare_logistics.knowledge_base.retriever import (  # noqa: E402
    KnowledgeBaseRetriever,
)
from smartcare_logistics.llm_judge import (  # noqa: E402
    UAS_JUDGE_DATASET,
    GeminiLLMJudge,
    GoogleGenAIJudgeAdapter,
    compute_judge_summary,
)
from smartcare_logistics.mcp_client import MCPToolBridge  # noqa: E402
from smartcare_logistics.mcp_server import create_mcp_server  # noqa: E402
from smartcare_logistics.observability import compute_latency_cost_summary  # noqa: E402

OUT_JSON = REPO_ROOT / "docs" / "uas" / "llm_judge_results.json"


async def main() -> int:
    env = load_dotenv_file()
    cfg = AgentConfig.from_env(environ=env, require_api_key=True)
    client = create_gemini_client(cfg)
    agent_llm = GoogleGenAIModelAdapter(client)
    judge = GeminiLLMJudge(GoogleGenAIJudgeAdapter(client), model_name=cfg.model_name)
    retriever = KnowledgeBaseRetriever()

    results: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        for idx, case in enumerate(UAS_JUDGE_DATASET, start=1):
            server = create_mcp_server(
                db_path=tmp_path / f"judge_{idx}.db",
                retriever=retriever,
                auto_seed=True,
            )
            bridge = MCPToolBridge(server=server)
            async with bridge:
                agent = SmartCareReActAgent(
                    config=cfg, mcp_bridge=bridge, llm_client=agent_llm
                )
                resp = await agent.run(case.query, require_order_confirmation=True)
            resp_dict = resp.to_dict()
            score = await judge.evaluate_case(
                case, resp_dict, api_key=cfg.gemini_api_key
            )
            results.append(
                {
                    "case_id": case.case_id,
                    "category": case.category,
                    "is_new_ood": case.is_new_ood,
                    "actual_status": resp.status,
                    "actual_grounding": resp.grounding_status,
                    "answer_excerpt": sanitize_error_text(
                        (resp.answer or "")[:400], cfg.gemini_api_key
                    ),
                    "telemetry": dict(resp.telemetry),
                    "judge_score": score.model_dump(),
                }
            )
            await asyncio.sleep(1.5)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_name": cfg.model_name,
        "judge_summary": compute_judge_summary([r["judge_score"] for r in results]),
        "latency_cost_summary": compute_latency_cost_summary(results),
        "cases": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
