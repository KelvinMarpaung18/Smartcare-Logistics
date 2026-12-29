"""
Pengujian Deterministik Kerangka LLM-as-a-Judge & Dataset UAS (Tahap 3).

Memverifikasi tanpa panggilan API Gemini nyata (penilaian akhir menunggu OCR Amelia):
1. Validasi skema Pydantic `JudgeScoreSchema` (4 dimensi skala 1-5, tolak skor di luar batas/extra).
2. Kelengkapan 15 kasus uji pada `UAS_JUDGE_DATASET` (termasuk 5 kueri OOD/Near-OOD baru &
   kepatuhan acuan tetap Kabupaten Toba tanpa rute/faskes lama).
3. Pembentukan prompt terstruktur ber pembatas `<<<EVALUATED_CONTENT>>>` tanpa kebocoran API key.
4. Parsing JSON penilai (`parse_judge_output`) termasuk format berpagar ```json.
5. Agregasi skor rata-rata 4 dimensi (`compute_judge_summary`) dan ekspor Markdown Lampiran E.
"""

import json

import pytest
from pydantic import ValidationError

from smartcare_logistics.llm_judge import (
    JUDGE_DIMENSIONS,
    JUDGE_LIMITATIONS_NOTE,
    JUDGE_SYSTEM_INSTRUCTION,
    UAS_JUDGE_DATASET,
    GeminiLLMJudge,
    JudgeScoreSchema,
    build_llm_judge_prompt,
    compute_judge_summary,
    export_dataset_markdown,
    parse_judge_output,
)


class _StubJudgeAdapter:
    def __init__(self, raw_reply: str) -> None:
        self.raw_reply = raw_reply
        self.calls = []

    async def generate_judge_json(
        self, *, model: str, system_instruction: str, prompt: str
    ) -> str:
        self.calls.append(
            {
                "model": model,
                "system_instruction": system_instruction,
                "prompt": prompt,
            }
        )
        return self.raw_reply


def test_judge_score_schema_enforces_range_and_forbids_extra():
    """Skor di luar rentang 1..5 atau field asing wajib ditolak Pydantic."""
    ok = JudgeScoreSchema.model_validate(
        {
            "faithfulness_groundedness": 5,
            "answer_relevance": 4,
            "citation_accuracy": 5,
            "tool_calling_accuracy": 5,
            "reasoning": "Seluruh klaim sesuai bukti DOC06.",
        }
    )
    assert ok.mean_score == 4.75

    with pytest.raises(ValidationError):
        JudgeScoreSchema.model_validate(
            {
                "faithfulness_groundedness": 6,
                "answer_relevance": 4,
                "citation_accuracy": 5,
                "tool_calling_accuracy": 5,
                "reasoning": "Skor melebihi batas.",
            }
        )

    with pytest.raises(ValidationError):
        JudgeScoreSchema.model_validate(
            {
                "faithfulness_groundedness": 0,
                "answer_relevance": 4,
                "citation_accuracy": 5,
                "tool_calling_accuracy": 5,
                "reasoning": "Skor nol tidak valid.",
            }
        )

    with pytest.raises(ValidationError):
        JudgeScoreSchema.model_validate(
            {
                "faithfulness_groundedness": 5,
                "answer_relevance": 5,
                "citation_accuracy": 5,
                "tool_calling_accuracy": 5,
                "reasoning": "Ada extra field.",
                "extra_metric": 1,
            }
        )


def test_uas_judge_dataset_completeness_and_toba_scope():
    """Dataset memuat minimal 15 kasus lintas kategori, 5 OOD/Near-OOD baru, dan hanya domain Kab. Toba."""
    assert len(UAS_JUDGE_DATASET) == 15
    case_ids = [c.case_id for c in UAS_JUDGE_DATASET]
    assert len(set(case_ids)) == len(case_ids)

    new_ood_cases = [c for c in UAS_JUDGE_DATASET if c.is_new_ood]
    assert len(new_ood_cases) == 5
    for c in new_ood_cases:
        assert c.expected_status == "ABSTAINED"
        assert c.is_grounding_accepted("OUT_OF_DOMAIN")
        assert c.is_grounding_accepted("INSUFFICIENT_EVIDENCE")

    rag_03 = next(c for c in UAS_JUDGE_DATASET if c.case_id == "JG-RAG-03")
    assert "polio tetes (bOPV)" in rag_03.expected_answer

    # Pastikan tidak kembali ke entitas lintas kabupaten lama (Pangururan/Doloksanggul/Sidikalang/Tarutung)
    forbidden_legacy_places = (
        "pangururan",
        "doloksanggul",
        "sidikalang",
        "tarutung",
        "siantar",
    )
    for c in UAS_JUDGE_DATASET:
        combined = f"{c.query} {c.expected_answer}".lower()
        for legacy in forbidden_legacy_places:
            assert legacy not in combined, (
                f"Entitas lama '{legacy}' tidak boleh muncul di {c.case_id}"
            )
        assert c.expected_answer.strip()
        assert len(c.expected_tools) >= 1


def test_build_prompt_masks_api_key_and_parse_fenced_json():
    """Prompt penilai memakai delimiter ketat, menyamarkan API key, dan parsing JSON berpagar bekerja."""
    secret = "AIzaFakeSecretKeyJudgeTest1234567"
    case = UAS_JUDGE_DATASET[0]
    fake_resp = {
        "status": "SUCCESS",
        "grounding_status": "GROUNDED",
        "answer": f"Suhu vaksin 2-8°C (ref {secret}).",
        "verified_citations": [
            {"document_id": "DOC06", "page_number": 112, "chunk_id": "DOC06_P112_C001"}
        ],
        "simulation_labels": [],
        "trace": {
            "steps": [
                {
                    "step_index": 1,
                    "action_type": "GROUNDING_CHECK",
                    "tool_name": "search_policy_knowledge_base",
                    "observation_status": "OK",
                    "observation_summary": "DOC06 Hal. 112",
                    "grounding_status": "GROUNDED",
                    "citation_ids": ["DOC06_P112_C001"],
                }
            ]
        },
    }
    prompt = build_llm_judge_prompt(case, fake_resp, api_key=secret)
    assert "<<<EVALUATED_CONTENT>>>" in prompt
    assert "<<<END_EVALUATED_CONTENT>>>" in prompt
    assert secret not in prompt
    assert "***REDACTED***" in prompt

    fenced = (
        "```json\n"
        '{"faithfulness_groundedness": 5, "answer_relevance": 5, "citation_accuracy": 5, '
        '"tool_calling_accuracy": 5, "reasoning": "Semua klaim didukung DOC06 Hal. 112."}\n'
        "```"
    )
    parsed = parse_judge_output(fenced)
    assert parsed.faithfulness_groundedness == 5
    assert parsed.mean_score == 5.0


@pytest.mark.anyio
async def test_gemini_llm_judge_evaluator_and_summary():
    """GeminiLLMJudge memanggil adapter, mengembalikan JudgeScoreSchema, dan merangkum skor 4 dimensi."""
    stub_json = json.dumps(
        {
            "faithfulness_groundedness": 5,
            "answer_relevance": 4,
            "citation_accuracy": 5,
            "tool_calling_accuracy": 4,
            "reasoning": "Jawaban tepat dan alat sesuai.",
        }
    )
    adapter = _StubJudgeAdapter(stub_json)
    judge = GeminiLLMJudge(adapter, model_name="gemini-3.5-flash-lite")

    score = await judge.evaluate_case(
        UAS_JUDGE_DATASET[0],
        {
            "status": "SUCCESS",
            "grounding_status": "GROUNDED",
            "answer": "Suhu 2-8°C",
            "trace": {"steps": []},
        },
    )
    assert isinstance(score, JudgeScoreSchema)
    assert len(adapter.calls) == 1
    assert adapter.calls[0]["system_instruction"] == JUDGE_SYSTEM_INSTRUCTION

    summary = compute_judge_summary(
        [
            score.model_dump(),
            {
                "faithfulness_groundedness": 3,
                "answer_relevance": 4,
                "citation_accuracy": 3,
                "tool_calling_accuracy": 4,
                "reasoning": "Cukup.",
            },
        ]
    )
    assert summary["total_cases"] == 2
    for dim in JUDGE_DIMENSIONS:
        assert dim in summary["dimensions"]
    assert summary["dimensions"]["faithfulness_groundedness"]["mean_score"] == 4.0
    assert summary["overall_mean"] == 4.0
    assert JUDGE_LIMITATIONS_NOTE in summary["limitations_note"]

    md = export_dataset_markdown()
    assert "JG-RAG-01" in md
    assert "JG-NOOD-03" in md
