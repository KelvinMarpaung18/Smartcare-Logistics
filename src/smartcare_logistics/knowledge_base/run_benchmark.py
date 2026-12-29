"""
Skrip Eksekusi Benchmark Evaluasi Retrieval Milestone 3 (Diperluas untuk T04 & T05 Fase 3).
Menjalankan pengujian 33 queries (istilah asli, sinonim, parafrasa, ambigu, OOD umum, near-OOD)
pada mode Dense, BM25, dan Hybrid RRF, serta membandingkan skor Sebelum vs Sesudah Fase 3.
"""

from tabulate import tabulate

from .benchmark import BENCHMARK_QUERIES, RetrievalBenchmark
from .retriever import KnowledgeBaseRetriever


def _build_summary_rows(results):
    rows = []
    for mode in ["dense", "bm25", "hybrid"]:
        s = results[mode]["summary"]
        rows.append(
            [
                mode.upper(),
                f"{s['mean_precision_at_5']:.4f}",
                f"{s['mean_recall_at_5']:.4f}",
                f"{s['mean_mrr']:.4f}",
                f"{s['average_latency_ms']:.2f} ms",
                f"{s['ood_rejection_rate_percent']:.1f}%",
                f"{s['safe_rejection_rate_percent']:.1f}%",
                f"{s['status_accuracy_percent']:.1f}%",
                str(s["zero_leakage_verified"]),
            ]
        )
    return rows


def main():
    print(
        f"=== MEMULAI BENCHMARK EVALUASI RETRIEVAL ({len(BENCHMARK_QUERIES)} QUERIES) ==="
    )
    retriever = KnowledgeBaseRetriever()
    benchmark = RetrievalBenchmark(retriever=retriever)

    results_before = benchmark.run_benchmark(
        modes=["dense", "bm25", "hybrid"],
        top_k=5,
        enable_substance_gate=False,
        save_results=False,
    )
    results = benchmark.run_benchmark(
        modes=["dense", "bm25", "hybrid"],
        top_k=5,
        enable_substance_gate=True,
        save_results=True,
    )

    headers = [
        "Metode",
        "Mean P@5",
        "Mean R@5",
        "Mean MRR",
        "Avg Latency",
        "OOD Rej (%)",
        "All Safe Rej (%)",
        "Status Acc (%)",
        "Zero Leakage",
    ]
    print("\n--- RINGKASAN SEBELUM FASE 3 (TANPA SUBSTANCE GATE M3) ---")
    print(
        tabulate(
            _build_summary_rows(results_before), headers=headers, tablefmt="github"
        )
    )

    print("\n--- RINGKASAN SESUDAH FASE 3 (DENGAN SUBSTANCE GATE M3) ---")
    print(tabulate(_build_summary_rows(results), headers=headers, tablefmt="github"))

    print("\n--- BREAKDOWN PER KATEGORI KUERI (HYBRID - SESUDAH FASE 3) ---")
    hyb_types = results["hybrid"]["by_query_type"]
    for qtype, metrics in hyb_types.items():
        print(f"  * {qtype:<12}: {metrics}")

    print("\n--- DETAIL HASIL PER QUERY (HYBRID - SESUDAH FASE 3) ---")
    for q in results["hybrid"]["queries_evaluated"]:
        qid = q["query_id"]
        qtype = q["query_type"]
        if q.get("expected_rejected"):
            print(
                f"  {qid} [{qtype}]: Status={q['actual_status']} (Exp={q['expected_status']}) | "
                f"Rejected={q['correct_rejection']} | LeakedDocs={len(q['retrieved_doc_ids'])} | "
                f"Sim={q['top_similarity']:.4f}"
            )
        else:
            print(
                f"  {qid} [{qtype}]: Status={q['actual_status']} | P@5={q['precision_at_k']:.2f}, "
                f"R@5={q['recall_at_k']:.2f}, MRR={q['mrr']:.2f}, Sim={q['top_similarity']:.4f}, "
                f"TopDocs={q['retrieved_doc_ids'][:3]}"
            )


if __name__ == "__main__":
    main()
