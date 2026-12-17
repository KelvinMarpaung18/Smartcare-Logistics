Selesai (Fase 0-2): Audit T05, bukti Gemini live, graf Toba 8 node/13 edge + heuristik A*, DB/MCP/UI Toba, perbaiki timeout KB, dan sesuaikan README.
Selesai (Fase 3 ringan + Benchmark 33 Kueri): Perluas gate OOD & substance gate (NOOD-05/07/08 & Q10 aman), tambah 3 sinonim + 6 OOD ke benchmark.py (33 kueri: OOD Rej Hybrid 78.6% -> 100.0%, Zero Leakage True).
Selesai (Fase 4 + Konfirmasi Order Setujui/Batal): Tambah format_markdown_display, accordion Mode Demo tertutup, kartu sambutan 4 contoh Toba, serta penegakan kode dry_run=True di mcp_server.py & agent_core.py hingga tombol Setujui diklik di web_ui.py (plus tombol Batal); test ditambahkan di test_agent.py & test_app.py.
Status uji: py_compile seluruh file ubahan lulus (exit 0); test terkait gradio/anyio tidak dijalankan penuh di sandbox (menunggu eksekusi pytest penuh lokal oleh pengguna).
Sisa: (3) Fase 5 pembaruan akhir README.md dan pembuatan docs/t05/VIDEO_DEMO.md (maks 3 menit).

