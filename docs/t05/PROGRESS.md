Selesai (Fase 0-2): Audit T05, bukti Gemini live, graf Toba 8 node/13 edge + heuristik A*, DB/MCP/UI Toba, perbaiki timeout KB, dan sesuaikan README.
Selesai (Fase 3 ringan + Benchmark 33 Kueri): Perluas gate OOD & substance gate (NOOD-05/07/08 & Q10 aman), tambah 3 sinonim + 6 OOD ke benchmark.py (33 kueri: OOD Rej Hybrid 78.6% -> 100.0%, Zero Leakage True).
Selesai (Fase 4 + Konfirmasi Order Setujui/Batal): Tambah format_markdown_display, accordion Template Pertanyaan Uji tertutup (6 label jelas), kartu sambutan 4 contoh Toba, serta penegakan kode dry_run=True di mcp_server.py & agent_core.py hingga tombol Setujui diklik di web_ui.py (plus tombol Batal); test ditambahkan di test_agent.py & test_app.py.
Selesai (Fase 5): Perbarui README.md (benchmark 33 kueri Sebelum vs Sesudah, cakupan Kab. Toba, penegakan Setujui/Batal, cara menjalankan & model embedding) dan buat docs/t05/VIDEO_DEMO.md (<= 3 menit).
Status akhir: Seluruh kode & dokumentasi T05 siap di branch feature/t05-rs-toba-revision; jalankan `uv run pytest -c pyproject.toml -v` (dengan `$env:HF_HUB_OFFLINE="1"`) dan `uv run python app.py` di terminal lokal untuk verifikasi akhir.

