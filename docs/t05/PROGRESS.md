Selesai (Fase 0-2): Audit T05, bukti Gemini live, graf Toba 8 node/13 edge + heuristik A*, DB/MCP/UI Toba, perbaiki timeout KB, dan sesuaikan README.
Selesai (Fase 3 ringan): Perluas _STRICT_GAP_ASPECTS + entitas Toba di grounding.py, substance gate di retriever.py, dan perbaiki nudge MISSING_OPERATIONAL_EVIDENCE di agent_core.py (NOOD-05/07/08 ditolak).
Selesai (Fase 4 ringan): Tambah format_markdown_display ($\rightarrow$ ke → dan A* ke A-star), pindahkan skenario uji ke accordion Mode Demo (tertutup), tambah kartu sambutan + 4 contoh Toba, dan perbarui test_app.py.
Status uji Fase 4: py_compile lulus (exit 0); pytest tests/test_app.py terhenti >3 menit di sandbox saat import gradio/pandas (_path_stat).
Sisa: Jalankan tests/test_app.py dan pytest penuh di luar sandbox/terminal lokal, lalu lanjut Fase 5 (uji E2E live & skenario video demo).

