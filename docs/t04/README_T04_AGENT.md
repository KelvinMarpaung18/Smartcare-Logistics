# SmartCare Logistics — Enterprise AI Agent Pipeline (T04 / Milestone 4)

Dokumen ini merangkum arsitektur, alur ReAct, kontrak enam MCP tools, mekanisme *grounding* dan mitigasi halusinasi, pemisahan data simulasi, panduan menjalankan CLI (`smartcare-agent`), serta batasan sistem berdasarkan implementasi aktual pada branch `feature/t04-foundation`.

---

## A. Arsitektur Sistem

Sistem T04 menyatukan penalaran **Gemini 2.5 Flash**, **Knowledge Base (M3)**, **Database Operasional SQLite**, **Algoritma Optimasi (M1 & M2)**, dan **FastMCP Server** dalam arsitektur terpisah:

```mermaid
flowchart TB
    User["Pengguna (Terminal / CLI)"] --> CLI["CLI Entrypoint (cli.py / smartcare-agent)\nOpsi: --model, --max-iterations, --show-trace, --query, --env-file"]
    CLI --> CFG["AgentConfig (agent_config.py)\nGEMINI_API_KEY env-only | gemini-2.5-flash | max_iterations=8"]
    CLI --> Agent["SmartCareReActAgent (agent_core.py)\nManual ReAct Loop | AgentTrace | Read-Only Guard | No Private CoT"]

    Agent <-->|"GenerateContentConfig(include_thoughts=False, AFC disabled)"| Gemini["Gemini 2.5 Flash (google-genai 2.23.0)"]
    Agent <-->|"MCP Protocol (list_tools / call_tool)"| Bridge["MCPToolBridge (mcp_client.py)\nIn-Memory FastMCP & PythonStdioTransport | Schema Normalizer"]
    Agent <-->|"Tahap 3-stage Verification & Citation Guard"| GV["GroundingVerifier & VerifiedEvidenceStore (grounding.py)"]

    Bridge <--> Server["FastMCP Server (mcp_server.py)\n'SmartCare Logistics Enterprise MCP Server'\nmask_error_details=True | strict_input_validation=True"]
    Server --> SQLite["OperationalDatabase (database.py)\n6 Tabel SQLite + PRAGMA foreign_keys=ON + Transaksi ACID [DATA SIMULASI]"]
    Server --> M1["Milestone 1 (search.py)\nGRAPH S0-S7 | UCS & A* Search"]
    Server --> M2["Milestone 2 (solver.py)\nCSP + AC-3 + MRV/LCV/Forward Checking"]
    Server --> M3["Milestone 3 (knowledge_base/)\nE5 Base + ChromaDB + BM25 + RRF + OOD Gate"]
```

Ringkasan tanggung jawab modul:
1. **`agent_config.py`**: Mengelola pembacaan `GEMINI_API_KEY` dari environment variable, default model `gemini-2.5-flash`, batas `max_iterations = 8`, timeout MCP/LLM, masking key (`***REDACTED***`), dan `create_gemini_client()`.
2. **`mcp_client.py`**: `MCPToolBridge` membungkus `fastmcp.Client` (transport in-memory maupun `PythonStdioTransport`), melakukan discovery 6 tools, mengonversi JSON Schema menjadi `types.FunctionDeclaration(parameters_json_schema=...)` (dengan `normalize_json_schema_for_gemini()`), serta mengeksekusi `call_tool(..., raise_on_error=False)`.
3. **`grounding.py`**: `VerifiedEvidenceStore` menjaga bukti per sesi secara terisolasi; `GroundingVerifier` melakukan verifikasi 3 tahap (staging -> kecukupan substansi -> commit), memvalidasi sitasi (`validate_citations()`), dan memisahkan sumber Knowledge Base vs data simulasi.
4. **`agent_core.py`**: `SmartCareReActAgent` mengatur siklus ReAct secara manual, menjaga `include_thoughts=False` + membuang `part.thought`, menegakkan read-only order guard, melakukan *self-correction*, dan mencatat jejak teraudit pada `AgentTrace`.
5. **`mcp_server.py` & `database.py`**: Mengekspos 6 MCP tools terstandar dan mengelola 6 tabel SQLite simulasi Toba.
6. **`cli.py`**: Entrypoint CLI `smartcare-agent` (mode interaktif maupun `--query`), memuat `.env` opsional via stdlib tanpa dependensi tambahan, memformat jawaban + sitasi + label simulasi + trace aman, dan selalu menutup koneksi MCP via `finally: await bridge.close()`.

---

## B. Alur ReAct (Thought → Action → Observation → Evaluation → Final Answer)

Alur eksekusi dalam `SmartCareReActAgent.run()`:

1. **User Query**: Pertanyaan masuk dari CLI ke `SmartCareReActAgent.run()`.
2. **Initialization & Discovery**: Membuat `VerifiedEvidenceStore` terisolasi per `session_id`, memastikan `MCPToolBridge` terhubung, mengambil `FunctionDeclaration` hasil discovery 6 MCP tools, dan menyusun `GenerateContentConfig(automatic_function_calling=disable, thinking_config=include_thoughts:False)`.
3. **Gemini Decision (Thought)**: Gemini memutuskan apakah perlu memanggil tool (`FunctionCall`) atau sudah siap menyusun `Final Answer`. Setiap `part.thought == True` dibuang agar *private chain-of-thought* model tidak pernah masuk ke respons maupun `AgentTrace`.
4. **Action Validation**: Agen memvalidasi nama tool terhadap hasil discovery, memvalidasi parameter wajib JSON, memeriksa *write guard* (melarang `create_distribution_order` jika query hanya meminta pemeriksaan/rekomendasi), dan mencegah pengulangan identik panggilan gagal (`DUPLICATE_FAILED_ACTION`).
5. **MCP Client → MCP Server → Tool Execution**: `MCPToolBridge.call_tool()` mengirim panggilan JSON-RPC ke `FastMCP Server`, yang mengeksekusi SQLite / M1 / M2 / M3.
6. **Observation & Grounding**: Agen menerima hasil terstruktur (`OK`, `BUSINESS_ERROR`, `VALIDATION_ERROR`, `TRANSPORT_ERROR`, `OUT_OF_DOMAIN`, `NO_EVIDENCE`), memverifikasinya dengan `GroundingVerifier.verify_mcp_tool_result()`, lalu mencatat `TraceStep` ke `AgentTrace`.
7. **Evaluation & Self-Correction**: Hasil observasi + status grounding dikirim balik ke Gemini via `Part.from_function_response`. Jika terjadi error validasi/business error (mis. `COLD_CHAIN_VIOLATION`), model mengoreksi parameter pada iterasi berikutnya dalam batas `max_iterations`.
8. **Final Answer & Citation Gate**: Sebelum mengembalikan `AgentResponse`, agen memeriksa kewajiban *abstention* bila RAG tidak berstatus `GROUNDED`, memvalidasi seluruh sitasi klaim terhadap `VerifiedEvidenceStore`, dan memastikan label `DATA SIMULASI` tercantum untuk data operasional/algoritma.

---

## C. Enam MCP Tools (`src/smartcare_logistics/mcp_server.py`)

| No | Nama Tool | Tujuan | Input Utama (Wajib & Opsional) | Output Aktual |
|---|---|---|---|---|
| 1 | `check_inventory_stock` | Memeriksa stok inventaris medis terisolasi per fasilitas di SQLite (simulasi). | Opsional: `facility`, `item_query`, `category`, `cold_chain_only` | `ok`, `is_simulation_data`, `simulation_notice`, `total_items`, `items` (stok, reserved, batch, kedaluwarsa, rentang suhu). Error: `FACILITY_NOT_FOUND` / `ITEM_NOT_FOUND`. |
| 2 | `get_shipment_status` | Mengambil detail pengiriman, asal/tujuan, armada, rute, biaya, item, dan log suhu. | Wajib: `shipment_id` | `ok`, `is_simulation_data`, `shipment` (dengan key `shipment_status`, `items`, `cold_chain_logs`, `has_temp_excursion`). Error: `SHIPMENT_NOT_FOUND`. |
| 3 | `create_distribution_order` | Membuat pesanan distribusi baru secara transaksional di SQLite, memvalidasi stok/bobot/suhu, dan menghitung rute M1. | Wajib: `origin_facility`, `destination_facility`, `items` (`OrderItemInput`); Opsional: `vehicle_id`, `priority_level`, `notes`, `shipment_id` | `ok`, `total_estimated_weight_kg`, `vehicle_max_payload_kg`, `shipment` (dengan key `status`). Error terstruktur: `COLD_CHAIN_VIOLATION`, `PAYLOAD_CAPACITY_EXCEEDED`, `INSUFFICIENT_STOCK`, dll. |
| 4 | `optimize_delivery_route` | Menghitung rute optimal wilayah Toba menggunakan algoritma UCS dan/atau A* M1 (`S0`–`S7`). | Wajib: `origin_node`, `destination_node`; Opsional: `algorithm` (`astar`/`ucs`/`both`) | `ok`, `recommended_route`, `details` (`ucs`, `astar`), dan `comparison` bila `both`. Error: `INVALID_NODE`, `NO_ROUTE_FOUND`. |
| 5 | `allocate_coldchain_fleet` | Mengalokasikan armada ke fasilitas tujuan dengan CSP Solver M2 (`AC-3` + MRV/LCV/FC), validasi SQLite, & normalisasi fasilitas. | Wajib: `destination_facilities`; Opsional: `cold_chain_required_facilities`, `deep_freeze_required_facilities`, `required_payload_kg`, `forbidden_assignments`, `only_available_vehicles`, `candidate_vehicles` | `ok`, `allocated`, `assignments_map`, `assignments`, `normalized_facilities`, `excluded_unavailable_vehicles`, `solver_stats`. Error: `UNKNOWN_VEHICLE`, `NO_AVAILABLE_VEHICLES`, `NO_LEGAL_ALLOCATION`. |
| 6 | `search_policy_knowledge_base` | Mencari bukti regulasi kefarmasian & cold-chain pada Knowledge Base T03 beserta penolakan keras OOD/NO_EVIDENCE. | Wajib: `query`; Opsional: `mode` (`hybrid`/`dense`/`bm25`), `top_k` (`1..10`), `document_id` | `ok`, `status` (`OK`/`OUT_OF_DOMAIN`/`NO_EVIDENCE`), `rejected`, `top_similarity`, `total_results`, `citations` (`document_id`, `document_name`, `document_title`, `page_number`, `chunk_id`, skor, `excerpt`). |

---

## D. Mekanisme Grounding, Validasi Sitasi, dan Mitigasi Near-OOD

1. **Retrieval & Hard OOD Gate (M3)**: `KnowledgeBaseRetriever.search()` menolak query dengan cosine similarity `< 0.80` sebagai `OUT_OF_DOMAIN` (`citations=[]`) dan `< 0.84` sebagai `NO_EVIDENCE` (`citations=[]`).
2. **Evidence Registry 3 Tahap (`VerifiedEvidenceStore` + `GroundingVerifier`)**:
   - **Staging (`parse_candidate`)**: Memeriksa kelengkapan `chunk_id`, `document_id`, `document_name`, `page_number >= 1`, dan `excerpt` serta menolak field rahasia tanpa langsung memasukkannya ke store.
   - **Pemeriksaan Kecukupan Substansi (`check_evidence_sufficiency`)**: Memisahkan kata inti pertanyaan dari stopwords & boilerplate regulasi (`permenkes`, `puskesmas`, `nomor`, `tahun`), memeriksa aspek kritis (`gaji`, `tunjangan`, `dosis`, `diagnosa`, `jadwal`, `tarif`, `sanksi`), dan mengukur cakupan konsep domain.
   - **Commit Selektif (`commit_verified_item`)**: Hanya bukti yang lolos struktur **dan** kecukupan substansi yang didaftarkan ke `VerifiedEvidenceStore` sesi aktif.
3. **Penanganan Near-OOD**: Pada kasus audit T03 (*"Berapa gaji dan tunjangan apoteker penanggung jawab di Puskesmas menurut Permenkes 74 Tahun 2016?"*), retriever mengembalikan `status="OK"` (`similarity=0.8745`), namun `check_evidence_sufficiency()` mendeteksi absennya substansi `gaji`/`tunjangan`, sehingga mengembalikan `INSUFFICIENT_EVIDENCE`, tidak mendaftarkan chunk tertolak ke `VerifiedEvidenceStore`, dan `agent_core.py` menegakkan **abstention**.
4. **Validasi Sitasi Akhir (`validate_citations`)**: Setiap sitasi yang diklaim dalam jawaban akhir diperiksa kesesuaian `chunk_id`, `document_id`, `document_name`, `page_number`, dan `session_id` terhadap `VerifiedEvidenceStore`. Sitasi palsu atau lintas sesi ditolak dengan `INVALID_CITATION`.

---

## E. Pemisahan Sumber Dokumen dan Data Simulasi

Sistem secara programatik membedakan tiga kategori sumber pada `GroundingVerifier.verify_mcp_tool_result()`:
1. **Knowledge Base M3 (`KNOWLEDGE_BASE`)**: Dokumen regulasi Permenkes/Kemenkes/WHO — wajib memiliki `document_id`, `document_name`, `page_number`, dan `chunk_id` terverifikasi.
2. **Operational Database (`OPERATIONAL_DATABASE` — `STATUS_SIMULATION_DATA`)**: Hasil `check_inventory_stock`, `get_shipment_status`, dan `create_distribution_order` berasal dari SQLite simulasi (`is_simulation = 1`) wilayah Toba dan selalu dilabeli `OPERATIONAL_SIMULATION_LABEL` (tanpa metadata dokumen fiktif).
3. **Algoritma M1/M2 (`ALGORITHM_COMPUTATION` — `STATUS_SIMULATION_DATA`)**: Hasil `optimize_delivery_route` dan `allocate_coldchain_fleet` berasal dari komputasi graf/CSP berbasis data simulasi proyek dan selalu dilabeli `ALGORITHM_SIMULATION_LABEL`.

---

## F. Cara Menjalankan Sistem

### 1. Lingkungan & Dependensi
Lingkungan virtual proyek berada di `D:\.smartcare_env\venv` dan cache model HuggingFace di `D:\.smartcare_env\hf_cache`. Untuk instalasi ulang dependensi proyek standar:
```powershell
uv sync
```

### 2. Konfigurasi `GEMINI_API_KEY`
Salin `.env.example` menjadi `.env` lokal (ter-ignore oleh `.gitignore`) atau set langsung di PowerShell sesi berjalan:
```powershell
$env:GEMINI_API_KEY = "<API_KEY_GEMINI_ANDA>"
$env:HF_HOME = "D:\.smartcare_env\hf_cache"
$env:HF_HUB_OFFLINE = "1"
```

### 3. Menjalankan CLI (`smartcare-agent` / modul `cli.py`)
```powershell
# Bantuan & opsi
D:\.smartcare_env\venv\Scripts\python.exe -m smartcare_logistics.cli --help

# Mode interaktif dengan tampilan AgentTrace
D:\.smartcare_env\venv\Scripts\python.exe -m smartcare_logistics.cli --show-trace

# Mode satu pertanyaan langsung (--query)
D:\.smartcare_env\venv\Scripts\python.exe -m smartcare_logistics.cli --model gemini-2.5-flash --max-iterations 8 --show-trace --query "Berapa suhu penyimpanan vaksin yang sensitif terhadap pembekuan?"
```
*(Jika script console `smartcare-agent` terpasang di venv aktif, dapat dijalankan langsung dengan perintah `smartcare-agent --show-trace`.)*

### 4. Contoh Format Output CLI & `AgentTrace`
```text
[Status: SUCCESS | Grounding: GROUNDED | Iterasi: 2]

Vaksin sensitif beku disimpan pada 2°C s.d. 8°C (DOC06, Hal. 112).

Sitasi Terverifikasi:
  1. [DOC06] DOC06_Modul_Pelatihan_Imunisasi.pdf — Hal. 112 (chunk: DOC06_P112_C001)

--- ReAct Agent Trace (Terverifikasi & Tanpa Private CoT) ---
Session ID       : <session_id>
Final Status     : SUCCESS
Termination      : FINAL_ANSWER
[1] Action=GROUNDING_CHECK | Tool=search_policy_knowledge_base | ObsStatus=OK | Grounding=GROUNDED
    Args       : {"query": "Berapa suhu penyimpanan vaksin yang sensitif terhadap pembekuan?"}
    Observasi  : RAG status=OK, results=1, top_sim=0.9, grounding=GROUNDED
    Sitasi IDs : DOC06_P112_C001
[2] Action=FINAL_ANSWER | ObsStatus=COMPLETED | Grounding=GROUNDED
    Observasi  : Menghasilkan respons akhir (SUCCESS, citations=1).
    Sitasi IDs : DOC06_P112_C001
```

### 5. Menjalankan Seluruh Regression Test
```powershell
$env:HF_HOME = "D:\.smartcare_env\hf_cache"
$env:HF_HUB_OFFLINE = "1"
D:\.smartcare_env\venv\Scripts\pytest.exe -c pyproject.toml tests/test_database.py tests/test_search.py tests/test_solver.py tests/test_knowledge_base.py tests/test_mcp_server.py tests/test_mcp_client.py tests/test_grounding.py tests/test_agent.py tests/test_cli.py -v
```

---

## G. Batasan Sistem Saat Ini

1. **Verifikasi kecukupan bukti deterministik**: `GroundingVerifier.check_evidence_sufficiency()` menggunakan pencocokan istilah inti, stem ringan, aspek wajib, dan kelompok sinonim domain terkurasi; hal ini konservatif terhadap near-OOD namun belum melakukan analisis entailment NLI penuh secara mandiri di luar Gemini.
2. **Pengujian otomatis memakai Replay Adapter offline**: Seluruh regression test `pytest` memverifikasi kontrak `google-genai`, `MCPToolBridge`, `FastMCP`, SQLite, dan M1–M3 secara deterministik tanpa koneksi internet; pemanggilan live ke `generativelanguage.googleapis.com` bergantung pada ketersediaan `GEMINI_API_KEY` valid saat runtime.
3. **Data operasional & bobot estimasi bersifat simulasi**: Data fasilitas, stok, kendaraan, dan transaksi pada SQLite merupakan **DATA SIMULASI** wilayah Toba (`is_simulation = 1`); estimasi bobot muatan di `create_distribution_order` memakai tabel konversi deterministik per unit/kategori karena skema `medical_inventory` belum memiliki kolom berat per SKU, dan `quantity_reserved` belum diaktifkan dalam siklus order.
4. **Lokasi venv & cache lokal**: Environment eksekusi proyek ditempatkan pada `D:\.smartcare_env\venv` dan cache model HuggingFace pada `D:\.smartcare_env\hf_cache`.
