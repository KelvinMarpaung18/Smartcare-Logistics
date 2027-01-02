# Laporan Teknis FastMCP Server — SmartCare Logistics (Tahap 2 Bagian C & D)

Dokumen ini mendokumentasikan implementasi **FastMCP Server** (`src/smartcare_logistics/mcp_server.py`) dan hasil pengujian **MCP Client** (`tests/test_mcp_server.py` serta `docs/t04/mcp_tool_evidence.json`) pada branch `feature/t04-foundation` sebagai kelanjutan dari Database Operasional SQLite (Bagian A & B).

> [!NOTE]
> Seluruh data operasional awal pada SQLite (`facilities`, `vehicles`, `medical_inventory`, `shipments`, `shipment_items`, `cold_chain_logs`) bertanda `is_simulation = 1` / `is_simulation_data: true` untuk keperluan akademik Tugas 04. Pada tabel `facilities`, metadata *provenance* (`entity_origin` dan `source_reference`) memisahkan identitas rujukan M1/M2 dari hub abstrak model, namun data transaksi, stok, armada, dan atribut operasionalnya tetap **DATA SIMULASI** dan belum terhubung ke sistem operasional rumah sakit maupun Dinas Kesehatan secara langsung.

---

## 1. Arsitektur FastMCP Server

FastMCP Server dibangun di `src/smartcare_logistics/mcp_server.py` menggunakan framework `FastMCP` v4.0.4 dengan nama terdaftar **`"SmartCare Logistics Enterprise MCP Server"`** (`mask_error_details=True`, `strict_input_validation=True`) melalui factory function `create_mcp_server(db_path=None, retriever=None, auto_seed=True)`.

```mermaid
flowchart TB
    Client["MCP Client (fastmcp.Client / PythonStdioTransport / LLM Host)"]
    MCP["FastMCP Server (SmartCare Logistics Enterprise MCP Server)\nmask_error_details=True | strict_input_validation=True"]

    subgraph Tools["6 Registered MCP Tools"]
        T1["check_inventory_stock"]
        T2["get_shipment_status"]
        T3["create_distribution_order\n(OrderItemInput strict schema)"]
        T4["optimize_delivery_route"]
        T5["allocate_coldchain_fleet"]
        T6["search_policy_knowledge_base"]
    end

    subgraph Core["Integrasi Modul Internal"]
        DB["OperationalDatabase (database.py)\nSQLite + FK + Transaksi Atomik"]
        M1["Milestone 1 (search.py)\nGRAPH, LOCATIONS, UCS & A*"]
        M2["Milestone 2 (solver.py)\nCSP + AC-3 + Backtracking (MRV/LCV/FC)"]
        M3["Milestone 3 (knowledge_base/)\nChromaDB + BM25 + RRF + Hard OOD Rejection"]
    end

    Client <-->|"MCP Protocol (JSON-RPC over stdio / in-memory)"| MCP
    MCP --> Tools
    T1 --> DB
    T2 --> DB
    T3 --> DB
    T3 --> M1
    T4 --> DB
    T4 --> M1
    T5 --> DB
    T5 --> M2
    T6 --> M3
```

Prinsip arsitektur utama:
- **Pemisahan tanggung jawab**: Server MCP menjadi layer protokol dan orkestrasi validasi tanpa menulis ulang algoritma pencarian rute M1, solver CSP M2, maupun pipeline RAG/OOD M3.
- **Validasi ketat & error masking**: Parameter terstruktur divalidasi oleh schema JSON / Pydantic (`strict_input_validation=True`), sedangkan pengecualian tak terduga dicatat di log server (`logger.exception`) dan dilempar sebagai `ToolError` generik tanpa interpolasi pesan exception mentah (`{exc}`), path lokal, ataupun traceback internal ke klien.
- **Lazy initialization M3**: `KnowledgeBaseRetriever` dimuat secara lazy saat `search_policy_knowledge_base` dipanggil, dengan `redirect_stdout` agar log pemuatan model tidak mencemari stream JSON-RPC `stdio`.

---

## 2. Diagram Alur Komunikasi MCP Client dan MCP Server

```mermaid
sequenceDiagram
    autonumber
    participant C as MCP Client (fastmcp.Client)
    participant T as Transport (stdio / In-Memory)
    participant S as FastMCP Server (mcp_server.py)
    participant D as OperationalDatabase (SQLite)
    participant E as Engine M1 / M2 / M3

    C->>T: initialize()
    T->>S: MCP initialize handshake
    S-->>C: ServerInfo & capabilities
    C->>S: list_tools()
    S-->>C: 6 tool definitions + JSON Input Schemas

    Note over C,E: Contoh 1: Pemanggilan Tool Transaksional (create_distribution_order)
    C->>S: call_tool("create_distribution_order", args)
    S->>S: Validasi Pydantic (OrderItemInput, extra="forbid", quantity > 0)
    S->>D: Cek fasilitas asal/tujuan, stok, cold-chain, kapasitas kendaraan
    S->>E: Hitung rute & jarak optimal via M1 A* Search
    S->>D: db.create_shipment(...) (Transaksi atomik + FK + commit/rollback)
    D-->>S: Hasil transaksi / ValueError terstruktur
    S-->>C: JSON terstruktur (ok, status, shipment, error_code)

    Note over C,E: Contoh 2: Pemanggilan Tool RAG (search_policy_knowledge_base)
    C->>S: call_tool("search_policy_knowledge_base", {query, mode, top_k})
    S->>E: retriever.search(query, mode=mode, top_k=top_k)
    alt OUT_OF_DOMAIN atau NO_EVIDENCE
        E-->>S: results=[], rejected=True
        S-->>C: ok=false, status=OUT_OF_DOMAIN/NO_EVIDENCE, citations=[]
    else OK
        E-->>S: Top-k chunks + metadata halaman & skor
        S-->>C: ok=true, status=OK, citations=[...]
    end
```

---

## 3. Daftar Keenam MCP Tools Beserta Fungsi dan Parameternya

| No | Nama Tool | Fungsi Utama | Parameter Wajib | Parameter Opsional |
|---|---|---|---|---|
| 1 | `check_inventory_stock` | Memeriksa ketersediaan stok medis pada fasilitas tertentu, termasuk reserved qty, batch, tanggal kedaluwarsa, dan syarat cold-chain. | *(tidak ada)* | `facility`, `item_query`, `category`, `cold_chain_only` |
| 2 | `get_shipment_status` | Mengambil status pengiriman lengkap beserta asal, tujuan, armada, rute, jarak, prioritas, biaya, item pengiriman, dan log cold-chain / excursion. | `shipment_id` | *(tidak ada)* |
| 3 | `create_distribution_order` | Membuat pesanan distribusi baru secara transaksional di SQLite, memvalidasi stok, kompatibilitas cold-chain & kapasitas muatan, serta menghitung rute via M1. | `origin_facility`, `destination_facility`, `items` (`List[OrderItemInput]`) | `vehicle_id`, `priority_level`, `notes`, `shipment_id` |
| 4 | `optimize_delivery_route` | Menghitung rute terpendek Wilayah Toba menggunakan algoritma UCS dan/atau A* dari Milestone 1 (mendukung resolusi kode fasilitas SQLite ke node graf M1). | `origin_node`, `destination_node` | `algorithm` |
| 5 | `allocate_coldchain_fleet` | Mengalokasikan armada kendaraan ke fasilitas tujuan menggunakan CSP Solver Milestone 2 (`AC-3` + `MRV` + `LCV` + `Forward Checking`). | `destination_facilities` | `cold_chain_required_facilities`, `deep_freeze_required_facilities`, `required_payload_kg`, `forbidden_assignments`, `only_available_vehicles`, `candidate_vehicles` |
| 6 | `search_policy_knowledge_base` | Mencari bukti kebijakan/regulasi pada Knowledge Base T03 menggunakan Hybrid/Dense/BM25 Retriever beserta hard OOD rejection dan sitasi sumber. | `query` | `mode`, `top_k`, `document_id` |

Catatan schema `OrderItemInput` pada `create_distribution_order`:
- Menggunakan Pydantic model ketat (`ConfigDict(extra="forbid")`), dengan field:
  - `item_id: str` (**wajib**, `min_length=1`) — ID unik item inventaris tepat seperti pada kolom `medical_inventory.item_id` (misal `'INV_VAC_DPT_01'`, bukan SKU/nama bebas).
  - `quantity: int` (**wajib**, `gt=0`) — bilangan bulat positif jumlah unit yang dikirim.
  - `estimated_unit_weight_kg: Optional[float]` (**opsional**, `gt=0.0`, default `None`) — override estimasi bobot per unit (kg) untuk validasi kapasitas kendaraan.

---

## 4. Penjelasan Integrasi SQLite, M1, M2, dan M3

1. **Integrasi SQLite (`OperationalDatabase` di `src/smartcare_logistics/database.py`)**
   - Tools `check_inventory_stock`, `get_shipment_status`, dan `create_distribution_order` mengakses instance `OperationalDatabase` yang sama melalui factory `create_mcp_server()`.
   - Seluruh query menggunakan parameterized queries yang sudah diimplementasikan pada `OperationalDatabase`, dengan penegakan `PRAGMA foreign_keys = ON` dan lookup fasilitas deterministik di `get_facility()`.
   - Tabel `facilities` (13 baris) dilengkapi kolom metadata *provenance* `entity_origin` dan `source_reference` (dengan migrasi idempoten pada DB skema lama) untuk memisahkan asal rujukan entitas secara eksplisit:
     - **10 fasilitas kesehatan rujukan (`M1_M2_REAL_REFERENCE`)**: mencakup 7 faskes Kabupaten Toba dari M2 Revisi (*BPS Kab. Toba Dalam Angka 2025*: `RSUD_Porsea`, `RSU_HKBP_Balige`, `Puskesmas_Tandang_Buhit`, `Puskesmas_Soposurung`, `Puskesmas_Laguboti`, `Puskesmas_Porsea`, `Puskesmas_Parsoburan`) serta 3 RSUD regional dari Graf M1 & Baseline M2 di luar Kabupaten Toba (`RSUD Tarutung`, `RSUD Dolok Sanggul`, `RSUD dr. Hadrianus Sinaga Pangururan`).
     - **3 entitas abstraksi model/graf (`M1_M2_MODEL_HUB`)**: `Balige Medical Logistics Hub (S0)`, `Transit Hub Siborong-Borong (S2)`, dan `Transit Hub Tele (S5)` yang berasal dari abstraksi titik distribusi/simpul transit pada M1 dan M2.
   - `create_distribution_order` memvalidasi `shipment_id` non-kosong/non-spasi, asal != tujuan, eksistensi seluruh item di fasilitas asal, kecukupan stok, ketersediaan armada, kecocokan syarat cold-chain/rentang suhu, dan estimasi bobot deterministik (`UNIT_WEIGHT_KG_BY_UNIT` / `UNIT_WEIGHT_KG_BY_CATEGORY` atau `estimated_unit_weight_kg`, bukan berat SKU aktual) terhadap `max_payload_kg` sebelum mengeksekusi transaksi atomik `db.create_shipment(...)`.
   - Implementasi transaksi saat ini langsung memotong `quantity_available` (dan mengembalikannya saat pengiriman dibatalkan atau shipment berstatus `PENDING` dihapus); kolom `quantity_reserved` tetap dipertahankan di skema untuk ekstensi reservasi bertahap.
2. **Integrasi Milestone 1 (`src/smartcare_logistics/search.py`)**
   - `optimize_delivery_route` memanggil langsung `GRAPH`, `LOCATIONS`, `uniform_cost_search`, `a_star_search`, `compute_admissible_heuristic`, dan `get_full_path_names`.
   - Kode fasilitas SQLite (misal `FAC_S0_BALIGE`) otomatis dipetakan ke `graph_node` (`S0`), dan mode `both` mengembalikan perbandingan biaya serta efisiensi jumlah node yang dieksplorasi UCS vs A*.
   - `create_distribution_order` juga menggunakan M1 `a_star_search` untuk mengisi rute rencana dan jarak pengiriman.
3. **Integrasi Milestone 2 (`src/smartcare_logistics/solver.py`)**
   - `allocate_coldchain_fleet` menormalisasi seluruh referensi fasilitas (`destination_facilities`, `cold_chain_required_facilities`, `deep_freeze_required_facilities`, `required_payload_kg`, `forbidden_assignments`) terhadap tabel `facilities` SQLite, memvalidasi armada di tabel `vehicles` tanpa membuat kendaraan dummy, menyaring status `AVAILABLE` saat `only_available_vehicles=True` (dan tetap mengecualikan `MAINTENANCE` di semua mode), lalu memanggil `create_medical_fleet_csp` dan `backtracking_search(..., use_mrv=True, use_lcv=True, use_fc=True)`.
   - Jika constraint tidak terpenuhi, solver mengembalikan status `UNSATISFIABLE` (`allocated: false`, `error_code: "NO_LEGAL_ALLOCATION"`) beserta statistik `ac3_arcs_processed`.
4. **Integrasi Milestone 3 (`src/smartcare_logistics/knowledge_base/`)**
   - `search_policy_knowledge_base` memanggil `KnowledgeBaseRetriever.search()` dengan indeks ChromaDB dan BM25 dari T03.
   - Status `OUT_OF_DOMAIN` dan `NO_EVIDENCE` dipertahankan sebagai penolakan deterministik (`ok: false`, `rejected: true`, `total_results: 0`, `citations: []`).
   - Hasil valid menyertakan metadata sitasi lengkap: `document_id`, `document_name`, `document_title`, `page_number`, `chunk_id`, `retrieval_score`, `dense_similarity`, `bm25_score`, dan `excerpt`.

---

## 5. Struktur File yang Dibuat atau Diubah

| File | Status | Peran |
|---|---|---|
| `src/smartcare_logistics/mcp_server.py` | Baru | Implementasi FastMCP Server, factory `create_mcp_server()`, 6 MCP tools, dan entrypoint `main()`. |
| `tests/test_mcp_server.py` | Baru | Suite pengujian async via `fastmcp.Client` (in-memory & `PythonStdioTransport` subprocess) untuk seluruh 6 tools, integrasi M1/M2/M3, integritas DB, dan error masking. |
| `docs/t04/mcp_tool_evidence.json` | Baru | Rekaman bukti aktual discovery `list_tools()` dan 17 pemanggilan tool via `fastmcp.Client`. |
| `docs/t04/README_MCP_SERVER.md` | Baru | Laporan teknis implementasi FastMCP Server dan hasil pengujian MCP Client. |
| `.gitignore` | Diubah | Menambahkan `data/*.db` agar database SQLite hasil runtime tidak ikut ter-commit ke Git. |

---

## 6. Cara Menjalankan MCP Server

Pada lingkungan proyek saat ini, virtual environment berada di `D:\.smartcare_env\venv` dan cache HuggingFace offline di `D:\.smartcare_env\hf_cache`.

### Menjalankan sebagai stdio MCP Server (PowerShell)
```powershell
$env:HF_HOME = "D:\.smartcare_env\hf_cache"
$env:HF_HUB_OFFLINE = "1"
$env:PYTHONPATH = "src"
D:\.smartcare_env\venv\Scripts\python.exe -m smartcare_logistics.mcp_server
```

### Menghubungkan lewat `fastmcp.Client` dengan `PythonStdioTransport`
```python
from fastmcp import Client
from fastmcp.client.transports import PythonStdioTransport

transport = PythonStdioTransport(
    script_path="src/smartcare_logistics/mcp_server.py",
    python_cmd=r"D:\.smartcare_env\venv\Scripts\python.exe",
    env={
        "PYTHONPATH": "src",
        "HF_HOME": r"D:\.smartcare_env\hf_cache",
        "HF_HUB_OFFLINE": "1",
    },
)
async with Client(transport) as client:
    tools = await client.list_tools()
```

---

## 7. Hasil Discovery Keenam Tools Melalui MCP Client

Berdasarkan bukti aktual di `docs/t04/mcp_tool_evidence.json`, `await client.list_tools()` mengembalikan tepat **6 tools**:

1. `check_inventory_stock`
   - `required`: `[]`
   - `properties`: `["facility", "item_query", "category", "cold_chain_only"]`
2. `get_shipment_status`
   - `required`: `["shipment_id"]`
   - `properties`: `["shipment_id"]`
3. `create_distribution_order`
   - `required`: `["origin_facility", "destination_facility", "items"]`
   - `properties`: `["origin_facility", "destination_facility", "items", "vehicle_id", "priority_level", "notes", "shipment_id"]`
4. `optimize_delivery_route`
   - `required`: `["origin_node", "destination_node"]`
   - `properties`: `["origin_node", "destination_node", "algorithm"]`
5. `allocate_coldchain_fleet`
   - `required`: `["destination_facilities"]`
   - `properties`: `["destination_facilities", "cold_chain_required_facilities", "deep_freeze_required_facilities", "required_payload_kg", "forbidden_assignments", "only_available_vehicles", "candidate_vehicles"]`
6. `search_policy_knowledge_base`
   - `required`: `["query"]`
   - `properties`: `["query", "mode", "top_k", "document_id"]`

---

## 8. Contoh Input dan Output Aktual Masing-Masing Tool

Seluruh contoh berikut diambil dari rekaman eksekusi nyata MCP Client pada `docs/t04/mcp_tool_evidence.json`:

### 1) `check_inventory_stock`
- **Berhasil**:
  - Input: `{"facility": "FAC_S0_BALIGE", "item_query": "Vaksin", "cold_chain_only": true}`
  - Output ringkas: `ok: true, status: "OK", is_simulation_data: true, total_items: 3` (`INV_VAC_CAMPAK_01` qty `240`, `INV_VAC_DPT_01` qty `320`, `INV_VAC_OPV_01` qty `180`).
- **Gagal**:
  - Input: `{"facility": "FAC_X"}`
  - Output ringkas: `ok: false, status: "NOT_FOUND", error_code: "FACILITY_NOT_FOUND", message: "Fasilitas 'FAC_X' tidak ditemukan."`.

### 2) `get_shipment_status`
- **Berhasil**:
  - Input: `{"shipment_id": "SHP-SIM-0002"}`
  - Output ringkas: `ok: true`, `shipment.shipment_status: "IN_TRANSIT"`, `shipment.priority_level: "EMERGENCY"`, asal `FAC_S0_BALIGE`, tujuan `FAC_S6_PANGURURAN`, armada `VEH_VA (ColdChain_Van_A (DeepFreezer))`, `planned_route: "S0 -> S7 -> S6"`, `total_distance_km: 105.0`, `total_cost_idr: 7798500.0`, `has_temp_excursion: true`, berisi 3 item dan 2 log cold-chain (`9.4°C` excursion & `-18.5°C` normal).
- **Gagal**:
  - Input: `{"shipment_id": "SHP-404"}`
  - Output ringkas: `ok: false, status: "NOT_FOUND", error_code: "SHIPMENT_NOT_FOUND"`.

### 3) `create_distribution_order`
- **Berhasil**:
  - Input: `{"origin_facility": "FAC_S0_BALIGE", "destination_facility": "FAC_S1_PORSEA", "vehicle_id": "VEH_A1", "priority_level": "URGENT", "shipment_id": "SHP-EVID-001", "items": [{"item_id": "INV_VAC_DPT_01", "quantity": 15}], "notes": "Bukti uji MCP Client"}`
  - Output ringkas: `ok: true, status: "OK", total_estimated_weight_kg: 1.2, vehicle_max_payload_kg: 450.0`, `shipment.status: "ASSIGNED"`, `shipment.planned_route: "S0 -> S1"`, `shipment.total_distance_km: 22.0`, `shipment.total_cost_idr: 1275000.0`.
  - *(Catatan perbedaan struktur key: `get_shipment_status` mengembalikan `shipment.shipment_status`, sedangkan `create_distribution_order` mengembalikan record langsung dari `db.get_shipment_status()` dengan key `shipment.status`.)*
- **Gagal**:
  - Kendaraan non-cold-chain (`VEH_A2`) untuk vaksin -> `ok: false, error_code: "COLD_CHAIN_VIOLATION"`.
  - Jumlah melebihi stok (`INV_BLD_O_01`, `quantity: 999`) -> `ok: false, error_code: "INSUFFICIENT_STOCK"`.
  - Tipe data salah (`quantity: "lima"`) -> `is_error: true`, validasi schema Pydantic `int_type`.

### 4) `optimize_delivery_route`
- **Berhasil**:
  - Input: `{"origin_node": "S0", "destination_node": "S6", "algorithm": "both"}`
  - Output ringkas: `ok: true`, `ucs: {path: ["S0","S7","S6"], total_distance_km: 105.0, nodes_explored: 8}`, `astar: {path: ["S0","S7","S6"], total_distance_km: 105.0, nodes_explored: 6}`, `comparison: {cost_identical: true, nodes_saved_by_astar: 2}`.
- **Gagal**:
  - Input node tidak valid (`"S99"`) -> `ok: false, error_code: "INVALID_NODE"`.

### 5) `allocate_coldchain_fleet`
- **Berhasil**:
  - Input: `{"destination_facilities": ["RSUD_Porsea", "RSU_HKBP_Balige", "S6_RSUD_Pangururan"], "cold_chain_required_facilities": ["RSUD_Porsea", "S6_RSUD_Pangururan"], "required_payload_kg": {"RSUD_Porsea": 600.0}}`
  - Output ringkas: `ok: true, allocated: true, only_available_vehicles: true`, `excluded_unavailable_vehicles: ["Ambulance_01 (ColdChain) (ASSIGNED)", "ColdChain_Van_A (DeepFreezer) (IN_TRANSIT)"]`, `normalized_facilities: {"RSUD_Porsea": "FAC_S1_PORSEA", ...}`, `assignments_map: {"RSUD_Porsea": "ColdChain_Van_B (StandardCold)", "RSU_HKBP_Balige": "Ambulance_02 (General)", "S6_RSUD_Pangururan": "Ambulance_03 (ColdChain)"}`, `solver_stats: {nodes_expanded: 4, backtracks: 0, ac3_arcs_processed: 8, execution_time_ms: 0.4291}`.
- **Gagal**:
  - Kendaraan tidak terdaftar (`candidate_vehicles: ["Armada_Fiktif_99"]`) -> `ok: false, status: "NOT_FOUND", error_code: "UNKNOWN_VEHICLE"`.
  - Kendaraan tidak tersedia (`candidate_vehicles: ["VEH_VA"]`, `only_available_vehicles: true`) -> `ok: false, status: "UNSATISFIABLE", error_code: "NO_AVAILABLE_VEHICLES"`, `excluded_unavailable_vehicles: ["ColdChain_Van_A (DeepFreezer) (IN_TRANSIT)"]`.
  - Input over-constrained (4 fasilitas dengan hanya 2 kandidat kendaraan) -> `ok: false, status: "UNSATISFIABLE", allocated: false, error_code: "NO_LEGAL_ALLOCATION", ac3_arcs_processed: 5`.

### 6) `search_policy_knowledge_base`
- **Berhasil**:
  - Input: `{"query": "Berapa standar suhu penyimpanan cold chain vaksin sensitif beku di Puskesmas dan cold box?", "mode": "hybrid", "top_k": 2}`
  - Output ringkas: `ok: true, status: "OK", top_similarity: 0.898476..., latency_ms: 708.99, total_results: 2` (`DOC07_P009_C001` Hal 9 `score=0.9935`, `DOC06_P112_C001` Hal 112 `score=0.9903`).
- **Gagal / Penolakan**:
  - Query OOD (`"Bagaimana resep bumbu memasak ikan mas arsik khas Balige Danau Toba?"`) -> `ok: false, status: "OUT_OF_DOMAIN", rejected: true, top_similarity: 0.7923, latency_ms: 185.16, total_results: 0, citations: []`.
  - Query tanpa bukti (`"Bagaimana standar penyimpanannya?"`) -> `ok: false, status: "NO_EVIDENCE", rejected: true, top_similarity: 0.8182, latency_ms: 107.56, total_results: 0, citations: []`.

---

## 9. Hasil Pengujian Berhasil dan Gagal

Suite pengujian `tests/test_mcp_server.py` memverifikasi 10 skenario end-to-end melalui `fastmcp.Client`:
1. `test_mcp_client_tool_discovery_and_schemas`: Memastikan 6 tools ditemukan berikut parameter wajib dan schema inputnya.
2. `test_mcp_check_inventory_stock_success_and_failures`: Kasus stok valid per fasilitas, isolasi fasilitas, serta fasilitas/item tidak ditemukan.
3. `test_mcp_get_shipment_status_success_and_failures`: Pengiriman ada beserta item/log cold-chain dan error `SHIPMENT_NOT_FOUND`.
4. `test_mcp_create_distribution_order_integrity_and_validations`: Pembuatan order valid, pengurangan stok, pembaruan status kendaraan, penolakan cold-chain/stok/input salah/`shipment_id` spasi, serta rollback atomik saat item kedua gagal.
5. `test_mcp_optimize_delivery_route_reuses_m1`: Kesesuaian keluaran UCS & A* terhadap implementasi M1 dan penolakan node tidak valid.
6. `test_mcp_allocate_coldchain_fleet_reuses_m2`: Solusi CSP valid untuk beban cold-chain/payload dan kegagalan `NO_LEGAL_ALLOCATION` saat over-constrained.
7. `test_mcp_allocate_coldchain_fleet_remediation_validations`: Penolakan kendaraan tidak dikenal (`UNKNOWN_VEHICLE`), penolakan kendaraan `IN_TRANSIT`/`MAINTENANCE` walau disebut di `candidate_vehicles`, normalisasi fasilitas lintas ID/kode/node, serta penolakan fasilitas invalid/duplikat/di luar tujuan.
8. `test_mcp_search_policy_knowledge_base_real_m3`: Pencarian real M3 untuk query relevan, penolakan keras `OUT_OF_DOMAIN` (`citations=[]`), dan `NO_EVIDENCE` (`citations=[]`).
9. `test_mcp_error_masking_on_unexpected_internal_failure`: Memastikan exception internal disamarkan tanpa pesan internal, path lokal, maupun traceback ke klien.
10. `test_mcp_real_stdio_subprocess_transport`: Pengujian koneksi subprocess nyata via `PythonStdioTransport`.

Hasil eksekusi terbaru seluruh regression test suite (`test_database.py`, `test_search.py`, `test_solver.py`, `test_knowledge_base.py`, `test_mcp_server.py`) dilaporkan pada ringkasan eksekusi akhir.

---

## 10. Hasil Pengujian Integritas Database

Pengujian integritas database melalui `tests/test_database.py` dan skenario transaksional `tests/test_mcp_server.py` memverifikasi:
- Pesanan baru via `create_distribution_order` tersimpan di tabel `shipments` dan `shipment_items`.
- Jumlah stok `medical_inventory.quantity_available` berkurang langsung sesuai kuantitas tiap item (kolom `quantity_reserved` dipertahankan bernilai `0` untuk ekstensi reservasi bertahap).
- Status kendaraan pada tabel `vehicles` diperbarui secara konsisten ketika armada ditugaskan.
- Kegagalan pada salah satu item (misal item kedua kekurangan stok) atau pelanggaran constraint memicu rollback penuh tanpa menyisakan baris shipment/item parsial ataupun perubahan stok sebagian.
- Constraint foreign key SQLite (`PRAGMA foreign_keys = ON`) tetap aktif dan data tetap persisten setelah koneksi ditutup dan dibuka kembali.

---

## 11. Daftar Kendala dan Keterbatasan yang Masih Ada

1. **Estimasi bobot deterministik (belum ada berat SKU aktual)**: Tabel `medical_inventory` belum memiliki kolom `weight_kg` per SKU, sehingga validasi kapasitas muatan di `mcp_server.py` memakai tabel estimasi deterministik berbasis unit/kategori (`UNIT_WEIGHT_KG_BY_UNIT` / `UNIT_WEIGHT_KG_BY_CATEGORY`) atau override `estimated_unit_weight_kg`, dan secara eksplisit melabeli outputnya sebagai `total_estimated_weight_kg` (bukan bobot aktual).
2. **Sumber Data Operasional Masih Simulasi & Keterbatasan Integrasi Eksternal**:
   - **Pemisahan Provenance Fasilitas**: Tabel `facilities` membedakan 10 fasilitas kesehatan beridentitas rujukan M1/M2 (`entity_origin = 'M1_M2_REAL_REFERENCE'`) dari 3 hub/titik transit abstrak model (`entity_origin = 'M1_M2_MODEL_HUB'`). Namun, atribut operasional seperti alamat simulasi maupun status `has_cold_storage` tetap bertanda `is_simulation = 1`.
   - **Data Operasional Tetap Simulasi**: Seluruh data awal kendaraan (`vehicles`, 5 baris), stok obat/vaksin/darah (`medical_inventory`, 9 baris), pengiriman (`shipments`, 3 baris), detail item (`shipment_items`, 5 baris), dan log suhu (`cold_chain_logs`, 3 baris) adalah **data simulasi** (`is_simulation = 1` / `is_simulation_data: true`), bukan catatan stok, armada, atau telemetri rumah sakit yang sebenarnya.
   - **Belum Terhubung ke Sistem Operasional Riil**: Database SQLite ini belum terintegrasi dengan sistem operasional rumah sakit (SIMRS), gudang farmasi, atau API/database Dinas Kesehatan secara langsung. Penambahan metadata *provenance* pada `facilities` bertujuan menjaga kejelasan asal data M1/M2 dan **tidak** mengubah status keterbatasan bahwa integrasi ke database atau API bisnis eksternal riil belum tersedia.
3. **Keterbatasan near-OOD pada layer retriever M3**: Pengujian `test_e2e_near_ood_above_threshold_demonstrates_false_acceptance_risk` membuktikan kueri near-OOD yang memuat istilah regulasi resmi (seperti gaji/tunjangan apoteker menurut Permenkes 74/2016) masih dapat melampaui ambang `0.84` dan berstatus `"OK"` di retriever. *(Catatan pembaruan: mekanisme Grounded Generation dan abstention eksplisit tersebut kini telah diimplementasikan pada Tahap 3 melalui `grounding.py` dan `agent_core.py`, serta didokumentasikan pada `docs/t04/README_T04_AGENT.md`.)*
4. **Runtime database default & lokasi environment**: Pemanggilan `mcp_server.py` membuat/menyemai DB simulasi lokal `data/smartcare_logistics.db` (ter-ignore di `.gitignore`), sementara virtual environment (`D:\.smartcare_env\venv`) dan cache HF (`D:\.smartcare_env\hf_cache`) ditempatkan di drive `D:\` karena keterbatasan ruang disk `C:\`.
5. **Status historis Tahap 3 (telah diimplementasikan pada sub-tahap berikutnya)**: Saat laporan awal Tahap 2 Bagian C & D disusun, komponen Tahap 3 belum dibangun. Pada kondisi proyek terkini, komponen Tahap 3 (`agent_config.py`, `mcp_client.py`, `grounding.py`, `agent_core.py`, dan `cli.py`) **telah diimplementasikan** dan diuji secara offline/terkendali (lihat `docs/t04/README_T04_AGENT.md`), sedangkan eksekusi *live* dengan Gemini API tetap bergantung pada ketersediaan akses model `gemini-2.5-flash` pada kredensial API aktif.
