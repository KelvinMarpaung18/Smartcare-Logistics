# Skenario Video Demo SmartCare Logistics T05 (Maksimal 3 Menit / 180 Detik)

**Konteks Domain**: Kabupaten Toba (depot simulasi **Pasar Balige** `S0`, 7 tujuan: **RSUD Porsea**, **RSU HKBP Balige**, **Puskesmas Tandang Buhit**, **Puskesmas Soposurung**, **Puskesmas Laguboti**, **Puskesmas Porsea**, **Puskesmas Parsoburan**; tanpa kantong darah).  
**Prasyarat sebelum merekam**: `.env` berisi `GEMINI_API_KEY` valid, cache model `intfloat/multilingual-e5-base` tersedia, lalu jalankan `uv run python app.py`.

---

## Ringkasan Timeline (Total 02:55 / 175 Detik)

| Waktu | Durasi | Segmen | Fokus Tampilan & Bukti |
|---|---:|---|---|
| **00:00–00:25** | 25 dtk | Pembukaan & Arsitektur | Kartu sambutan merah-putih Toba, 4 contoh kueri, *Transparency Inspector* (`MCP Active`, status embedding siap). |
| **00:25–01:05** | 40 dtk | Demo 1: Stok + Rute RS (M4 + M1) | Gemini live memilih `check_inventory_stock` + `optimize_delivery_route` ke **RSUD Porsea** (`S0 → S1`, `19.0 km`) + label `DATA SIMULASI`. |
| **01:05–01:40** | 35 dtk | Demo 2: Kebijakan Suhu + Multi-Turn CSP (M3 + M2) | Tanya suhu vaksin sensitif beku (`GROUNDED`, sitasi `DOC06`), lalu lanjut *multi-turn* alokasi armada Sesi 1 (`allocate_coldchain_fleet`). |
| **01:40–02:15** | 35 dtk | Demo 3: Penolakan Near-OOD & Accordion Mode Demo | Buka accordion **Mode Demo** → jalankan *Uji Near-OOD (Gaji)* atau *Sanksi PMK 19/2024* → `INSUFFICIENT_EVIDENCE` / `NO_EVIDENCE`, 0 sitasi bocor. |
| **02:15–02:55** | 40 dtk | Demo 4: Self-Correction & Konfirmasi Order `Setujui`/`Batal` | Pesan order DPT 10 vial dengan `VEH_A2` → `COLD_CHAIN_VIOLATION` → koreksi ke `VEH_A1` → tertahan oleh kartu konfirmasi **Setujui / Batal** → klik **Setujui** & verifikasi penutupan. |

---

## Naskah Langkah & Narasi Singkat

### 1. Pembukaan & Overview Antarmuka (00:00–00:25)
- **Aksi Layar**: Tampilkan `http://127.0.0.1:7860`. Sorot kartu sambutan **"Asisten Logistik Farmasi RS Kabupaten Toba"**, 4 kartu contoh pertanyaan, **Mode Demo** dalam kondisi tertutup, serta panel kanan (*MCP Tools Status*, *Grounded Sources*, *ReAct Reasoning Trace*).
- **Narasi**: *"Ini adalah SmartCare Logistics T05 untuk Kabupaten Toba dengan depot simulasi Pasar Balige dan 7 faskes tujuan. Antarmuka memadukan optimasi rute M1, CSP armada M2, RAG Kemenkes/WHO M3, dan ReAct Agent Gemini melalui FastMCP, lengkap dengan pengecekan model embedding saat startup."*

### 2. Operasional RS Utama: Stok Balige & Rute Optimal ke RSUD Porsea (00:25–01:05)
- **Aksi Layar**: Klik kartu contoh 1 (`"Berapa stok vaksin cold-chain di Pasar Balige dan rute terdekat ke RSUD Porsea?"`) → tekan **Kirim**. Tunjukkan streaming ReAct, chip `check_inventory_stock` & `optimize_delivery_route` menyala `OK`, panah rapi `→` (`S0 → S1`, `19.0 km`), dan banner `DATA SIMULASI`.
- **Narasi**: *"Gemini asli memilih dua MCP tool secara otonom: mengecek stok vaksin simulasi di Pasar Balige dan menghitung rute optimal ke RSUD Porsea sejauh 19 km. Seluruh hasil operasional otomatis diberi label DATA SIMULASI."*

### 3. Kebijakan Berbasis Dokumen + Multi-Turn Alokasi Armada CSP (01:05–01:40)
- **Aksi Layar**:
  1. Klik contoh 4 (`"Berapa suhu penyimpanan vaksin sensitif beku di Puskesmas?"`) → **Kirim**. Sorot status `GROUNDED` dan kartu sitasi `DOC06` beserta nomor halaman pada *Grounded Sources*.
  2. Ketik tindak lanjut *multi-turn*: `"Lanjutkan, alokasikan armada Sesi 1 untuk RSUD Porsea (2-8°C, 350 kg), RSU HKBP Balige (2-8°C, 300 kg), PKM Tandang Buhit (beku, 180 kg), dan PKM Laguboti (suhu ruang, 220 kg)."` → **Kirim**.
- **Narasi**: *"Untuk regulasi, jawaban terikat gerbang sitasi M3 ke dokumen resmi Kemenkes (`DOC06`). Pada dialog lanjutan, solver CSP M2 mengalokasikan 4 armada simulasi ke 4 fasilitas Sesi 1 tanpa bentrok suhu maupun kapasitas."*

### 4. Penolakan Out-of-Domain & Near-OOD (01:40–02:15)
- **Aksi Layar**: Buka accordion **Mode Demo** → klik **Uji Near-OOD (Gaji)** (atau ajukan pertanyaan sanksi pidana PMK 19/2024 di Puskesmas Soposurung) → **Kirim**. Sorot status `INSUFFICIENT_EVIDENCE` / `NO_EVIDENCE`, 0 sitasi, dan banner mitigasi halusinasi.
- **Narasi**: *"Pada pertanyaan near-OOD yang menyebut regulasi resmi atau faskes Toba seperti gaji apoteker atau sanksi pidana, substance gate M3 dan GroundingVerifier memblokir potongan teks tidak relevan dan memaksa agen melakukan abstention."*

### 5. Self-Correction & Konfirmasi Order `Setujui` / `Batal` (02:15–02:55)
- **Aksi Layar**: Dari accordion **Mode Demo**, klik **Uji Self-Correction** → **Kirim**.
  - Tunjukkan pada *ReAct Reasoning Trace*: percobaan awal `VEH_A2` ditolak (`COLD_CHAIN_VIOLATION`), lalu agen melakukan *self-correction* ke `VEH_A1` (`PENDING_CONFIRMATION`, `dry_run=True`).
  - Sorot kartu konfirmasi kuning yang muncul (**Setujui** / **Batal**) sebelum SQLite berubah.
  - Klik **Setujui** → tunjukkan pesan konfirmasi pesanan `SHP-WEB-005` sukses dibuat di SQLite simulasi.
- **Narasi**: *"Terakhir, saat agen mencoba membuat order dengan Ambulance_02 non-cold-chain, validasi menolak dan agen mengoreksi sendiri ke Ambulance_01. Sesuai penegakan kode, transaksi tetap ditahan sebagai dry-run sampai pengguna menekan Setujui. Sekian demo SmartCare Logistics T05."*
