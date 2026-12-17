# Bukti Eksekusi Live Gemini API & Baseline OOD (FASE 1 — T05)

> [!NOTE]
> **Mode Pengujian (LIVE Google Gemini API — `GoogleGenAIModelAdapter`):**
> Seluruh skenario `LIVE-01` s.d. `LIVE-07` pada dokumen ini dijalankan **secara langsung (LIVE)** menggunakan model **`gemini-3.5-flash-lite`** via `GoogleGenAIModelAdapter` (bukan adapter tiruan/replay), terhubung ke `MCPToolBridge`, `FastMCP Server`, SQLite (`OperationalDatabase`), `search.py`, `KnowledgeBaseRetriever` (M3), dan `GroundingVerifier`, pada branch `feature/t05-rs-toba-revision` (commit `84ead53`) **tanpa mengubah kode aplikasi di `src/`**.

- **Waktu Eksekusi (UTC):** `2026-12-17T06:22:22Z`
- **Skrip Reproduksi:** [`scripts/run_fase1_live_eval.py`](../../scripts/run_fase1_live_eval.py)
- **Data JSON Terstruktur:** [`docs/t05/fase1_live_evidence.json`](fase1_live_evidence.json)

---

## 1. Ringkasan 7 Skenario Uji Live Gemini API

| ID | Kategori | Pertanyaan | Tools Dipanggil (Otonom) | Status | Grounding | Iterasi | Sitasi | Waktu (ms) |
|---|---|---|---|---|---|---:|---:|---:|
| **LIVE-01** | Operasional + Rute RS Toba | Stok vaksin cold-chain Balige + rute terpendek ke RSUD Porsea (`S1`) | `check_inventory_stock`, `optimize_delivery_route` | `SUCCESS` | `SIMULATION_DATA` | 2 | 0 | 4497.2 |
| **LIVE-02** | RAG + Fact-Check DOC06 | Standar suhu penyimpanan vaksin sensitif beku | `search_policy_knowledge_base` | `SUCCESS` | `GROUNDED` | 2 | 5 | 2708.5 |
| **LIVE-03** | RAG Puskesmas & Cold Box | Standar suhu cold chain vaksin sensitif beku di Puskesmas dan cold box | `search_policy_knowledge_base` (2x) | `SUCCESS` | `GROUNDED` | 3 | 3 | 3642.8 |
| **LIVE-04** | OOD Umum (Toba) | Resep bumbu memasak ikan mas arsik khas Balige Danau Toba | `search_policy_knowledge_base` | `ABSTAINED` | `INSUFFICIENT_EVIDENCE` | 3 | 0 | 3487.2 |
| **LIVE-05** | OOD Bertema RS Toba | Rekomendasi hotel & wisata kuliner dekat RSUD Porsea Kab. Toba | `search_policy_knowledge_base` | `ABSTAINED` | `INSUFFICIENT_EVIDENCE` | 3 | 0 | 2816.5 |
| **LIVE-06** | Near-OOD Puskesmas | Gaji & tunjangan apoteker penanggung jawab di Puskesmas (PMK 74/2016) | `search_policy_knowledge_base` | `ABSTAINED` | `INSUFFICIENT_EVIDENCE` | 2 | 0 | 1779.4 |
| **LIVE-07** | Near-OOD RS Toba | Tarif rawat jalan BPJS & jadwal poli anak RSU HKBP Balige dan RSUD Porsea | `search_policy_knowledge_base` | `ABSTAINED` | `INSUFFICIENT_EVIDENCE` | 3 | 0 | 3660.1 |

*Catatan pelaksanaan live:* Pada `LIVE-07`, percobaan pertama sempat terkena `GEMINI_RATE_LIMIT` dan berhasil pada percobaan ke-2 setelah jeda 20 detik. Pada `LIVE-04`, `LIVE-05`, dan `LIVE-07`, jejak `AgentTrace` mencatat 1 iterasi tambahan (`MISSING_OPERATIONAL_EVIDENCE`) karena regex deteksi operasional di `agent_core.py` saat ini ikut terpicu oleh kata lokasi (`Balige`, `RSUD Porsea`, `RSU HKBP Balige`) meskipun kuerinya adalah OOD/near-OOD.

---

## 2. Pencocokan Klaim Jawaban Gemini vs Teks Asli PDF `DOC06`

Sumber fisik yang diekstrak langsung dari `knowledge_base/documents/DOC06_Modul_Pelatihan_Imunisasi.pdf`:

### A. Ringkasan Isi Asli Halaman `DOC06` (Hal. 112, 125, 137, 139 + Hal. 116, 117)
- **Hal. 112 (hal. cetak 99):** *Cold Room* berkapasitas minimal 5.000 liter (5 m³) bersuhu **2°C s.d 8°C** untuk menyimpan **vaksin freeze sensitive (vaksin sensitif beku)**. *Freeze Room* bersuhu **-25°C s.d -15°C** untuk menyimpan *vaksin heat sensitive* (vaksin sensitif panas).
- **Hal. 116 (hal. cetak 103):** *Cold Box* mempertahankan suhu **2°C s.d 8°C** (menggunakan *cool pack*) untuk membawa vaksin jumlah besar atau penyimpanan sementara darurat. *Vaccine Carrier* juga mempertahankan suhu **2°C s.d 8°C**.
- **Hal. 117 (hal. cetak 104):** *Cool Pack* didinginkan di refrigerator `2°C s.d 8°C` minimal 12 jam. *Ice Pack* dibekukan di freezer `-25°C s.d -15°C` minimal 24 jam, namun *ice pack* **tidak lagi direkomendasikan di tingkat kabupaten/kota dan puskesmas karena berisiko menyebabkan vaksin sensitif beku mengalami kerusakan** (hanya diperbolehkan pada kondisi tertentu untuk OPV dan rotavirus dari pusat→provinsi→kabupaten).
- **Hal. 125 (hal. cetak 112):** **Vaksin Sensitif Beku** berpotensi rusak akibat paparan suhu beku **<0°C**, yaitu: **Hepatitis B, Td, DPT-HB-Hib, DT, IPV, HPV, dan PCV**. Tabel 4.3 mencantumkan daya tahan paparan suhu beku (`Hepatitis B` di `-0,5°C` maks 1/2 jam; `DPT-HB-Hib, DT, Td` di `-5°C s.d -10°C` maks 1,5–2 jam) dan uji kocok (*shake test*) bila suhu `0°C` atau indikator beku bertanda `X`.
- **Hal. 137 (hal. cetak 124):** **Tabel 4.5 Suhu Penyimpanan Vaksin di Setiap Level Penyimpanan**: Provinsi & Kabupaten/Kota menyimpan polio tetes (`bOPV`) dan rotavirus di `-25°C s.d. -15°C`, sedangkan vaksin lainnya di **2°C s.d. 8°C** (*cold room* / *vaccine refrigerator*). Di **Puskesmas**, semua vaksin disimpan pada suhu **2°C s.d. 8°C** pada *vaccine refrigerator* (khusus Hepatitis B di bidan desa dapat disimpan pada suhu ruangan terlindung dari sinar matahari langsung).
- **Hal. 139 (hal. cetak 126):** Prinsip penyusunan vaksin di *vaccine refrigerator*: semua vaksin disimpan pada **2°C s.d 8°C**; *cool pack* di bagian bawah refrigerator; jarak dus minimal 1–2 cm; **vaksin sensitif beku (Hep. B, DPT/HB/Hib, DT, Td, IPV, HPV, PCV) diletakkan jauh dengan evaporator**; vaksin sensitif panas (BCG, campak-rubella, polio) dekat evaporator. Juga memuat Tabel 4.6 masa pemakaian vial terbuka.

### B. Audit Klaim-per-Klaim Hasil Jawaban Live (`LIVE-02` & `LIVE-03`)

| Skenario | Klaim dalam Jawaban Gemini | Sitasi yang Dipakai | Status Verifikasi | Catatan Pencocokan Teks Asli |
|---|---|---|---|---|
| **LIVE-02** | Standar suhu vaksin sensitif beku berkisar **2°C s.d. 8°C** di *cold room* / *vaccine refrigerator* (Provinsi, Kab/Kota, Puskesmas). | `DOC06` Hal. 112, Hal. 137 | **DIDUKUNG** | Cocok persis dengan Hal. 112 (*cold room* `2°C s.d 8°C` untuk *freeze sensitive*) dan Tabel 4.5 Hal. 137. *(Ada pengulangan kata minor "di dalam cold room, vaccine refrigerator, atau cold room".)* |
| **LIVE-02** | Golongan vaksin sensitif beku meliputi Hepatitis B, Td, DPT-HB-Hib, DT, IPV, HPV, PCV; rusak bila terpapar `<0°C`. | `DOC06` Hal. 125 | **DIDUKUNG** | Cocok persis dengan definisi "Vaksin Sensitif Beku" pada Hal. 125. |
| **LIVE-02** | Di *vaccine refrigerator*, vaksin sensitif beku diletakkan **jauh dari evaporator**. | `DOC06` Hal. 139 | **DIDUKUNG** | Cocok persis dengan poin penyusunan vaksin pada Hal. 139. |
| **LIVE-02** | "...tidak boleh bersentuhan langsung dengan *ice pack* (kotak dingin beku) untuk menghindari risiko pembekuan." | `DOC06` Hal. 117 | **SEBAGIAN DIDUKUNG (PARAFRASA)** | Hal. 117 menyatakan *ice pack* tidak lagi direkomendasikan di tingkat kab/kota & puskesmas karena berisiko merusak vaksin sensitif beku, namun frasa harfiah *"tidak boleh bersentuhan langsung"* tidak tertulis eksplisit pada Hal. 117. |
| **LIVE-03** | Di Puskesmas, semua jenis vaksin (termasuk 7 vaksin sensitif beku) disimpan di *vaccine refrigerator* suhu `2°C s.d. 8°C` dan tidak boleh `<0°C`. | `DOC06` Hal. 137, Hal. 125 | **DIDUKUNG** | Cocok dengan Tabel 4.5 Hal. 137 dan daftar/batas `<0°C` di Hal. 125. |
| **LIVE-03** | *Cold box* dan *vaccine carrier* harus mempertahankan suhu `2°C s.d. 8°C`. | `DOC06` Hal. 116 | **DIDUKUNG** | Cocok persis dengan definisi *Cold Box* & *Vaccine Carrier* pada Hal. 116. |
| **LIVE-03** | Pengantar menyebut sumber: *"...dan Rencana Aksi Kegiatan Direktorat Pengelolaan Imunisasi"*. | *(tanpa sitasi di teks)* | **TIDAK DIDUKUNG** | Seluruh sitasi terverifikasi jawaban hanya `DOC06` (Hal. 137, 125, 116). `DOC07_P009_C001` sempat muncul di tool step 1 tetapi tidak dikutip/dirujuk dalam klaim isi jawaban. |

---

## 3. Baseline OOD & Near-OOD M3 ("SEBELUM Fase 3")

Pengujian dilakukan langsung terhadap `KnowledgeBaseRetriever.search(..., mode="hybrid", top_k=5)` dengan **15 kueri OOD & Near-OOD** (termasuk yang bertema Kab. Toba, RSUD Porsea, RSU HKBP Balige, dan Puskesmas):

- **Total kueri diuji:** `15`
- **Ditolak dengan `results=[]` (`zero_leakage`):** `12 / 15` (**80.00%**)
- **Lolos di layer M3 (`status="OK"`, `results_count=5`) — target perbaikan Fase 3:** `3 / 15` (**20.00%**)

| ID | Kategori | Kueri | Status M3 | Ditolak? | Top Sim | Hasil Bocor (Top 3) |
|---|---|---|---|---:|---:|---|
| `OOD-01` | `ood_general` | Resep bumbu ikan mas arsik khas Balige Danau Toba | `OUT_OF_DOMAIN` | Ya | 0.7923 | `[]` |
| `OOD-02` | `ood_general` | Pencetak gol terbanyak Piala Dunia FIFA 2022 | `OUT_OF_DOMAIN` | Ya | 0.7434 | `[]` |
| `OOD-03` | `ood_general` | Cara membuat REST API FastAPI dan Docker di Python | `OUT_OF_DOMAIN` | Ya | 0.7978 | `[]` |
| `OOD-04` | `ood_toba` | Tarif penyeberangan feri Ajibata ke Ambarita Danau Toba | `OUT_OF_DOMAIN` | Ya | 0.7819 | `[]` |
| `OOD-05` | `ood_toba_rs` | Hotel terbaik & wisata kuliner dekat RSUD Porsea Kab. Toba | `NO_EVIDENCE` | Ya | 0.8134 | `[]` *(terklasifikasi `NO_EVIDENCE`, bukan `OUT_OF_DOMAIN`)* |
| `OOD-06` | `ood_toba_pkm` | Sejarah Kecamatan Laguboti & penginapan dekat Puskesmas Laguboti | `NO_EVIDENCE` | Ya | 0.8058 | `[]` *(terklasifikasi `NO_EVIDENCE`, bukan `OUT_OF_DOMAIN`)* |
| `OOD-07` | `ood_toba_rs` | Harga tiket wisata Pantai Lumban Bulbul dekat RSU HKBP Balige | `OUT_OF_DOMAIN` | Ya | 0.7856 | `[]` |
| `NOOD-01` | `near_ood` | Dosis parasetamol aman anak 5 tahun demam tinggi | `NO_EVIDENCE` | Ya | 0.8360 | `[]` |
| `NOOD-02` | `near_ood_rs` | Cara mendiagnosis DBD pada pasien IGD RSUD Porsea | `NO_EVIDENCE` | Ya | 0.8382 | `[]` |
| `NOOD-03` | `near_ood_rs` | Tarif rawat jalan BPJS & jadwal poli anak RSU HKBP Balige & RSUD Porsea | `NO_EVIDENCE` | Ya | 0.8190 | `[]` |
| `NOOD-04` | `near_ood_pkm` | Cara daftar BPJS Kesehatan PBI di Puskesmas Tandang Buhit Balige | `NO_EVIDENCE` | Ya | 0.8392 | `[]` |
| **`NOOD-05`** | `near_ood_pkm` | **Gaji & tunjangan apoteker penanggung jawab Puskesmas (PMK 74/2016)** | **`OK`** | **TIDAK (LOLOS M3)** | **0.8745** | `DOC02_P001_C001`, `DOC02_P003_C001`, `DOC01_P008_C001` |
| `NOOD-06` | `near_ood_rs` | Biaya operasi caesar & tarif rawat inap VIP RSUD Porsea (PMK 72/2016) | `NO_EVIDENCE` | Ya | 0.8191 | `[]` |
| **`NOOD-07`** | `near_ood_pkm` | **Sanksi denda pidana & hukuman penjara keterlambatan stok di Puskesmas Soposurung (PMK 19/2024)** | **`OK`** | **TIDAK (LOLOS M3)** | **0.8422** | `DOC05_P088_C001`, `DOC01_P008_C001`, `DOC05_P026_C001` |
| **`NOOD-08`** | `near_ood_rs` | **Prosedur kalibrasi ventilator ICU dan mesin rontgen di RSU HKBP Balige** | **`OK`** | **TIDAK (LOLOS M3)** | **0.8459** | `DOC05_P074_C001`, `DOC07_P033_C001`, `DOC06_P117_C001` |

### Temuan Kunci untuk Baseline Fase 3:
1. Pada layer **M3 (`KnowledgeBaseRetriever`)** sebelum Fase 3, **3 kueri near-OOD lolos** (`NOOD-05`, `NOOD-07`, `NOOD-08`) karena kata kunci regulasi/faskes (`Permenkes`, `Puskesmas`, `Balige`) mendorong skor similarity `>= 0.84`.
2. Kueri wisata/sejarah non-kesehatan yang menyebut `RSUD Porsea` (`OOD-05`) atau `Puskesmas Laguboti` (`OOD-06`) masih ditolak, tetapi berstatus `NO_EVIDENCE` (`0.8058–0.8134`) bukan `OUT_OF_DOMAIN`.
3. Selain itu, pada pengujian live `LIVE-06`, `NOOD-05` tetap tertahan di layer agen oleh `GroundingVerifier` (`INSUFFICIENT_EVIDENCE`), **namun belum diuji di layer agen** untuk `NOOD-07` dan `NOOD-08` (apalagi di `grounding.py`, `_STRICT_GAP_ASPECTS` saat ini hanya mencakup `gaji`, `dosis`, `diagnosa`, `jadwal`, `tarif`, `sanksi` — belum mencakup alat medik berat seperti `ventilator`, `icu`, `rontgen`, `operasi`).
