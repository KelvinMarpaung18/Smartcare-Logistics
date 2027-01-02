# SmartCare Logistics: Orkestrasi Distribusi Logistik Farmasi Rumah Sakit Wilayah Kabupaten Toba (M1–M5)

Sistem terpadu berbasis **State-Space Search (`UCS` & `A*`)**, **Constraint Satisfaction Problems (`CSP` dengan AC-3 & Backtracking MRV/LCV/FC)**, **Hybrid RAG Knowledge Base (`ChromaDB` + `BM25`)**, **Enterprise AI Agent Pipeline (`Gemini 3.5 Flash-Lite` + `ReAct Loop` + `FastMCP` + `Grounded Generation`)**, dan **Antarmuka Web Interaktif Gradio (`app.py`)** untuk optimasi rute, alokasi armada medis, dan orkestrasi logistik kesehatan di wilayah Toba.

---

## 👥 Anggota Kelompok & Pembagian Peran

* **Kelompok**: 06
* **Program Studi**: Sarjana Sistem Informasi, Institut Teknologi Del (T.A. 2026/2027)
* **Anggota Tim**:
  * **Kelvin Yohanes Putra Marpaung (12S24018)** - *AI Architect & Model Lead*
  * **Amelia Renata Lumbanbatu (12S24031)** - *Data & Knowledge Engineer*
  * **Nikah Suchia Panjaitan (12S24041)** - *QA, Evaluation & Ethics Lead*

---

## 📍 MILESTONE 1: STATE-SPACE SEARCH (UCS & A*)

### 📌 Problem Framing & Bisnis (Wilayah Kabupaten Toba)

* **Domain Bisnis**: Logistik Rantai Pasok Kesehatan Enterprise (*Time-Critical Medical Supply Chain Logistics*).
* **Profil Permasalahan**: Distribusi vaksin, obat-obatan esensial, dan BMHP dari titik acuan depot simulasi (**`S0 - Pasar Balige (Depot Simulasi)`**) menuju 7 fasilitas kesehatan tujuan di Kabupaten Toba *(skenario ini tidak memuat kantong darah)*.
* **Justifikasi Solusi AI**: *State-Space Search* (`UCS` & `A* Search`) memungkinkan kalkulasi rute distribusi terpendek secara terstruktur dan deterministik pada graf berbobot jarak.

### 🎯 Spesifikasi Formal PEAS

* **Performance Measure**: Minimasi total jarak perjalanan (km), keberhasilan mencapai *goal state*, optimalitas solusi (*minimum path cost*), dan efisiensi pencarian (jumlah *state* dieksplorasi).
* **Environment**: Jaringan rute distribusi medis di Kabupaten Toba (8 node, 13 edge dua arah berbobot jarak dalam km).
* **Actuators**: Pemilihan *state* tujuan berikutnya, penentuan jalur distribusi, dan penyajian rekomendasi rute.
* **Sensors**: Data lokasi (*state*), data konektivitas graf (*edges*), data bobot jarak (km), *initial state*, dan *goal state*.

### 🧮 Formulasi Ruang Keadaan Matematika (X, A, T, G, C)

* **State Space (X)** — 1 Depot Simulasi + 7 Fasilitas Kesehatan Kabupaten Toba:
  * `S0`: **S0 - Pasar Balige (Depot Simulasi)** *(Initial State / titik acuan simulasi)*
  * `S1`: **S1 - RSUD Porsea** *(Goal utama demo RS)*
  * `S2`: **S2 - RSU HKBP Balige**
  * `S3`: **S3 - Puskesmas Tandang Buhit**
  * `S4`: **S4 - Puskesmas Soposurung**
  * `S5`: **S5 - Puskesmas Laguboti**
  * `S6`: **S6 - Puskesmas Porsea**
  * `S7`: **S7 - Puskesmas Parsoburan**
* **Sumber Jarak (13 Edge Dua Arah)**: Google Maps, mode mobil, **17 Desember 2026** (dalam km; bobot edge terkecil `C_MIN = 1.10 km` pada `S2 ↔ S3`).

### 📊 Visualisasi Graf Ruang Keadaan

```mermaid
graph LR
    S0["S0 - Pasar Balige (Depot Simulasi)"] ---|19.0 km| S1(("S1 - RSUD Porsea"))
    S0 ---|2.7 km| S2["S2 - RSU HKBP Balige"]
    S0 ---|3.0 km| S3["S3 - Puskesmas Tandang Buhit"]
    S0 ---|5.0 km| S4["S4 - Puskesmas Soposurung"]
    S0 ---|7.7 km| S5["S5 - Puskesmas Laguboti"]
    S0 ---|45.0 km| S7["S7 - Puskesmas Parsoburan"]
    S2 ---|1.1 km| S3
    S2 ---|3.0 km| S4
    S5 ---|12.0 km| S1
    S5 ---|13.0 km| S6["S6 - Puskesmas Porsea"]
    S1 ---|1.9 km| S6
    S1 ---|43.0 km| S7
    S5 ---|38.0 km| S7
```

---

## 🧩 MILESTONE 2: CONSTRAINT SATISFACTION PROBLEMS (CSP)

### 📌 Problem Framing Sub-Masalah Bisnis Milestone 2
* **Kasus Keputusan Bisnis**: **Alokasi Armada Kendaraan Medis & Ambulans Logistik Cold-Chain** (*Medical Cold-Chain Vehicle & Fleet Assignment Problem*).
* **Latar Belakang Operasional**: Penugasan 4 armada ambulans dan van distribusi vaksin/obat esensial ke 7 fasilitas kesehatan Kabupaten Toba dibagi ke dalam 2 sesi pengiriman *(semua armada dan kebutuhan muatan bersifat asumsi simulasi; skenario tidak memuat kantong darah)*. Tidak boleh ada penugasan ganda pada sesi yang sama, dan armada disaring berdasarkan kompatibilitas suhu, kapasitas muatan (kg), serta ketersediaan.

### 📐 Pemodelan Matematis Formal Tiga Serangkai <X, D, C>

1. **Himpunan Variabel (X) — Dibagi Menjadi 2 Sesi Pengiriman (Asumsi Simulasi)**:

   * **Sesi Pengiriman 1 (Asumsi Simulasi — 4 Faskes Toba)**:
     `X_sesi1 = {RSUD_Porsea, RSU_HKBP_Balige, Puskesmas_Tandang_Buhit, Puskesmas_Laguboti}`
     * Kebutuhan (Asumsi Simulasi): `RSUD_Porsea` (2–8°C, 350 kg), `RSU_HKBP_Balige` (2–8°C, 300 kg), `Puskesmas_Tandang_Buhit` (OPV beku -25 s.d. -15°C, 180 kg), `Puskesmas_Laguboti` (suhu ruang, 220 kg).
   * **Sesi Pengiriman 2 (Asumsi Simulasi — 3 Faskes Toba)**:
     `X_sesi2 = {Puskesmas_Porsea, Puskesmas_Soposurung, Puskesmas_Parsoburan}`
     * Kebutuhan (Asumsi Simulasi): `Puskesmas_Porsea` (2–8°C, 180 kg), `Puskesmas_Soposurung` (2–8°C, 160 kg), `Puskesmas_Parsoburan` (suhu ruang, 240 kg).

2. **Himpunan Domain (D) — 4 Armada Simulasi pada Depot Pasar Balige (`FAC_S0_BALIGE`, status `AVAILABLE`)**:

   * `VEH_A1` — `Ambulance_01 (ColdChain)`: 2–8°C, maks. 450 kg *(Asumsi Simulasi)*
   * `VEH_A2` — `Ambulance_02 (General)`: 15–25°C, maks. 500 kg *(Asumsi Simulasi)*
   * `VEH_VA` — `ColdChain_Van_A (DeepFreezer)`: -25 s.d. -15°C, maks. 900 kg, khusus muatan beku *(Asumsi Simulasi)*
   * `VEH_VB` — `ColdChain_Van_B (StandardCold)`: 2–8°C, maks. 850 kg *(Asumsi Simulasi)*

3. **Himpunan Batasan (C)**:

   - **Unary Constraint (Arity 1 — Kompatibilitas Suhu & Kapasitas, Tanpa Larangan per Nama Fasilitas)**:

     * `Ambulance_02 (General)` tidak boleh membawa muatan *cold-chain* (2–8°C maupun beku).
     * `ColdChain_Van_A (DeepFreezer)` (-25 s.d. -15°C) hanya untuk muatan beku (bukan 2–8°C atau suhu ruang).
     * Kapasitas `max_payload_kg` kendaraan harus mencukupi kebutuhan muatan fasilitas tujuan.

   - **Binary Constraint (Arity 2)**:

     `vehicle(Xi) ≠ vehicle(Xj), untuk setiap i ≠ j`

     *(Setiap armada kendaraan hanya dapat dialokasikan ke satu fasilitas kesehatan dalam satu sesi pengiriman.)*

### 🛠️ Arsitektur Mesin Inferensi Batasan (*Constraint Solver*)

Modul Python [`solver.py`](src/smartcare_logistics/solver.py) mengimplementasikan:
1. **Arc Consistency 3 (AC-3)** (Mackworth, 1977): Melakukan pemangkasan nilai domain yang inkonsisten secara logis sebelum dan selama pencarian dengan prosedur `Revise(Xi, Xj)`.
2. **Backtracking Search**: Rekursi pencarian terstruktur yang diakselerasi oleh:
   * **MRV (Minimum Remaining Values)**: Memilih variabel berikutnya dengan sisa nilai domain paling sedikit (*Fail-First Principle*).
   * **LCV (Least Constraining Value)**: Memilih urutan nilai domain yang paling sedikit membatasi variabel tetangga (*Fail-Last Principle*).
   * **Forward Checking (FC)**: Melakukan propagasi langsung setiap kali variabel diberi nilai untuk mencegah eksplorasi cabang buntu.

---

## 📈 HASIL EKSPERIMEN & ANALISIS SENSITIVITAS

### 1. Hasil Pencarian Rute Milestone 1 (UCS vs A* — 7 Tujuan Kabupaten Toba)

Berdasarkan verifikasi pada [`docs/t05/heuristic_t05.md`](docs/t05/heuristic_t05.md) (`C_MIN = 1.10 km`, seluruh 56 pasangan `(n, goal)` memenuhi `h(n) <= h*(n)`, dan 0 pelanggaran ketidaksamaan segitiga):

| Goal | Tujuan | Jalur Optimal | Biaya Optimal (km) | `h(S0)` | Node Dieksplorasi (UCS) | Node Dieksplorasi (A*) | Admissible |
|---|---|---|---:|---:|---:|---:|:---:|
| `S1` | RSUD Porsea | `S0 → S1` | `19.0` | `1.1` | `6` | `6` | Ya |
| `S2` | RSU HKBP Balige | `S0 → S2` | `2.7` | `1.1` | `2` | `2` | Ya |
| `S3` | Puskesmas Tandang Buhit | `S0 → S3` | `3.0` | `1.1` | `3` | `2` | Ya |
| `S4` | Puskesmas Soposurung | `S0 → S4` | `5.0` | `1.1` | `4` | `3` | Ya |
| `S5` | Puskesmas Laguboti | `S0 → S5` | `7.7` | `1.1` | `5` | `5` | Ya |
| `S6` | Puskesmas Porsea | `S0 → S5 → S6` | `20.7` | `2.2` | `7` | `7` | Ya |
| `S7` | Puskesmas Parsoburan | `S0 → S7` | `45.0` | `1.1` | `8` | `8` | Ya |

### 2. Hasil Evaluasi & Analisis Sensitivitas CSP Milestone 2

Pengujian dilakukan secara terkontrol menggunakan urutan input yang sama untuk membandingkan 4 konfigurasi solver:
1. **Backtracking Dasar (BT Dasar)**: Pencarian backtracking murni tanpa heuristik (`use_mrv=False, use_lcv=False, use_fc=False`).
2. **Minimum Remaining Values (MRV)**: Akselerasi pemilihan variabel berdasarkan domain tersisa paling sedikit (`use_mrv=True`).
3. **MRV + Least Constraining Value (LCV)**: Pengurutan nilai domain dari yang paling sedikit membatasi tetangga (`use_mrv=True, use_lcv=True`).
4. **MRV + LCV + Forward Checking (FC)**: Pemangkasan domain tetangga secara langsung setiap penugasan dibuat (`use_mrv=True, use_lcv=True, use_fc=True`).

#### Definisi Metrik Evaluasi:
* **Status Solusi**: Menunjukkan apakah penugasan armada yang legal dan lengkap berhasil ditemukan (`SOLUSI VALID` atau `TANPA SOLUSI`).
* **Validitas Solusi**: Memverifikasi bahwa seluruh fasilitas memperoleh armada unik (All-Different) dan mematuhi batasan unary.
* **Node Ekspansi**: Jumlah pemanggilan fungsi rekursif `backtrack()` yang dieksplorasi (termasuk root dan state terminal).
* **Backtracks**: Frekuensi pembatalan penugasan nilai (`del assignment[var]`) akibat terdeteksinya cabang buntu atau kegagalan forward check.
* **Waktu Eksekusi (ms)**: Waktu komputasi riil CPU yang diukur presisi menggunakan `time.perf_counter()`.

#### Tabel Hasil Eksperimen Nyata (Hasil Eksekusi Lingkungan Uji):

| Skenario Pengujian | Konfigurasi Solver | Status Solusi | Validitas | Node Ekspansi | Backtracks | Waktu Eksekusi (ms) |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **Skala Kecil** (3 Faskes Toba, 4 Armada) | 1. BT Dasar | **SOLUSI VALID** | Ya | 4 node | 0 | ~0.10 ms |
| | 2. MRV | **SOLUSI VALID** | Ya | 4 node | 0 | ~0.09 ms |
| | 3. MRV + LCV | **SOLUSI VALID** | Ya | 4 node | 0 | ~0.10 ms |
| | 4. MRV + LCV + FC | **SOLUSI VALID** | Ya | 4 node | 0 | ~0.10 ms |
| **Kasus Utama** (4 Faskes Toba, 4 Armada, Unary) | 1. BT Dasar | **SOLUSI VALID** | Ya | 5 node | 0 | ~0.12 ms |
| | 2. MRV | **SOLUSI VALID** | Ya | 5 node | 0 | ~0.13 ms |
| | 3. MRV + LCV | **SOLUSI VALID** | Ya | 5 node | 0 | ~0.14 ms |
| | 4. MRV + LCV + FC | **SOLUSI VALID** | Ya | 5 node | 0 | ~0.15 ms |
| **Skala Besar** (7 Faskes Toba [2 RS & 5 Puskesmas], 8 Armada) | 1. BT Dasar | **SOLUSI VALID** | Ya | 8 node | 0 | ~0.41 ms |
| | 2. MRV | **SOLUSI VALID** | Ya | 8 node | 0 | ~0.49 ms |
| | 3. MRV + LCV | **SOLUSI VALID** | Ya | 8 node | 0 | ~0.57 ms |
| | 4. MRV + LCV + FC | **SOLUSI VALID** | Ya | 8 node | 0 | ~0.57 ms |
| **Kasus Terikat Ketat**<br>(4 Faskes Toba, 4 Armada, Multi-Unary) | 1. BT Dasar | **SOLUSI VALID** | Ya | 17 node | 12 | ~0.15 ms |
| | 2. MRV | **SOLUSI VALID** | Ya | **5 node** | **0** | ~0.13 ms |
| | 3. MRV + LCV | **SOLUSI VALID** | Ya | **5 node** | **0** | ~0.13 ms |
| | 4. MRV + LCV + FC | **SOLUSI VALID** | Ya | **5 node** | **0** | ~0.14 ms |
| **Kasus Ekstrem (Overconstrained)**<br>(4 Faskes Toba, 2 Armada - Defisit Armada) | 1. BT Dasar | **TANPA SOLUSI** | Ya (N/A) | 5 node | 4 | ~0.11 ms |
| | 2. MRV | **TANPA SOLUSI** | Ya (N/A) | 5 node | 4 | ~0.11 ms |
| | 3. MRV + LCV | **TANPA SOLUSI** | Ya (N/A) | 5 node | 4 | ~0.12 ms |
| | 4. MRV + LCV + FC | **TANPA SOLUSI** | Ya (N/A) | **3 node** | 4 | ~0.12 ms |

#### Analisis Hasil & Keterbatasan Model:
1. **Akselerasi Signifikan MRV pada Masalah Terikat Ketat**:
   Pada skenario *Kasus Terikat Ketat* (domain heterogen akibat pembatasan fasilitas), BT Dasar mengalami **12 kali backtrack** dan membutuhkan **17 node ekspansi** karena mencoba menugaskan variabel berdomain besar terlebih dahulu. Sebaliknya, konfigurasi berbasis MRV langsung menargetkan variabel dengan sisa opsi tersedikit (*Fail-First Principle*), memotong ekspansi menjadi hanya **5 node** dan **0 backtrack** (penghematan >70% node pencarian).
2. **Efektivitas Forward Checking (FC) pada Deteksi Dini Dead-End**:
   Pada skenario *Overconstrained* (4 fasilitas dengan hanya 2 armada), Forward Checking mendeteksi *domain wipeout* pada simpul ketiga dan memotong pohon pencarian lebih awal menjadi **3 node ekspansi** (dibandingkan 5 node pada BT Dasar dan MRV tanpa FC).
3. **Trade-off Overhead Komputasi Heuristik pada Masalah Longgar (*Underconstrained*)**:
   Pada masalah yang solusinya melimpah (seperti 7 fasilitas dengan 8 armada tanpa batasan ketat pada uji skala besar), penugasan pertama langsung berhasil pada seluruh konfigurasi (0 backtracks, 8 node). Dalam kondisi ini, penghitungan jumlah konflik tetangga oleh LCV dan evaluasi domain oleh FC menimbulkan biaya kalkulasi tambahan (*overhead*), sehingga waktu eksekusi sedikit meningkat. Ini mengonfirmasi prinsip AI bahwa heuristik tidak selalu mempercepat waktu eksekusi secara absolut pada masalah sederhana/longgar, melainkan menjadi proteksi krusial terhadap ledakan kombinatorial pada masalah yang padat batasan.
4. **Keterbatasan Model CSP Baseline**:
   Model saat ini memodelkan ketersediaan kendaraan secara statis per sesi alokasi diskrit. Variasi dinamis real-time (seperti durasi isi ulang daya baterai drone medis, estimasi waktu tempuh berbasis lalu lintas, atau rute pulang armada) belum dimodelkan secara temporal dalam domain variabel saat ini.

---

## 📚 MILESTONE 3: VECTOR KNOWLEDGE BASE & HYBRID SEARCH

### 📌 Problem Framing & Fondasi RAG Enterprise
Sebagai kelanjutan dari penentuan rute terpendek (Milestone 1) dan alokasi armada berorientasi batasan (Milestone 2), **Milestone 3** berfokus pada pembangunan **Enterprise Vector Knowledge Base** yang komprehensif, terstruktur, dan tervalidasi untuk mendukung operasional distribusi logistik kesehatan di Kabupaten Toba.

Basis pengetahuan ini dirancang untuk:
1. Menyediakan repositori regulasi resmi kefarmasian dan standar rantai dingin (*cold chain*) vaksin.
2. Memungkinkan pencarian semantik dan leksikal berbasis *Reciprocal Rank Fusion* (RRF) dengan latensi rendah (< 150 ms).
3. Mendeteksi dan menolak pertanyaan yang berada di luar cakupan domain (*Out-of-Domain Detection*).
4. Menjadi fondasi *retrieval* deterministik untuk integrasi *Retrieval-Augmented Generation* (RAG) pada Milestone 4.

---

### 📑 Korpus Dokumen Resmi (10 Dokumen PDF)

Korpus mencakup 10 dokumen PDF resmi Kementerian Kesehatan RI dan World Health Organization (WHO) yang disimpan pada direktori `knowledge_base/documents/`:

| ID | Nama File Dokumen | Keterangan & Judul Resmi | Penerbit & Tahun | Kategori Domain |
|---|---|---|---|---|
| **DOC01** | `DOC01_Permenkes_74_2016.pdf` | Standar Pelayanan Kefarmasian di Puskesmas | Kemenkes RI (2016) | Pharmaceutical Management |
| **DOC02** | `DOC02_Permenkes_26_2020.pdf` | Perubahan atas Permenkes 74 Tahun 2016 *(Amandemen)* | Kemenkes RI (2020) | Policy and Regulation |
| **DOC03** | `DOC03_Permenkes_72_2016.pdf` | Standar Pelayanan Kefarmasian di Rumah Sakit | Kemenkes RI (2016) | Pharmaceutical Management |
| **DOC04** | `DOC04_Permenkes_73_2016.pdf` | Standar Pelayanan Kefarmasian di Apotek | Kemenkes RI (2016) | Pharmaceutical Management |
| **DOC05** | `DOC05_Permenkes_19_2024.pdf` | Penyelenggaraan Pusat Kesehatan Masyarakat | Kemenkes RI (2024) | Healthcare Facility |
| **DOC06** | `DOC06_Modul_Pelatihan_Imunisasi.pdf` | Modul Pelatihan Pengelola Imunisasi *(Modul 4: Rantai Dingin, Hal 108–150)* | Kemenkes RI (2024) | Vaccine Management & Cold Chain |
| **DOC07** | `DOC07_RAK_Imunisasi_2025_2029.pdf` | Rencana Aksi Direktorat Imunisasi 2025–2029 *(Dokumen Kebijakan)* | Kemenkes RI (2024) | Policy and Regulation |
| **DOC08** | `DOC08_WHO_Good_Storage_Distribution.pdf` | Good Storage and Distribution Practices for Medical Products | WHO (2020) | Storage and Distribution |
| **DOC09** | `DOC09_WHO_Vaccine_Management_Handbook.pdf` | WHO Vaccine Management Handbook: Temperature Monitoring | WHO (2017) | Vaccine Management & Cold Chain |
| **DOC10** | `DOC10_WHO_Vaccine_Shipping_Guidelines.pdf` | Guidelines for the Packaging and Shipping of Vaccines | WHO (2020) | Medical Product Distribution |

**Integritas dan Aturan Khusus Korpus**:
* **DOC02** memiliki relasi eksplisit `related_documents: ["DOC01_Permenkes_74_2016.pdf"]` sebagai dokumen amandemen regulasi.
* **DOC07** diklasifikasikan sebagai dokumen perencanaan kebijakan (*Policy and Regulation*), bukan SOP teknis lapangan.
* **DOC06** diproses secara fokus pada **Modul 4 (Pengelolaan Rantai Dingin Vaksin)** yang terdapat pada rentang halaman PDF fisik 108–150.

---

### 🔬 Preprocessing Teks & Ekstraksi Terstruktur
* **Ekstraksi Per Halaman**: Menggunakan PyMuPDF (`fitz`) untuk mempertahankan nomor halaman fisik dokumen asli dan struktur hierarkis pasal/ayat.
* **Pembersihan Teks Terstruktur**:
  * Menggabungkan kata terputus akibat tanda hubung di akhir baris (*hyphenation fix*).
  * Mengeliminasi *isolated page numbers* dan *broken line breaks*.
  * Menstandardisasi dan memproteksi rentang suhu kritis *cold chain* (misalnya `2°C s/d 8°C`, `2°C - 8°C`, dan `-20°C`).
  * Mempertahankan tabel substantif, nomor pasal, klausul regulasi, dan terminologi kefarmasian.

---

### 📐 Eksperimen Word-Aware Recursive Chunking

Pemotongan teks dilakukan secara hierarkis (Batas Dokumen -> Bab/Pasal -> Paragraf -> Kalimat -> Kata). Evaluasi empiris dilakukan terhadap 3 variasi konfigurasi:

| Konfigurasi | Ukuran Kata (Size) | Overlap Kata | Total Chunks | Rata-rata Token | Max Token | Truncated Chunks (> 512 Token) |
|---|---|---|---|---|---|---|
| **Config A** | 200 kata | 30 kata | 1025 | 230.6 | 575 | 7 chunk (0.68%) |
| **Config B (Optimal)** | **300 kata** | **50 kata** | **747** | **305.5** | **841** | **18 chunk (2.41%)** |
| **Config C** | 400 kata | 75 kata | 639 | 347.9 | 1041 | 113 chunk (17.68%) |

**Justifikasi Keputusan**:
* **Config C (400/75)** memicu 113 chunk (17.68%) yang melebihi batas 512 token model E5, sehingga berisiko tinggi mengalami *silent truncation* (kehilangan klausa hukum penting).
* **Config A (200/30)** menghasilkan chunk yang terlalu terfragmentasi (1025 chunks) dan meningkatkan redundansi penyimpanan.
* **Config B (300 kata, overlap 50 kata)** dipilih sebagai konfigurasi optimal karena mempertahankan konteks regulasi secara utuh dengan rata-rata 305.5 token yang berada aman dalam batas kapasitas model.

---

### 🧠 Dense Vector Embeddings & Persistent ChromaDB

* **Model Embedding**: `intfloat/multilingual-e5-base` (768 dimensi, multi-bahasa, berbasis transformer RoBERTa).
* **Prefix Wajib**: Sesuai arsitektur model E5, seluruh teks korpus diinjeksi dengan prefix `passage: `, sedangkan kueri pencarian menggunakan prefix `query: `.
* **Penyimpanan Vektor**: Menggunakan persistent ChromaDB pada direktori `knowledge_base/chroma_db/` dengan nama koleksi `smartcare_knowledge_base`.
* **Metrik Ruang Vektor**: Cosine Distance ($Similarity = 1 - Distance$).
* **Idempotensi**: Proses injeksi menggunakan `upsert` berbasis ID chunk deterministik (`{DOC_ID}_P{PAGE}_C{INDEX}`).

---

### 🔀 Hybrid Search: Reciprocal Rank Fusion (RRF)

Pencarian hibrida menggabungkan pemahaman semantik dari Dense Vector Retrieval dan pencocokan kata kunci eksak regulasi dari BM25 Lexical Retrieval (`rank-bm25`).

Formula Reciprocal Rank Fusion:
$$\text{RRF\_Score}(d) = w_{\text{dense}} \cdot \frac{1}{k + \text{Rank}_{\text{dense}}(d)} + w_{\text{bm25}} \cdot \frac{1}{k + \text{Rank}_{\text{bm25}}(d)}$$

Parameter konfigurasi:
* Konstanta $k = 60$
* Bobot Dense ($w_{\text{dense}}$) = $0.6$
* Bobot BM25 ($w_{\text{bm25}}$) = $0.4$

---

### 📊 Hasil Benchmark Empiris (33 Business & Robustness Queries — Sebelum vs Sesudah Fase 3)

Evaluasi diperluas menjadi **33 kueri** pada [`benchmark.py`](src/smartcare_logistics/knowledge_base/benchmark.py) (`5 original`, `8 synonym`, `3 paraphrase`, `3 ambiguous`, `6 ood_general`, dan `8 near_ood`, termasuk 3 kueri *near-OOD* temuan uji *live* Fase 1: gaji apoteker PMK 74/2016, sanksi pidana/denda PMK 19/2024, dan kalibrasi ventilator ICU/rontgen RSU HKBP Balige).

#### Perbandingan Sebelum vs Sesudah Gerbang Substansi Fase 3 (`enable_substance_gate`):

| Tahap Evaluasi | Metode | Mean P@5 | Mean R@5 | Mean MRR | OOD Rej (%) | All Safe Rej (%) | Status Acc (%) | Zero Leakage |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| **Sebelum Fase 3** *(tanpa substance gate M3)* | **HYBRID RRF** | `0.9375` | `0.5740` | `0.9688` | `78.6%` | `82.3%` | `90.9%` | **False** *(3 near-OOD bocor)* |
| **Sesudah Fase 3** *(dengan substance gate M3)* | **DENSE** | `0.8500` | `0.5531` | `0.9688` | `100.0%` | `100.0%` | `100.0%` | **True** |
| **Sesudah Fase 3** *(dengan substance gate M3)* | **BM25** | `0.7625` | `0.5615` | `0.8229` | `100.0%` | `100.0%` | `100.0%` | **True** |
| **Sesudah Fase 3** *(dengan substance gate M3)* | **HYBRID RRF** | **`0.9375`** | **`0.5740`** | **`0.9688`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **True** *(0 bocor)* |

**Ketahanan terhadap Kueri Out-of-Domain (OOD) & Near-OOD**:
Ambang batas kemiripan kosinus tetap dipertahankan pada `OOD_SIMILARITY_THRESHOLD = 0.80` dan `EVIDENCE_SIMILARITY_THRESHOLD = 0.84`. Kueri OOD umum (`sim < 0.80`) ditolak sebagai `OUT_OF_DOMAIN`, sedangkan kueri *near-OOD* yang tetap menembus ambang `>= 0.84` karena menyebut nama regulasi atau fasilitas Kab. Toba disaring oleh gerbang kecukupan substansi & aspek gap (`check_evidence_sufficiency`), menghasilkan **`100.0%` Safe Rejection** dan **`Zero Leakage = True`** pada 33 kueri tanpa menurunkan kualitas kueri sinonim (`Mean P@5 = 0.9500`, `Mean MRR = 1.0000` untuk 8 kueri sinonim).

---

## 🤖 MILESTONE 4 (T04): ENTERPRISE AI AGENT PIPELINE (LLM + RAG + FASTMCP)

### 🎯 Tujuan Milestone 4
Milestone 4 menghubungkan komponen AI terpisah dari M1 (`search.py`), M2 (`solver.py`), dan M3 (`knowledge_base/`) ke dalam satu **Enterprise AI Agent Pipeline** yang terintegrasi. Agen menggunakan **Google Gemini API** (default: **`gemini-3.5-flash-lite`**, pengganti resmi Google untuk `gemini-2.5-flash` yang mengembalikan `404 NOT_FOUND` bagi pengguna baru; tetap dapat diubah melalui `SMARTCARE_GEMINI_MODEL` atau `--model`) melalui SDK resmi `google-genai`, menalar secara otonom melalui **ReAct Agent Loop**, mengakses fungsi bisnis dan basis data melalui **FastMCP**, serta memverifikasi fakta dan sitasi dokumen menggunakan **Grounded Generation**.

### 🏗️ Arsitektur Sistem 5-Lapis (Proyek Akhir)
Secara keseluruhan, proyek akhir menerapkan arsitektur **5 lapis terintegrasi** untuk menghubungkan data, RAG, agen ReAct, antarmuka, dan pengamanan (lihat diagram M4 pada [`docs/t04/figures/figure_2_1_architecture.png`](docs/t04/figures/figure_2_1_architecture.png)):
1. **Lapisan 1 — Data & Document Layer**: Basis data SQLite [`database.py`](src/smartcare_logistics/database.py) (6 tabel simulasi ber-FK, `is_simulation = 1`, metadata *provenance* pada `facilities`, lihat ERD [`docs/erd_smartcare_logistics.png`](docs/erd_smartcare_logistics.png)), korpus 10 PDF M3, serta pra-pemrosesan gambar & ekstraksi OCR OpenCV + Tesseract (`ind+eng`) pada [`ocr_extractor.py`](src/smartcare_logistics/knowledge_base/ocr_extractor.py) untuk halaman PDF terindeks (`DOC06`) maupun foto/scan formulir permintaan (`preprocess_form_image`, `extract_form_ocr_from_file`, contoh formulir simulasi [`data/sample_forms/formulir_permintaan_simulasi.png`](data/sample_forms/formulir_permintaan_simulasi.png)).
2. **Lapisan 2 — Knowledge & RAG Layer**: Pipeline Knowledge Base M3 (`knowledge_base/`) yang menghasilkan **760 chunks** terindeks menggunakan *word-aware recursive chunking* (`Config B`: 300 kata / overlap 50), *dense embedding* `intfloat/multilingual-e5-base` (768-D), vector store persisten `ChromaDB`, indeks leksikal `BM25Okapi`, dan `Hybrid RRF` (`0.6 Dense + 0.4 BM25`).
3. **Lapisan 3 — Agent & Tool Layer**: `SmartCareReActAgent.run()` ([`agent_core.py`](src/smartcare_logistics/agent_core.py)) bersama Google Gemini API (`DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"`, `AutomaticFunctionCallingConfig(disable=True)`, `ThinkingConfig(include_thoughts=False)`) menjalankan siklus manual *Thought → Action → Observation* (maks. 8 iterasi). `MCPToolBridge` ([`mcp_client.py`](src/smartcare_logistics/mcp_client.py)) menormalkan skema tool dan terhubung ke `FastMCP Server` ([`mcp_server.py`](src/smartcare_logistics/mcp_server.py), `strict_input_validation=True`, `mask_error_details=True`) melalui transport `in-memory` atau `PythonStdioTransport`.
4. **Lapisan 4 — Interface Layer**: Entrypoint CLI `smartcare-agent` ([`cli.py`](src/smartcare_logistics/cli.py)) dan Dashboard Web Interaktif **Gradio 6** ([`app.py`](app.py), [`web_ui.py`](src/smartcare_logistics/web_ui.py)) dengan *live token streaming*, sesi multi-turn `gr.State`, kartu konfirmasi *Human-in-the-Loop* (**Setujui**/**Batal**), sakelar **Mode Read-Only**, serta panel unggah/pratinjau OCR formulir permintaan.
5. **Lapisan 5 — Observability & Guardrails Layer**:
   * **Grounding & Citation Gate (`grounding.py`)**: `GroundingVerifier` (3 tahap verifikasi RAG) & `VerifiedEvidenceStore` terisolasi per sesi, serta `validate_citations()`.
   * **Guardrails Prompt Injection (`agent_core.py`, `web_ui.py`)**: Pembungkusan input pengguna lewat `wrap_user_input()` (`<<<USER_INPUT>>>` ... `<<<END_USER_INPUT>>>`), `detect_prompt_injection()`, dan pembungkusan hasil OCR formulir sebagai data tidak tepercaya di dalam `<<<OCR_FORM_DATA>>>` ... `<<<END_OCR_FORM_DATA>>>`.
   * **Observability & LLM-as-a-Judge (`observability.py`, `llm_judge.py`)**: Pencatatan telemetri latensi per komponen, pemakaian token, dan trace ter-sanitasi (`UsageMetrics`, `SessionTelemetryTracker`, `StructuredTraceLogger` ke `logs/trace.jsonl`), serta evaluator otomatis `GeminiLLMJudge` (`GoogleGenAIJudgeAdapter`).

### 🛠️ Enam MCP Tools (`mcp_server.py`)
1. `check_inventory_stock`: Memeriksa stok vaksin, obat esensial, BMHP, dan syarat suhu per fasilitas pada SQLite simulasi *(skenario tidak memuat kantong darah)*. Apabila pencarian pada fasilitas tertentu (mis. RSU HKBP Balige) mengembalikan `ITEM_NOT_FOUND` lalu agen melakukan *fallback* pencarian umum, jawaban wajib menyatakan ketiadaan stok di fasilitas tersebut dan melabeli lokasi stok lain secara jelas.
2. `get_shipment_status`: Mengambil status pengiriman, rute terencana, item muatan, dan log sensor suhu beserta status ekskursi.
3. `create_distribution_order`: Membuat pesanan distribusi baru secara transaksional di SQLite (validasi `OrderItemInput` ketat, stok, estimasi bobot, dan rute M1 `A*`). Pesanan berisi item cold-chain wajib memilih armada berpendingin yang kompatibel (`COLD_CHAIN_VEHICLE_REQUIRED` jika `vehicle_id` kosong; `COLD_CHAIN_VIOLATION` jika suhu/tipe armada tidak sesuai). Mendukung mode `dry_run=True` untuk pra-validasi; pada Web UI penulisan ke SQLite ditegakkan di kode hanya setelah pengguna menekan tombol **Setujui** (atau dibatalkan lewat **Batal**).
4. `optimize_delivery_route`: Menghitung rute terpendek graf wilayah Toba `S0`–`S7` menggunakan `UCS` / `A*` Milestone 1.
5. `allocate_coldchain_fleet`: Mengalokasikan armada menggunakan CSP Solver Milestone 2 (`AC-3` + `MRV`/`LCV`/`FC`) yang divalidasi terhadap ketersediaan armada dan normalisasi fasilitas di SQLite.
6. `search_policy_knowledge_base`: Mencari bukti kebijakan dan regulasi pada Knowledge Base Milestone 3 (lazy-loaded via `_get_retriever()`, Hybrid RRF `0.6 Dense + 0.4 BM25`, serta Hard OOD Gate).

### 🛡️ Grounded Generation & Mitigasi Halusinasi (`grounding.py`)
`GroundingVerifier` dan `VerifiedEvidenceStore` menjaga integritas jawaban melalui:
* **Verifikasi 3 Tahap RAG**: Staging (`parse_candidate`) → pemeriksaan kecukupan substansi (`check_evidence_sufficiency`, menolak kasus *near-OOD* seperti gaji apoteker dengan `INSUFFICIENT_EVIDENCE` sebelum disimpan ke store) → commit selektif per `session_id`.
* **Citation Gate**: `validate_citations()` memastikan setiap klaim `[CIT:...]` atau rujukan `DOCxx, Hal. yy` cocok dengan bukti terverifikasi pada sesi aktif; pada mode streaming web, event `token_reset` mengganti aliran token bila terdeteksi sitasi palsu.
* **Pemisahan Sumber & Label Simulasi**: Output dari SQLite dan algoritma M1/M2 secara otomatis dilabeli `DATA SIMULASI`, sedangkan bukti kebijakan harus berasal dari `KNOWLEDGE_BASE`.

### ▶️ Dokumentasi Teknis & Menjalankan Aplikasi T04
Dokumentasi lengkap desain, kontrak tool, dan bukti pengujian Milestone 4 tersedia pada:
* **Panduan Agen & CLI**: [`docs/t04/README_T04_AGENT.md`](docs/t04/README_T04_AGENT.md)
* **Panduan MCP Server & SQLite**: [`docs/t04/README_MCP_SERVER.md`](docs/t04/README_MCP_SERVER.md)
* **Bukti 17 Skenario MCP Client**: [`docs/t04/mcp_tool_evidence.json`](docs/t04/mcp_tool_evidence.json)
* **Bukti 6 Skenario AgentTrace**: [`docs/t04/AGENT_TRACE_EVIDENCE.md`](docs/t04/AGENT_TRACE_EVIDENCE.md) & [`docs/t04/agent_trace_evidence.json`](docs/t04/agent_trace_evidence.json)
* **Diagram Arsitektur & Alur**: [`figure_2_1_architecture.png`](docs/t04/figures/figure_2_1_architecture.png), [`figure_2_2_mcp_sequence.png`](docs/t04/figures/figure_2_2_mcp_sequence.png), [`figure_3_1_react_agent_flow.png`](docs/t04/figures/figure_3_1_react_agent_flow.png), [`figure_5_1_grounding_pipeline.png`](docs/t04/figures/figure_5_1_grounding_pipeline.png)

Seluruh dependensi proyek (M1–M4) dikelola secara standar melalui Astral `uv` di `.venv` lokal proyek, dan model embedding lokal dapat memanfaatkan cache pada `knowledge_base/model_cache/` secara otomatis:

```powershell
# 1. Sinkronkan dependensi & buat .venv lokal
uv sync

# 2. Konfigurasi API Key Gemini (atau salin .env.example menjadi .env)
$env:GEMINI_API_KEY = "<API_KEY_GEMINI_ANDA>"

# 3. Menjalankan MCP Server (mode stdio)
uv run python -m smartcare_logistics.mcp_server

# 4. Menjalankan CLI ReAct Agent (interaktif atau --query)
uv run smartcare-agent --show-trace
uv run smartcare-agent --show-trace --query "Berapa standar suhu penyimpanan vaksin sensitif beku?"

# 5. Menjalankan evaluasi live 6 skenario end-to-end ke Gemini API
uv run python -m smartcare_logistics.run_live_evaluation

# 6. Menjalankan seluruh regression test suite M1–M5
$env:HF_HUB_OFFLINE="1"; uv run pytest -c pyproject.toml -v
```

### ⚠️ Batasan Implementasi T04
* **Status Data Simulasi**: Keenam tabel SQLite bertanda `is_simulation = 1`. Kolom *provenance* pada `facilities` memisahkan 7 fasilitas kesehatan tujuan Kabupaten Toba (`M1_M2_REAL_REFERENCE`) dari 1 depot simulasi Pasar Balige (`M1_M2_MODEL_HUB`), tetapi seluruh data stok, armada, pengiriman, dan log suhu tetap **DATA SIMULASI** dan belum terhubung ke SIMRS, ERP, atau API Dinas Kesehatan eksternal.
* **Migrasi Model & Verifikasi Live Gemini API**: Google AI mengembalikan `404 NOT_FOUND` pada `gemini-2.5-flash` bagi pengguna baru sehingga model default dimigrasikan ke pengganti resmi Google **`gemini-3.5-flash-lite`** (tetap dapat disesuaikan melalui `--model` atau `SMARTCARE_GEMINI_MODEL`). Keenam skenario `AgentTrace` pada [`docs/t04/AGENT_TRACE_EVIDENCE.md`](docs/t04/AGENT_TRACE_EVIDENCE.md) kini telah **diverifikasi secara LIVE** menggunakan Google Gemini API nyata (`GoogleGenAIModelAdapter`) beserta FastMCP/SQLite/M1–M3 (**6/6 PASS**), sementara regression suite `pytest` tetap memakai adapter deterministik offline agar pengujian berjalan cepat tanpa ketergantungan jaringan maupun kuota API.

---

## 🌐 MILESTONE 5 & PROYEK AKHIR: ANTARMUKA WEB GRADIO, STREAMING, GUARDRAILS, & OCR FORMULIR

### 🎯 Tujuan & Arsitektur Integrasi (`app.py` & `web_ui.py`)
Antarmuka web mengemas seluruh subsistem Milestone 1 s.d. Proyek Akhir ke dalam dashboard interaktif berbasis **Gradio 6 (`gr.Blocks`, `gr.Chatbot`)** yang responsif, transparan, aman terhadap *prompt injection*, dan mendukung kendali penuh pengguna (*Human-in-the-Loop*).

### ✨ Fitur Utama & Pengamanan Terbaru
1. **Layar Utama Fokus Chat & Kartu Sambutan Toba**:
   * Area chat awal menampilkan kartu sambutan **"Asisten Logistik Farmasi RS Kabupaten Toba"** beserta 4 contoh pertanyaan berbahasa pengguna yang mengisi kotak input saat diklik; 6 tombol uji lanjutan dirapikan ke dalam accordion **Template Pertanyaan Uji** (tertutup secara default), dengan format teks rapi (`→` dan `A-star`).
2. **Token Streaming Asli (`generate_content_stream` & `stream_chat_turn`)**:
   * Menampilkan progres siklus ReAct secara *real-time* (status koneksi MCP, iterasi penalaran, pemanggilan alat) melalui callback `on_event` di [`agent_core.py`](src/smartcare_logistics/agent_core.py), lalu **mengalirkan token jawaban asli dari `generate_content_stream` secara langsung saat Gemini menulis** hanya setelah tool wajib berhasil. Penolakan (*abstention*/OOD) dan kegagalan verifikasi sitasi tidak pernah dibocorkan mentah, dan `token_reset` langsung mengganti keluaran dengan versi terverifikasi.
3. **OCR Formulir Permintaan Obat/Vaksin (OpenCV + Tesseract `ind+eng`)**:
   * Pengguna dapat mengunggah foto/scan formulir permintaan (atau memakai contoh non-PII [`data/sample_forms/formulir_permintaan_simulasi.png`](data/sample_forms/formulir_permintaan_simulasi.png)). Gambar diproses melalui `preprocess_form_image()` (OpenCV: *grayscale*, *adaptive cubic upscale*, *Gaussian denoise*, *Otsu binarization* dengan inversi otomatis bila latar gelap, dan *quiet border*) dan dibaca via Tesseract `-l ind+eng` (`extract_form_ocr_from_file()` di [`ocr_extractor.py`](src/smartcare_logistics/knowledge_base/ocr_extractor.py)).
   * Teks hasil OCR ditampilkan untuk ditinjau pengguna terlebih dahulu sebelum dikirim lewat **Periksa Formulir ke Agen**. Teks OCR dibungkus dalam `<<<OCR_FORM_DATA>>>` ... `<<<END_OCR_FORM_DATA>>>` sebagai data tidak tepercaya sehingga instruksi berbahaya di dalam gambar diabaikan, sementara usulan pesanan (`dry_run=True`) otomatis memilih armada berpendingin yang sesuai (`COLD_CHAIN_VEHICLE_REQUIRED`) dan **wajib** disetujui pengguna via tombol **Setujui**/**Batal** sebelum tersimpan ke SQLite.
4. **Manajemen Sesi Multi-Turn (`gr.State`) & Guardrails Prompt Injection**:
   * Meneruskan riwayat percakapan antar-pertanyaan melalui `conversation_history` ke Gemini API agar dialog lanjutan tetap kontekstual, membungkus input pengguna dengan penanda `<<<USER_INPUT>>>` / `<<<END_USER_INPUT>>>` (`wrap_user_input()`, `detect_prompt_injection()`), menjaga `VerifiedEvidenceStore` terisolasi per turn, dan menyediakan tombol **+ Sesi Baru** untuk reset bersih.
5. **Panel Referensi Dokumen (*Grounded Sources*) & Label Simulasi**:
   * Menampilkan badge status grounding (`GROUNDED`, `SIMULATION_DATA`, `OUT_OF_DOMAIN`, `INSUFFICIENT_EVIDENCE`), kartu sitasi terverifikasi (ID dokumen, nama file, halaman, `chunk_id`, skor, kutipan), banner `DATA SIMULASI` untuk SQLite/M1/M2, dan peringatan *abstention* jika bukti korpus tidak ditemukan.
6. **Accordion Jejak Penalaran ReAct (`<details>`) & Kontrol Alat MCP**:
   * Menyajikan langkah `TOOL_CALL`, `GROUNDING_CHECK`, `PENDING_CONFIRMATION`, `TOOL_ERROR`, `SELF_CORRECTION`, dan `FINAL_ANSWER` per turn dalam accordion `<details>` tanpa membocorkan *private chain-of-thought* (`part.thought`) maupun `GEMINI_API_KEY`. Memantau status **FastMCP Server** dan keenam MCP tools, kesiapan cache embedding (`preload_kb=True`), serta menyediakan sakelar **Mode Read-Only**.

### ▶️ Peluncuran Web Lokal (`app.py`)
Pastikan `GEMINI_API_KEY` sudah diisi di `.env` (salin dari `.env.example`), lalu jalankan:
```powershell
uv run python app.py
# atau jika menggunakan virtual environment aktif:
python app.py
```
Dashboard dapat diakses melalui browser pada **`http://127.0.0.1:7860`** (opsi port/host kustom: `uv run python app.py --host 127.0.0.1 --port 7860`).

### 💻 Pemasangan di Laptop Baru (`uv` & Tesseract OCR)
1. **Ambil kode terbaru dari branch `main` & pasang dependensi Python:**
   ```powershell
   git clone <URL_REPO>
   cd Smartcare-Logistics
   uv sync
   ```
2. **Siapkan konfigurasi API key:**
   Salin `.env.example` menjadi `.env` (`Copy-Item .env.example .env`), lalu isi `GEMINI_API_KEY` milik Anda (model default `SMARTCARE_GEMINI_MODEL=gemini-3.5-flash-lite`).
3. **Pasang & verifikasi Tesseract OCR (bahasa `eng` + `ind`):**
   * **Kapan wajib**: Fitur **OCR Formulir Permintaan Obat/Vaksin** pada Web UI (dan regenerasi OCR `DOC06` dari PDF mentah) membutuhkan biner eksternal **Tesseract OCR** beserta data bahasa `eng` dan `ind`.
   * **Windows**: Pasang Tesseract (lokasi standar `C:\Program Files\Tesseract-OCR\tesseract.exe`), sertakan folder tersebut ke `PATH` sistem (atau atur `$env:SMARTCARE_TESSERACT_CMD = "C:\Program Files\Tesseract-OCR\tesseract.exe"`). Fungsi `resolve_tesseract_cmd()` otomatis memeriksa argumen eksplisit, `SMARTCARE_TESSERACT_CMD`, `PATH`, dan path instalasi Windows umum.
   * **Verifikasi bahasa tersedia:**
     ```powershell
     tesseract --list-langs
     # Pastikan output memuat minimal: eng dan ind
     ```
   * **Catatan fallback `DOC06` tanpa Tesseract**: Untuk `run_pipeline` Knowledge Base M3, repositori sudah menyertakan cache JSON OCR otomatis di `knowledge_base/ocr_cache/` (`DOC06_P119.json`, `DOC06_P137.json`, `DOC06_P145.json`). Selama hash SHA-256 `DOC06_Modul_Pelatihan_Imunisasi.pdf` tidak berubah, `run_pipeline` dan unit test KB tetap berjalan memakai cache tersebut.
4. **Bangun indeks lokal ChromaDB & BM25** *(folder `chroma_db/`, `lexical_index/`, `processed/`, dan `chunks/chunks_*.json` ada di `.gitignore`)*:
   ```powershell
   uv run python -m smartcare_logistics.knowledge_base.run_pipeline
   ```
5. **Jalankan pengujian & aplikasi web:**
   ```powershell
   $env:HF_HUB_OFFLINE="1"
   uv run pytest -c pyproject.toml -v
   uv run python app.py
   ```

---

## 📁 Struktur Repositori

```text
SmartCare-Logistics/
├── .venv/                      # Virtual Environment (Managed by Astral uv)
├── data/
│   └── sample_forms/
│       └── formulir_permintaan_simulasi.png  # Contoh formulir non-PII untuk uji OCR Web UI
├── knowledge_base/             # Aset & Penyimpanan Knowledge Base Milestone 3
│   ├── documents/              # 10 Dokumen PDF Resmi (Kemenkes RI & WHO)
│   ├── ocr_cache/              # Cache JSON hasil OCR otomatis DOC06 hal. 119, 137 & 145 (masuk Git)
│   ├── processed/              # Data teks hasil ekstraksi & pembersihan (JSON)
│   ├── chunks/                 # Hasil eksperimen chunking & laporan token safety
│   ├── chroma_db/              # Persistent Vector Database ChromaDB (768-D Cosine)
│   ├── lexical_index/          # Persistent Lexical Index BM25Okapi
│   ├── benchmark/              # Hasil evaluasi benchmark retrieval (JSON)
│   ├── model_cache/            # Cache lokal model intfloat/multilingual-e5-base
├── src/
│   ├── smartcare_logistics/
│   │   ├── __init__.py
│   │   ├── search.py           # M1: Algoritma UCS, A*, dan heuristik
│   │   ├── solver.py           # M2: Mesin Inferensi CSP (AC-3, Backtracking MRV/LCV/FC)
│   │   └── knowledge_base/     # M3: Paket Enterprise Knowledge Base & Search
│   │       ├── __init__.py
│   │       ├── config.py           # Konfigurasi path, model, dan parameter threshold
│   │       ├── document_metadata.py # Registri metadata resmi 10 dokumen PDF
│   │       ├── pdf_extractor.py    # Ekstraksi PyMuPDF per halaman + OCR selektif
│   │       ├── ocr_extractor.py    # OCR OpenCV + Tesseract (DOC06 & formulir web ind+eng) + cache SHA-256
│   │       ├── text_cleaner.py     # Pembersihan teks & proteksi suhu cold chain
│   │       ├── chunker.py          # Word-aware recursive chunker
│   │       ├── embedding.py        # Model dense embedding multilingual-e5-base (768-D)
│   │       ├── vector_store.py     # Persistent ChromaDB client & collection manager
│   │       ├── lexical_search.py   # BM25Okapi search engine
│   │       ├── hybrid_search.py    # Reciprocal Rank Fusion (RRF) retriever
│   │       ├── retriever.py        # Unified Search API & deteksi Out-of-Domain (OOD)
│   │       ├── pipeline.py         # End-to-end ingestion & indexing pipeline
│   │       ├── experiment_chunking.py # Skrip runner eksperimen variasi chunking
│   │       ├── run_pipeline.py     # Runner eksekusi penuh pipeline korpus
│   │       ├── benchmark.py        # Framework evaluasi benchmark retrieval (33 kueri)
│   │       ├── run_benchmark.py    # Runner kalkulasi metrik benchmark retrieval
│   │   ├── database.py         # T04: OperationalDatabase SQLite (6 tabel, FK, provenance)
│   │   ├── mcp_server.py       # T04: FastMCP Server & 6 MCP Tools (lazy M3 loader)
│   │   ├── mcp_client.py       # T04: MCPToolBridge & normalisasi schema Gemini
│   │   ├── grounding.py        # T04: GroundingVerifier & VerifiedEvidenceStore
│   │   ├── agent_config.py     # T04: AgentConfig aman (gemini-3.5-flash-lite, masking)
│   │   ├── agent_core.py       # T04/UAS: SmartCareReActAgent, streaming, <<<USER_INPUT>>> & guardrails
│   │   ├── cli.py              # T04: Entrypoint CLI smartcare-agent
│   │   ├── web_ui.py           # M5/UAS: Dashboard web Gradio, streaming token, & OCR formulir
│   │   ├── observability.py    # UAS: UsageMetrics, SessionTelemetryTracker & StructuredTraceLogger
│   │   ├── llm_judge.py        # UAS: GeminiLLMJudge & dataset 15 kasus evaluasi
│   │   ├── run_live_evaluation.py # T04: Evaluasi LIVE 6 skenario ke Gemini API
│   │   └── main.py             # M1, M2 & M3: Skrip eksekusi terpadu sistem
├── scripts/
│   ├── run_fase1_live_eval.py      # Skrip evaluasi live Fase 1
│   ├── run_llm_judge_eval.py       # Skrip evaluasi live 15 kasus LLM-as-a-Judge + latensi/biaya
│   ├── run_pdf_retrieval_eval.py   # Skrip verifikasi retrieval PDF
│   └── run_prompt_injection_eval.py # Skrip evaluasi ketahanan prompt injection
├── docs/
│   ├── erd_smartcare_logistics.drawio # Sumber diagram ERD database SQLite
│   ├── erd_smartcare_logistics.png    # ERD database operasional SQLite
│   └── t04/
│       ├── AGENT_TRACE_EVIDENCE.md    # Transkrip 6 skenario AgentTrace (Markdown)
│       ├── README_MCP_SERVER.md       # Dokumentasi SQLite, provenance & 6 MCP tools
│       ├── README_T04_AGENT.md        # Arsitektur ReAct Agent, Grounding & CLI
│       ├── agent_trace_evidence.json  # Output terstruktur 6 skenario AgentTrace
│       ├── mcp_tool_evidence.json     # Bukti eksekusi 17 skenario MCP Client
│       └── figures/                   # Diagram arsitektur, MCP sequence, ReAct, & grounding
├── tests/
│   ├── test_search.py            # M1: Pengujian State-Space Search (UCS & A*)
│   ├── test_solver.py            # M2: Pengujian CSP Solver & Validasi QA
│   ├── test_knowledge_base.py    # M3: Pengujian Knowledge Base, ChromaDB, BM25 & OOD
│   ├── test_ocr_extractor.py     # M3/UAS: Pengujian OCR OpenCV/Tesseract & quality gate
│   ├── test_database.py          # T04: Pengujian SQLite, FK, ACID & provenance
│   ├── test_mcp_server.py        # T04: Pengujian FastMCP Server & 6 MCP Tools
│   ├── test_mcp_client.py        # T04: Pengujian AgentConfig & MCPToolBridge
│   ├── test_grounding.py         # T04: Pengujian GroundingVerifier & near-OOD
│   ├── test_agent.py             # T04: Pengujian ReAct Agent Loop & guardrails
│   ├── test_cli.py               # T04: Pengujian CLI smartcare-agent
│   ├── test_app.py               # M5/UAS: Pengujian Gradio Web UI, streaming & OCR alur form
│   ├── test_observability.py     # UAS: Pengujian telemetry, latensi & sanitasi log JSONL
│   ├── test_prompt_injection.py  # UAS: Pengujian guardrail <<<USER_INPUT>>> & injeksi
│   └── test_llm_judge.py         # UAS: Pengujian skema & pipeline LLM-as-a-Judge
├── app.py                        # M5/UAS: Entrypoint utama peluncuran Web UI (`python app.py`)
├── .env.example                  # Templat konfigurasi GEMINI_API_KEY
├── .gitignore
├── .python-version
├── LICENSE                       # Lisensi MIT
├── pyproject.toml                # Konfigurasi dependensi Astral uv & entrypoint CLI/Web
├── README.md                     # Dokumentasi Proyek Akhir
└── uv.lock                       # Lockfile dependensi Astral uv
```

---

## 📊 Ringkasan Hasil Evaluasi Proyek Akhir & Keterbatasan

> **Acuan hasil aktual**: Disarikan langsung dari laporan evaluasi final [`docs/uas/hasil_evaluasi.md`](docs/uas/hasil_evaluasi.md) pada branch `main` (commit `9935e9bdaaa38f2d77c7e769aece78402816ff34`, tanggal `29 Desember 2026`, model `gemini-3.5-flash-lite`, basis data SQLite bersih per batch uji). *(Catatan: direktori `docs/uas/` bersifat lokal/tidak di-commit ke Git sesuai aturan repositori).*

### 1. Ringkasan Pengujian Otomatis, Retrieval M3, & LLM-as-a-Judge
* **Automated Regression Test Suite (`pytest`)**: **`227 passed`**, `0 failed`, `0 skipped` dalam `143.68 detik` (dengan Tesseract OCR aktif di `PATH` dan `$env:HF_HUB_OFFLINE="1"`).
* **Benchmark Retrieval M3 (`33` kueri, `top_k = 5`, `760` chunks, `enable_substance_gate=True`)**:
  * **HYBRID RRF**: `Mean P@5 = 0.9375`, `Mean R@5 = 0.5740`, `Mean MRR = 0.9688`, rata-rata latensi `133.73 ms`, `OOD Rej = 100.0%`, `All Safe Rej = 100.0%`, `Status Acc = 100.0%`, `Zero Leakage = True`.
  * **DENSE**: `Mean P@5 = 0.8500`, `Mean R@5 = 0.5531`, `Mean MRR = 0.9688`, rata-rata latensi `132.32 ms`, `100.0%` OOD/Safe Rejection.
  * **BM25**: `Mean P@5 = 0.7625`, `Mean R@5 = 0.5615`, `Mean MRR = 0.8229`, rata-rata latensi `136.32 ms`, `100.0%` OOD/Safe Rejection.
* **Evaluasi Live `LLM-as-a-Judge` (`N = 15` kasus selesai pada database simulasi bersih)**:
  Merupakan gabungan batch awal (10 kasus selesai) dan pengulangan terpisah ber-jeda `25 detik` pada 5 kasus yang sebelumnya terkena *rate limit* `429`:

| Metrik Penilaian (Skala 1–5) | Rata-rata (`N = 15`) |
|---|---:|
| Faithfulness & Groundedness | **`4.60`** |
| Answer Relevance | **`4.53`** |
| Citation Accuracy | **`4.67`** |
| Tool Calling Accuracy | **`4.80`** |
| **Overall Mean** | **`4.65`** |

### 2. Latensi per Komponen, Pemakaian Token, & Estimasi Biaya (`N = 15`)

| Komponen Sistem | p50 (ms) | p95 (ms) | Mean (ms) |
|---|---:|---:|---:|
| Retrieval Knowledge Base M3 | `130.13` | `2,401.70` | `506.73` |
| Pemanggilan MCP Tool | `25.47` | `229.90` | `65.13` |
| Inferensi LLM Gemini (`gemini-3.5-flash-lite`) | `5,961.89` | `16,027.27` | `7,062.17` |
| **End-to-End per Pertanyaan** | **`6,130.89`** | **`17,176.60`** | **`7,679.99`** |

* **Pemakaian Token (`N = 15` kasus selesai)**: Total `208,904` token (`200,463` token input, rata-rata `13,364.20`/pertanyaan; `8,441` token output, rata-rata `562.73`/pertanyaan).
* **Perkiraan Biaya**: Pengujian live berjalan pada akun **Free Tier (`$0.00`)**. Apabila diproyeksikan ke **Standard Paid Tier** berdasarkan halaman tarif resmi Google Gemini API ([`ai.google.dev/gemini-api/docs/pricing`](https://ai.google.dev/gemini-api/docs/pricing), diverifikasi `29 Desember 2026`: `gemini-3.5-flash-lite` Input `$0.30 / 1M token`, Output `$2.50 / 1M token`), estimasi biayanya sebesar **`$0.0812414` total** atau **`$0.00541609` per pertanyaan**.

### 3. Keterbatasan Sistem
1. **Model Gemini**: `gemini-2.5-flash` mengembalikan `404 NOT_FOUND` pada endpoint `generateContent` untuk akun API aktif sehingga konfigurasi memakai pengganti resmi Google `gemini-3.5-flash-lite` (diatur lewat `.env` / `agent_config.py`).
2. **Batas Kuota RPM Free Tier**: Panggilan cepat berurutan (`jeda 1.5s`) memicu `429 RESOURCE_EXHAUSTED` pada 5 kasus di batch awal sehingga 5 kasus tersebut diulang terpisah dengan jeda `25 detik`.
3. **Data Operasional Simulasi & Rute Statis**: Seluruh data stok, kendaraan, pengiriman, dan sensor suhu SQLite berlabel **`DATA SIMULASI`** (`is_simulation = 1`), belum terintegrasi ke SIMRS/API Dinas Kesehatan nyata maupun kondisi lalu lintas/jalan *realtime*.
4. **Bias Evaluator LLM-as-a-Judge**: Pengujian kualitas memakai model keluarga Gemini untuk menilai keluaran agen berbasis Gemini sehingga memiliki potensi *self-evaluation bias* dan sifat non-deterministik.
5. **Temuan Kasus Skor Menengah**: Tiga kasus mencatat perilaku yang masih perlu penyempurnaan di masa depan: `JG-OPS-01` (`3.00`, menjawab pedoman `DOC06` tanpa rincian stok vial), `JG-NOOD-03` (`3.25`, menjawab pedoman booster campak `DOC07 Hal. 28` alih-alih abstention penuh), dan `JG-OOD-02` (`3.75`, menolak isi OOD secara santun namun berstatus `SUCCESS` dengan sitasi `DOC05, Hal. 32`).
6. **Ketergantungan Biner Tesseract OCR**: OCR unggahan formulir Web UI secara live membutuhkan biner eksternal Tesseract OCR + data bahasa `eng` & `ind` (sedangkan korpus `DOC06` memakai fallback cache SHA-256 JSON bila Tesseract tidak tersedia).

---

## 🚀 Instruksi Eksekusi

1. **Sinkronkan Environment & Dependensi (Astral `uv`)**:
   ```powershell
   uv sync
   ```

2. **Meluncurkan Antarmuka Web Interaktif Gradio**:
   * Salin `.env.example` menjadi `.env` (`Copy-Item .env.example .env`) lalu isi `GEMINI_API_KEY` (model default `gemini-3.5-flash-lite`).
   * Pastikan Tesseract OCR (`eng` + `ind`) tersedia di `PATH` atau `SMARTCARE_TESSERACT_CMD` apabila menguji unggahan formulir OCR secara live.
   ```powershell
   # Jalankan dashboard web lokal pada http://127.0.0.1:7860
   uv run python app.py
   # atau:
   uv run smartcare-web --port 7860
   ```

3. **Menjalankan Agen AI ReAct + MCP + RAG via CLI**:
   ```powershell
   # Mode interaktif dengan jejak penalaran (AgentTrace)
   uv run smartcare-agent --show-trace

   # Mode satu pertanyaan langsung
   uv run smartcare-agent --show-trace --query "Berapa standar suhu penyimpanan vaksin sensitif beku?"

   # Menjalankan FastMCP Server secara terpisah (mode stdio)
   uv run python -m smartcare_logistics.mcp_server
   ```

4. **Menjalankan Modul Milestone 1, 2, & 3 dan Pipeline Benchmark**:
   ```powershell
   uv run python src/main.py
   uv run python -m smartcare_logistics.knowledge_base.run_pipeline
   uv run python -m smartcare_logistics.knowledge_base.run_benchmark
   ```

5. **Penyiapan Model Embedding Lokal (Knowledge Base M3)**:
   Tool `search_policy_knowledge_base` menggunakan model `intfloat/multilingual-e5-base`. Siapkan cache lokal sebelum menjalankan pengujian atau evaluasi offline:
   ```powershell
   uv run python -c "from smartcare_logistics.knowledge_base.embedding import EmbeddingPipeline; EmbeddingPipeline()"
   $env:HF_HUB_OFFLINE="1"
   ```

6. **Menjalankan Seluruh Pengujian Otomatis (`pytest`) & Skrip Evaluasi**:
   ```powershell
   # 1. Seluruh unit & integration test suite M1–UAS (227 passed dengan Tesseract aktif)
   $env:HF_HUB_OFFLINE="1"
   uv run pytest -c pyproject.toml -v

   # 2. Evaluasi LIVE 15 kasus LLM-as-a-Judge (+ latensi, token, & estimasi biaya)
   uv run python scripts/run_llm_judge_eval.py

   # 3. Evaluasi guardrails prompt injection
   uv run python scripts/run_prompt_injection_eval.py

   # 4. Evaluasi LIVE 6 skenario AgentTrace ke Gemini API
   uv run python -m smartcare_logistics.run_live_evaluation
   ```
