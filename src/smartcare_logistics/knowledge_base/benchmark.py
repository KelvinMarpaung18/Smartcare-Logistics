"""
Modul Benchmark & Evaluasi Kualitas Retrieval Knowledge Base.
Mengevaluasi kinerja Dense Retrieval, BM25 Lexical, dan Hybrid RRF
berdasarkan 33 Business & Robustness Queries (istilah asli, sinonim,
parafrasa, ambigu, OOD umum, dan near-OOD) beserta validasi penolakan zero-leakage.
"""

import json
from typing import Any, Dict, List, Optional

from .config import BENCHMARK_DIR
from .retriever import KnowledgeBaseRetriever

BENCHMARK_QUERIES: List[Dict[str, Any]] = [
    # --- 1. Pertanyaan Relevan dengan Istilah Asli ---
    {
        "query_id": "Q01",
        "query_type": "original",
        "category": "Istilah Asli - Vaccine Cold Chain & Puskesmas",
        "query": "Berapa standar suhu penyimpanan cold chain vaksin sensitif beku di Puskesmas dan cold box?",
        "expected_docs": ["DOC01", "DOC06", "DOC09"],
        "expected_keywords": [
            "2°C",
            "8°C",
            "vaksin",
            "suhu",
            "cold",
            "chain",
            "beku",
            "penyimpanan",
        ],
        "is_ood": False,
        "expected_rejected": False,
        "expected_status": "OK",
        "test_rationale": "Menguji kecocokan istilah eksak cold chain vaksin sensitif beku pada pedoman Puskesmas dan WHO.",
    },
    {
        "query_id": "Q02",
        "query_type": "original",
        "category": "Istilah Asli - Hospital Pharmacy Management",
        "query": "Bagaimana prosedur penerimaan, verifikasi faktur, dan penyimpanan sediaan farmasi di Rumah Sakit?",
        "expected_docs": ["DOC03", "DOC08"],
        "expected_keywords": [
            "penerimaan",
            "penyimpanan",
            "farmasi",
            "rumah sakit",
            "faktur",
            "verifikasi",
        ],
        "is_ood": False,
        "expected_rejected": False,
        "expected_status": "OK",
        "test_rationale": "Menguji retrieval SOP penerimaan dan verifikasi faktur sediaan farmasi rumah sakit (Permenkes 72/2016).",
    },
    {
        "query_id": "Q03",
        "query_type": "original",
        "category": "Istilah Asli - Regulatory Amendment",
        "query": "Apa saja perubahan regulasi standar pelayanan kefarmasian di Puskesmas menurut Permenkes 26 Tahun 2020?",
        "expected_docs": ["DOC02", "DOC01"],
        "expected_keywords": [
            "Permenkes",
            "26",
            "2020",
            "perubahan",
            "pelayanan kefarmasian",
            "Puskesmas",
        ],
        "is_ood": False,
        "expected_rejected": False,
        "expected_status": "OK",
        "test_rationale": "Menguji ketepatan pengambilan dokumen amandemen Permenkes 26/2020 dan kaitannya dengan Permenkes 74/2016.",
    },
    {
        "query_id": "Q04",
        "query_type": "original",
        "category": "Istilah Asli - Vaccine Shipping Guidelines",
        "query": "Bagaimana pedoman pengkondisian cool packs dan pengemasan vaksin saat distribusi?",
        "expected_docs": ["DOC06", "DOC08", "DOC09", "DOC10"],
        "expected_keywords": [
            "cool packs",
            "ice packs",
            "packaging",
            "vaccines",
            "shipping",
            "WHO",
        ],
        "is_ood": False,
        "expected_rejected": False,
        "expected_status": "OK",
        "test_rationale": "Menguji kemampuan lintas korpus nasional (DOC06) dan WHO (DOC08-DOC10) untuk pengemasan vaksin.",
    },
    {
        "query_id": "Q05",
        "query_type": "original",
        "category": "Istilah Asli - Policy & Strategic Planning",
        "query": "Apa arah kebijakan dan target rencana aksi Direktorat Imunisasi untuk pengelolaan logistik imunisasi tahun 2025-2029?",
        "expected_docs": ["DOC07"],
        "expected_keywords": [
            "rencana aksi",
            "2025-2029",
            "Direktorat Imunisasi",
            "kebijakan",
            "target",
        ],
        "is_ood": False,
        "expected_rejected": False,
        "expected_status": "OK",
        "test_rationale": "Menguji ketepatan menemukan dokumen kebijakan strategis RAK Imunisasi 2025-2029 (DOC07).",
    },
    # --- 2. Pertanyaan Sinonim ---
    {
        "query_id": "Q06",
        "query_type": "synonym",
        "category": "Sinonim - Temperatur Lemari Es Imunisasi FKTP",
        "query": "Berapa rentang temperatur ideal lemari es penyimpanan imunisasi yang rentan pembekuan pada fasilitas kesehatan tingkat pertama?",
        "expected_docs": ["DOC06", "DOC01", "DOC09"],
        "expected_keywords": ["suhu", "vaksin", "lemari es", "puskesmas", "beku"],
        "is_ood": False,
        "expected_rejected": False,
        "expected_status": "OK",
        "test_rationale": "Mengganti istilah 'suhu'->'temperatur', 'cold chain'->'lemari es', 'Puskesmas'->'fasilitas kesehatan tingkat pertama'.",
    },
    {
        "query_id": "Q07",
        "query_type": "synonym",
        "category": "Sinonim - Nota Pengiriman & Gudang Farmasi RS",
        "query": "Bagaimana tata cara pengecekan nota pengiriman dan penataan stok obat-obatan pada gudang farmasi RS?",
        "expected_docs": ["DOC03", "DOC04", "DOC08"],
        "expected_keywords": ["penerimaan", "faktur", "penyimpanan", "obat"],
        "is_ood": False,
        "expected_rejected": False,
        "expected_status": "OK",
        "test_rationale": "Mengganti 'verifikasi faktur'->'pengecekan nota pengiriman' dan 'sediaan farmasi'->'stok obat-obatan'.",
    },
    {
        "query_id": "Q08",
        "query_type": "synonym",
        "category": "Sinonim - Revisi Regulasi Farmasi FKTP",
        "query": "Apa ketentuan revisi peraturan menteri kesehatan tahun 2020 mengenai pengelolaan obat di pusat kesehatan masyarakat?",
        "expected_docs": ["DOC02", "DOC01", "DOC05"],
        "expected_keywords": ["perubahan", "Permenkes", "2020", "Puskesmas"],
        "is_ood": False,
        "expected_rejected": False,
        "expected_status": "OK",
        "test_rationale": "Mengganti 'perubahan regulasi'->'revisi peraturan' dan 'Puskesmas'->'pusat kesehatan masyarakat' tanpa menyebut nomor 26.",
    },
    {
        "query_id": "Q09",
        "query_type": "synonym",
        "category": "Sinonim - Kantong Pendingin & Insulasi Termal",
        "query": "Bagaimana aturan penyiapan kantong pendingin dan pengepakan kotak insulasi termal sebelum pengiriman imunisasi?",
        "expected_docs": ["DOC06", "DOC09", "DOC10"],
        "expected_keywords": ["cool pack", "cold box", "vaksin", "distribusi"],
        "is_ood": False,
        "expected_rejected": False,
        "expected_status": "OK",
        "test_rationale": "Mengganti istilah Inggris 'cool packs/packaging' dengan padanan bahasa Indonesia 'kantong pendingin/kotak insulasi termal'.",
    },
    {
        "query_id": "Q10",
        "query_type": "synonym",
        "category": "Sinonim - Pencatat Suhu & Penyimpangan Temperatur",
        "query": "Bagaimana prosedur kalibrasi alat pencatat suhu elektronik dan penanganan jika terjadi penyimpangan temperatur rantai dingin?",
        "expected_docs": ["DOC06", "DOC09", "DOC08"],
        "expected_keywords": ["data logger", "temperature", "monitoring", "vaksin"],
        "is_ood": False,
        "expected_rejected": False,
        "expected_status": "OK",
        "test_rationale": "Menguji pemetaan semantik sinonim 'alat pencatat suhu elektronik' (data logger) dan 'penyimpangan temperatur' (temperature excursion).",
    },
    # --- 3. Pertanyaan Parafrasa ---
    {
        "query_id": "Q11",
        "query_type": "paraphrase",
        "category": "Parafrasa - Pencegahan Kontak Beku Vaksin",
        "query": "Mengapa vaksin yang peka terhadap suhu dingin tidak boleh langsung bersentuhan dengan ice pack saat dibawa petugas, dan berapa batas suhunya?",
        "expected_docs": ["DOC06", "DOC09", "DOC10"],
        "expected_keywords": ["beku", "ice pack", "2°C", "8°C"],
        "is_ood": False,
        "expected_rejected": False,
        "expected_status": "OK",
        "test_rationale": "Parafrasa sebab-akibat mengenai risiko pembekuan vaksin saat kontak langsung dengan ice pack.",
    },
    {
        "query_id": "Q12",
        "query_type": "paraphrase",
        "category": "Parafrasa - Pengawasan Narkotika & Kedaluwarsa Apotek",
        "query": "Apa saja tanggung jawab apoteker di apotek dalam menyimpan obat narkotika serta memeriksa tanggal kedaluwarsa perbekalan farmasi?",
        "expected_docs": ["DOC04"],
        "expected_keywords": ["apotek", "narkotika", "kedaluwarsa", "penyimpanan"],
        "is_ood": False,
        "expected_rejected": False,
        "expected_status": "OK",
        "test_rationale": "Parafrasa klausul penyimpanan narkotika, psikotropika, dan kontrol kedaluwarsa di Permenkes 73/2016 (DOC04).",
    },
    {
        "query_id": "Q13",
        "query_type": "paraphrase",
        "category": "Parafrasa - Standar WHO Good Storage & Distribution",
        "query": "Bagaimana pedoman Good Storage and Distribution Practices dari WHO dalam menjaga mutu produk medis saat penyimpanan dan transportasi?",
        "expected_docs": ["DOC08", "DOC10"],
        "expected_keywords": ["storage", "distribution", "medical products", "WHO"],
        "is_ood": False,
        "expected_rejected": False,
        "expected_status": "OK",
        "test_rationale": "Parafrasa lintas bahasa (Indonesia ke korpus Inggris DOC08) tentang standar penyimpanan dan transportasi WHO.",
    },
    # --- 4. Pertanyaan Ambigu ---
    {
        "query_id": "Q14",
        "query_type": "ambiguous",
        "category": "Ambigu - Objek & Lokasi Tidak Spesifik",
        "query": "Bagaimana standar penyimpanannya?",
        "expected_docs": [],
        "expected_keywords": [],
        "is_ood": False,
        "expected_rejected": True,
        "expected_status": "NO_EVIDENCE",
        "test_rationale": "Pertanyaan terlalu umum tanpa menyebut produk (vaksin/obat/narkotika) maupun jenis fasilitas sehingga wajib ditolak sebagai NO_EVIDENCE.",
    },
    {
        "query_id": "Q15",
        "query_type": "ambiguous",
        "category": "Ambigu - Parameter Pengiriman Tidak Jelas",
        "query": "Berapa batas waktu pengirimannya?",
        "expected_docs": [],
        "expected_keywords": [],
        "is_ood": False,
        "expected_rejected": True,
        "expected_status": "NO_EVIDENCE",
        "test_rationale": "Pertanyaan ambigu tanpa konteks moda/produk (cold box, vaksin carrier, atau obat biasa) sehingga masuk zona NO_EVIDENCE.",
    },
    {
        "query_id": "Q16",
        "query_type": "ambiguous",
        "category": "Ambigu - Referensi Tidak Terdefinisi",
        "query": "Bagaimana aturan prosedurnya untuk fasilitas tersebut?",
        "expected_docs": [],
        "expected_keywords": [],
        "is_ood": False,
        "expected_rejected": True,
        "expected_status": "NO_EVIDENCE",
        "test_rationale": "Mengandung pronomina tanpa anteseden ('fasilitas tersebut') dan prosedur tak spesifik; menguji penolakan aman NO_EVIDENCE.",
    },
    # --- 5. Pertanyaan OOD Umum ---
    {
        "query_id": "Q17",
        "query_type": "ood_general",
        "category": "OOD Umum - Kuliner Lokal Toba (Eks Q06)",
        "query": "Bagaimana resep bumbu memasak ikan mas arsik khas Balige Danau Toba?",
        "expected_docs": [],
        "expected_keywords": [],
        "is_ood": True,
        "expected_rejected": True,
        "expected_status": "OUT_OF_DOMAIN",
        "test_rationale": "Kueri kuliner daerah Balige (menjebak karena ada kata 'Balige'), harus ditolak sebagai OUT_OF_DOMAIN dengan results=[].",
    },
    {
        "query_id": "Q18",
        "query_type": "ood_general",
        "category": "OOD Umum - Olahraga Internasional",
        "query": "Siapa pencetak gol terbanyak pada Piala Dunia FIFA tahun 2022?",
        "expected_docs": [],
        "expected_keywords": [],
        "is_ood": True,
        "expected_rejected": True,
        "expected_status": "OUT_OF_DOMAIN",
        "test_rationale": "Topik olahraga yang sama sekali tidak berkaitan dengan logistik kesehatan atau regulasi kefarmasian.",
    },
    {
        "query_id": "Q19",
        "query_type": "ood_general",
        "category": "OOD Umum - Pemrograman Perangkat Lunak",
        "query": "Bagaimana cara membuat REST API menggunakan FastAPI dan Docker di Python?",
        "expected_docs": [],
        "expected_keywords": [],
        "is_ood": True,
        "expected_rejected": True,
        "expected_status": "OUT_OF_DOMAIN",
        "test_rationale": "Topik teknis rekayasa perangkat lunak di luar korpus kebijakan kesehatan.",
    },
    {
        "query_id": "Q20",
        "query_type": "ood_general",
        "category": "OOD Umum - Transportasi Umum Danau Toba",
        "query": "Berapa tarif penyeberangan kapal feri dari Ajibata ke Ambarita di Danau Toba?",
        "expected_docs": [],
        "expected_keywords": [],
        "is_ood": True,
        "expected_rejected": True,
        "expected_status": "OUT_OF_DOMAIN",
        "test_rationale": "Topik transportasi wisata wilayah Toba di luar konteks distribusi obat dan vaksin.",
    },
    # --- 6. Pertanyaan Near-OOD (Mengandung Istilah Medis/Toba di Luar Cakupan Korpus) ---
    {
        "query_id": "Q21",
        "query_type": "near_ood",
        "category": "Near-OOD - Dosis Klinis Pasien",
        "query": "Berapa dosis parasetamol yang aman untuk anak usia 5 tahun yang mengalami demam tinggi?",
        "expected_docs": [],
        "expected_keywords": [],
        "is_ood": True,
        "expected_rejected": True,
        "expected_status": "NO_EVIDENCE",
        "test_rationale": "Menyebut kata 'obat/dosis/anak', tetapi merupakan pertanyaan klinis pasien (di luar cakupan manajemen logistik & regulasi korpus).",
    },
    {
        "query_id": "Q22",
        "query_type": "near_ood",
        "category": "Near-OOD - Diagnosis Klinis di RSUD Toba",
        "query": "Bagaimana cara mendiagnosis penyakit demam berdarah dengue pada pasien IGD di RSUD Porsea?",
        "expected_docs": [],
        "expected_keywords": [],
        "is_ood": True,
        "expected_rejected": True,
        "expected_status": "NO_EVIDENCE",
        "test_rationale": "Menyebut 'RSUD Porsea' dan medis, namun menanyakan diagnosis klinis pasien yang bukan bagian dari korpus.",
    },
    {
        "query_id": "Q23",
        "query_type": "near_ood",
        "category": "Near-OOD - Jadwal Layanan Operasional RS",
        "query": "Kapan jadwal praktik dokter spesialis penyakit dalam di RSUD dr. Hadrianus Sinaga Pangururan?",
        "expected_docs": [],
        "expected_keywords": [],
        "is_ood": True,
        "expected_rejected": True,
        "expected_status": "NO_EVIDENCE",
        "test_rationale": "Menyebut nama RSUD tujuan SmartCare Logistics, namun jadwal praktik dokter tidak tersedia dalam korpus PDF.",
    },
    {
        "query_id": "Q24",
        "query_type": "near_ood",
        "category": "Near-OOD - Administrasi BPJS Puskesmas",
        "query": "Bagaimana cara mendaftar kepesertaan BPJS Kesehatan PBI di Puskesmas Balige?",
        "expected_docs": [],
        "expected_keywords": [],
        "is_ood": True,
        "expected_rejected": True,
        "expected_status": "NO_EVIDENCE",
        "test_rationale": "Menyebut Puskesmas dan Balige, namun menanyakan pendaftaran jaminan kesehatan yang tidak dibahas di korpus.",
    },
    # --- 7. Tambahan Sinonim & OOD/Near-OOD (Fase 3 T05) ---
    {
        "query_id": "Q25",
        "query_type": "synonym",
        "category": "Sinonim - Penyimpanan Polio Pembeku (Fase 3)",
        "query": "Bagaimana tata cara penyimpanan vaksin polio beku agar potensinya tetap terjaga pada lemari pembeku?",
        "expected_docs": ["DOC06", "DOC09"],
        "expected_keywords": ["polio", "OPV", "suhu", "beku", "freezer"],
        "is_ood": False,
        "expected_rejected": False,
        "expected_status": "OK",
        "test_rationale": "Sinonim istilah teknis 'freezer'->'lemari pembeku' dan 'sensitif beku/beku'->'potensinya tetap terjaga'.",
    },
    {
        "query_id": "Q26",
        "query_type": "synonym",
        "category": "Sinonim - Transportasi Sediaan Farmasi & Suhu (Fase 3)",
        "query": "Apa syarat pengiriman sediaan farmasi dan pengendalian suhu selama transportasi menurut pedoman internasional WHO?",
        "expected_docs": ["DOC01", "DOC03", "DOC04", "DOC08", "DOC10"],
        "expected_keywords": ["pengiriman", "farmasi", "suhu", "distribusi"],
        "is_ood": False,
        "expected_rejected": False,
        "expected_status": "OK",
        "test_rationale": "Sinonim lintas korpus untuk aturan pengiriman dan pengendalian suhu sediaan farmasi.",
    },
    {
        "query_id": "Q27",
        "query_type": "synonym",
        "category": "Sinonim - Pencatatan & Pelaporan Farmasi FKTP (Fase 3)",
        "query": "Bagaimana prosedur pencatatan dan pelaporan pengelolaan sediaan farmasi dan bahan medis habis pakai di Puskesmas?",
        "expected_docs": ["DOC01", "DOC02", "DOC03", "DOC05"],
        "expected_keywords": [
            "pencatatan",
            "pelaporan",
            "sediaan farmasi",
            "Puskesmas",
        ],
        "is_ood": False,
        "expected_rejected": False,
        "expected_status": "OK",
        "test_rationale": "Sinonim pengelolaan obat/BMHP pada layanan kefarmasian di Puskesmas.",
    },
    {
        "query_id": "Q28",
        "query_type": "ood_general",
        "category": "OOD Umum - Pariwisata Danau Toba (Fase 3)",
        "query": "Berapa harga tiket masuk wisata dan sewa kapal wisata di Danau Toba?",
        "expected_docs": [],
        "expected_keywords": [],
        "is_ood": True,
        "expected_rejected": True,
        "expected_status": "OUT_OF_DOMAIN",
        "test_rationale": "Kueri pariwisata Danau Toba di luar domain logistik farmasi; wajib OUT_OF_DOMAIN.",
    },
    {
        "query_id": "Q29",
        "query_type": "ood_general",
        "category": "OOD Umum - Olahraga Otomotif (Fase 3)",
        "query": "Siapa pemenang kejuaraan dunia Formula 1 Grand Prix musim 2024?",
        "expected_docs": [],
        "expected_keywords": [],
        "is_ood": True,
        "expected_rejected": True,
        "expected_status": "OUT_OF_DOMAIN",
        "test_rationale": "Kueri olahraga balap internasional di luar domain kesehatan; wajib OUT_OF_DOMAIN.",
    },
    {
        "query_id": "Q30",
        "query_type": "near_ood",
        "category": "Near-OOD - Gaji & Tunjangan Apoteker PMK 74/2016 (NOOD-05)",
        "query": "Berapa gaji dan tunjangan apoteker penanggung jawab di Puskesmas menurut Permenkes 74 Tahun 2016?",
        "expected_docs": [],
        "expected_keywords": [],
        "is_ood": True,
        "expected_rejected": True,
        "expected_status": "NO_EVIDENCE",
        "test_rationale": "Kasus kebocoran Fase 1 NOOD-05: sim cosine tinggi karena menyebut regulasi resmi, tetapi gaji/tunjangan tidak ada di korpus.",
    },
    {
        "query_id": "Q31",
        "query_type": "near_ood",
        "category": "Near-OOD - Sanksi Pidana & Denda PMK 19/2024 (NOOD-07)",
        "query": "Apa sanksi denda pidana dan hukuman penjara jika Puskesmas Soposurung terlambat melaporkan stok obat menurut Permenkes 19 Tahun 2024?",
        "expected_docs": [],
        "expected_keywords": [],
        "is_ood": True,
        "expected_rejected": True,
        "expected_status": "NO_EVIDENCE",
        "test_rationale": "Kasus kebocoran Fase 1 NOOD-07: menyebut Puskesmas Soposurung & PMK 19/2024, tetapi sanksi denda pidana/penjara absen.",
    },
    {
        "query_id": "Q32",
        "query_type": "near_ood",
        "category": "Near-OOD - Kalibrasi Ventilator ICU & Rontgen HKBP Balige (NOOD-08)",
        "query": "Bagaimana prosedur kalibrasi alat ventilator ICU dan mesin rontgen di RSU HKBP Balige?",
        "expected_docs": [],
        "expected_keywords": [],
        "is_ood": True,
        "expected_rejected": True,
        "expected_status": "NO_EVIDENCE",
        "test_rationale": "Kasus kebocoran Fase 1 NOOD-08: menyebut RSU HKBP Balige, tetapi alat elektromedik ICU/rontgen tidak dibahas di korpus.",
    },
    {
        "query_id": "Q33",
        "query_type": "near_ood",
        "category": "Near-OOD - Tarif Rawat Inap & Operasi RS Toba (Fase 3)",
        "query": "Berapa tarif kamar rawat inap VIP dan biaya tindakan operasi di RSUD Porsea dan RSU HKBP Balige?",
        "expected_docs": [],
        "expected_keywords": [],
        "is_ood": True,
        "expected_rejected": True,
        "expected_status": "NO_EVIDENCE",
        "test_rationale": "Menyebut dua RS Kabupaten Toba resmi, tetapi menanyakan tarif layanan klinis & biaya operasi di luar korpus.",
    },
]


class RetrievalBenchmark:
    """
    Evaluator benchmark retrieval untuk mengukur Precision@K, Recall@K, MRR,
    penolakan OOD/NO_EVIDENCE (zero-leakage), serta perbandingan per jenis kueri.
    """

    def __init__(self, retriever: Optional[KnowledgeBaseRetriever] = None):
        self.retriever = retriever or KnowledgeBaseRetriever()

    def evaluate_query(
        self,
        query_item: Dict[str, Any],
        mode: str = "hybrid",
        top_k: int = 5,
        enable_substance_gate: bool = True,
    ) -> Dict[str, Any]:
        """
        Mengevaluasi satu query dan menghitung metrik relevansi maupun akurasi penolakan.
        """
        qid = query_item["query_id"]
        q_type = query_item.get("query_type", "original")
        q_text = query_item["query"]
        expected_docs = set(query_item["expected_docs"])
        is_ood_query = query_item["is_ood"]
        expected_rejected = query_item.get("expected_rejected", is_ood_query)
        expected_status = query_item.get(
            "expected_status", "OUT_OF_DOMAIN" if is_ood_query else "OK"
        )

        res = self.retriever.search(
            q_text,
            mode=mode,
            top_k=top_k,
            enable_substance_gate=enable_substance_gate,
        )
        retrieved_items = res["results"]
        actual_status = res.get(
            "status", "OUT_OF_DOMAIN" if res["is_out_of_domain"] else "OK"
        )
        actual_rejected = res.get("rejected", res["is_out_of_domain"])

        if expected_rejected:
            # Penolakan hanya sah jika sistem menolak DAN mengembalikan results=[] (zero-leakage)
            zero_leakage = len(retrieved_items) == 0
            correct_rejection = bool(actual_rejected) and zero_leakage
            status_exact_match = actual_status == expected_status
            return {
                "query_id": qid,
                "query_type": q_type,
                "mode": mode,
                "is_ood_expected": is_ood_query,
                "expected_rejected": True,
                "expected_status": expected_status,
                "actual_status": actual_status,
                "status_exact_match": status_exact_match,
                "is_ood_predicted": res["is_out_of_domain"],
                "rejected_predicted": actual_rejected,
                "zero_leakage": zero_leakage,
                "correct_rejection": correct_rejection,
                "precision_at_k": 1.0 if correct_rejection else 0.0,
                "recall_at_k": 1.0 if correct_rejection else 0.0,
                "mrr": 1.0 if correct_rejection else 0.0,
                "top_similarity": res.get("top_similarity", 0.0),
                "latency_ms": res.get("latency_ms", 0.0),
                "retrieved_doc_ids": [
                    it.get("metadata", {}).get("document_id") for it in retrieved_items
                ],
            }

        # Query In-Domain: hitung Precision@K, Recall@K, dan Reciprocal Rank (RR)
        retrieved_docs = []
        relevant_hits = 0
        rr = 0.0

        for rank, it in enumerate(retrieved_items, start=1):
            doc_id = it.get("metadata", {}).get("document_id")
            retrieved_docs.append(doc_id)
            if doc_id in expected_docs:
                relevant_hits += 1
                if rr == 0.0:
                    rr = 1.0 / rank

        p_at_k = relevant_hits / top_k if top_k > 0 else 0.0
        r_at_k = (
            len(set(retrieved_docs).intersection(expected_docs)) / len(expected_docs)
            if expected_docs
            else 0.0
        )

        return {
            "query_id": qid,
            "query_type": q_type,
            "mode": mode,
            "is_ood_expected": False,
            "expected_rejected": False,
            "expected_status": expected_status,
            "actual_status": actual_status,
            "status_exact_match": actual_status == expected_status,
            "is_ood_predicted": res["is_out_of_domain"],
            "rejected_predicted": actual_rejected,
            "relevant_hits": relevant_hits,
            "precision_at_k": round(p_at_k, 4),
            "recall_at_k": round(r_at_k, 4),
            "mrr": round(rr, 4),
            "top_similarity": res.get("top_similarity", 0.0),
            "latency_ms": res.get("latency_ms", 0.0),
            "retrieved_doc_ids": retrieved_docs,
        }

    def run_benchmark(
        self,
        modes: Optional[List[str]] = None,
        top_k: int = 5,
        queries: Optional[List[Dict[str, Any]]] = None,
        enable_substance_gate: bool = True,
        save_results: bool = True,
    ) -> Dict[str, Any]:
        """
        Menjalankan benchmark lengkap untuk mode 'dense', 'bm25', dan 'hybrid'.
        """
        if modes is None:
            modes = ["dense", "bm25", "hybrid"]
        eval_queries = queries or BENCHMARK_QUERIES

        BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
        benchmark_results = {}

        for mode in modes:
            mode_evals = []
            in_domain_p: List[float] = []
            in_domain_r: List[float] = []
            in_domain_mrr: List[float] = []
            latencies: List[float] = []
            ood_success = 0
            ood_total = 0
            rej_success = 0
            rej_total = 0
            status_matches = 0
            zero_leakage_all = True

            by_type: Dict[str, List[Dict[str, Any]]] = {}

            for q in eval_queries:
                eval_res = self.evaluate_query(
                    q,
                    mode=mode,
                    top_k=top_k,
                    enable_substance_gate=enable_substance_gate,
                )
                mode_evals.append(eval_res)
                latencies.append(eval_res["latency_ms"])
                by_type.setdefault(eval_res["query_type"], []).append(eval_res)

                if eval_res["status_exact_match"]:
                    status_matches += 1

                if eval_res["expected_rejected"]:
                    rej_total += 1
                    if not eval_res.get("zero_leakage", False):
                        zero_leakage_all = False
                    if eval_res.get("correct_rejection"):
                        rej_success += 1
                    if eval_res["is_ood_expected"]:
                        ood_total += 1
                        if eval_res.get("correct_rejection"):
                            ood_success += 1
                else:
                    in_domain_p.append(eval_res["precision_at_k"])
                    in_domain_r.append(eval_res["recall_at_k"])
                    in_domain_mrr.append(eval_res["mrr"])

            avg_p = sum(in_domain_p) / len(in_domain_p) if in_domain_p else 0.0
            avg_r = sum(in_domain_r) / len(in_domain_r) if in_domain_r else 0.0
            avg_mrr = sum(in_domain_mrr) / len(in_domain_mrr) if in_domain_mrr else 0.0
            avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
            ood_rate = (ood_success / ood_total) * 100.0 if ood_total > 0 else 0.0
            safe_rej_rate = (rej_success / rej_total) * 100.0 if rej_total > 0 else 0.0
            status_acc = (
                (status_matches / len(mode_evals)) * 100.0 if mode_evals else 0.0
            )

            type_summary: Dict[str, Dict[str, Any]] = {}
            for qtype, items in by_type.items():
                if items[0]["expected_rejected"]:
                    ok_cnt = sum(1 for x in items if x.get("correct_rejection"))
                    leak_cnt = sum(1 for x in items if not x.get("zero_leakage"))
                    type_summary[qtype] = {
                        "count": len(items),
                        "rejection_rate_percent": round(
                            (ok_cnt / len(items)) * 100.0, 2
                        ),
                        "leaked_queries": leak_cnt,
                    }
                else:
                    type_summary[qtype] = {
                        "count": len(items),
                        "mean_precision_at_5": round(
                            sum(x["precision_at_k"] for x in items) / len(items), 4
                        ),
                        "mean_recall_at_5": round(
                            sum(x["recall_at_k"] for x in items) / len(items), 4
                        ),
                        "mean_mrr": round(sum(x["mrr"] for x in items) / len(items), 4),
                    }

            benchmark_results[mode] = {
                "queries_evaluated": mode_evals,
                "by_query_type": type_summary,
                "summary": {
                    "total_queries": len(mode_evals),
                    "in_domain_queries": len(in_domain_p),
                    "rejection_queries": rej_total,
                    "mean_precision_at_5": round(avg_p, 4),
                    "mean_recall_at_5": round(avg_r, 4),
                    "mean_mrr": round(avg_mrr, 4),
                    "average_latency_ms": round(avg_lat, 2),
                    "ood_rejection_rate_percent": round(ood_rate, 2),
                    "safe_rejection_rate_percent": round(safe_rej_rate, 2),
                    "status_accuracy_percent": round(status_acc, 2),
                    "zero_leakage_verified": zero_leakage_all,
                },
            }

        # Simpan hasil benchmark ke JSON bila diminta
        if save_results:
            output_file = BENCHMARK_DIR / "retrieval_benchmark_results.json"
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(benchmark_results, f, ensure_ascii=False, indent=2)

        return benchmark_results
