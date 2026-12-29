"""
SmartCare Logistics - Sub-tahap 3B: Grounding Verifier & Verified Evidence Store.

Menyediakan validasi programatik yang deterministik untuk mencegah halusinasi,
memvalidasi sitasi dokumen & nomor halaman secara ketat, mendeteksi kueri near-OOD
yang lolos threshold similarity (seperti kasus Permenkes 74/2016 tentang gaji/tunjangan),
serta memisahkan sumber Knowledge Base M3 dari data simulasi SQLite dan hasil algoritma M1/M2.

CATATAN KETERBATASAN:
Pemeriksaan kecukupan substansi bukti pada Sub-tahap 3B bersifat deterministik
(berbasis analisis istilah inti, target pertanyaan, dan ekspansi konsep domain
konservatif) agar dapat diuji secara otonom tanpa panggilan Gemini API. Pada Sub-tahap 3C,
evaluasi semantik oleh Gemini 2.5 Flash akan melengkapi — bukan menggantikan —
gerbang verifikasi programatik di modul ini.
"""

import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

# Status keputusan grounding
STATUS_GROUNDED = "GROUNDED"
STATUS_INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
STATUS_OUT_OF_DOMAIN = "OUT_OF_DOMAIN"
STATUS_INVALID_CITATION = "INVALID_CITATION"
STATUS_INVALID_EVIDENCE = "INVALID_EVIDENCE"
STATUS_SIMULATION_DATA = "SIMULATION_DATA"

# Jenis sumber informasi
SOURCE_KNOWLEDGE_BASE = "KNOWLEDGE_BASE"
SOURCE_OPERATIONAL_DB = "OPERATIONAL_DATABASE"
SOURCE_ALGORITHM = "ALGORITHM_COMPUTATION"
SOURCE_UNKNOWN = "UNKNOWN"

# Pengelompokan tool MCP berdasarkan sumber informasi
KNOWLEDGE_BASE_TOOLS = frozenset({"search_policy_knowledge_base"})
OPERATIONAL_DB_TOOLS = frozenset(
    {
        "check_inventory_stock",
        "get_shipment_status",
        "create_distribution_order",
    }
)
ALGORITHM_TOOLS = frozenset(
    {
        "optimize_delivery_route",
        "allocate_coldchain_fleet",
    }
)

OPERATIONAL_SIMULATION_LABEL = (
    "DATA SIMULASI — Informasi fasilitas, inventaris, kendaraan, dan pengiriman berasal dari "
    "database operasional simulasi proyek SmartCare Logistics wilayah Toba, bukan data operasional "
    "fasilitas kesehatan yang sebenarnya."
)
ALGORITHM_SIMULATION_LABEL = (
    "KOMPUTASI ALGORITMA (DATA SIMULASI) — Hasil diperoleh dari perhitungan deterministik "
    "algoritma graf M1 / CSP solver M2 berdasarkan parameter dan data simulasi proyek "
    "SmartCare Logistics wilayah Toba."
)

# Stopwords bahasa Indonesia/umum + kata tanya yang tidak membawa substansi topik
_STOPWORDS = frozenset(
    {
        "apa",
        "apakah",
        "berapa",
        "bagaimana",
        "siapa",
        "kapan",
        "dimana",
        "mana",
        "mengapa",
        "yang",
        "dan",
        "atau",
        "di",
        "ke",
        "dari",
        "untuk",
        "pada",
        "dengan",
        "dalam",
        "oleh",
        "adalah",
        "merupakan",
        "yaitu",
        "yakni",
        "sebagai",
        "tersebut",
        "ini",
        "itu",
        "saja",
        "pun",
        "agar",
        "supaya",
        "bila",
        "jika",
        "saat",
        "ketika",
        "serta",
        "tentang",
        "menurut",
        "berdasarkan",
        "sesuai",
        "bagi",
        "para",
        "antara",
        "atau",
        "dapat",
        "harus",
        "wajib",
        "boleh",
        "tidak",
        "bukan",
        "belum",
        "sudah",
        "telah",
        "akan",
        "bisa",
        "ada",
        "hal",
        "jenis",
        "cara",
        "salah",
        "satu",
        "dua",
        "tiga",
        "semua",
        "seluruh",
        "lain",
        "lainnya",
        "arti",
        "maksud",
        "makna",
        "pengertian",
        "definisi",
    }
)

# Kata judul/boilerplate regulasi & entitas geografis lokal Toba yang sering muncul meski inti pertanyaan tidak terjawab
_REGULATORY_BOILERPLATE_TERMS = frozenset(
    {
        "permenkes",
        "peraturan",
        "menteri",
        "kesehatan",
        "republik",
        "indonesia",
        "keputusan",
        "pedoman",
        "modul",
        "pelatihan",
        "rencana",
        "aksi",
        "kegiatan",
        "direktorat",
        "standar",
        "pelayanan",
        "kefarmasian",
        "imunisasi",
        "puskesmas",
        "fasyankes",
        "faskes",
        "apoteker",
        "pengelola",
        "program",
        "nasional",
        "daerah",
        "kabupaten",
        "provinsi",
        "pusat",
        "nomor",
        "tahun",
        "pasal",
        "ayat",
        "bab",
        "lampiran",
        "tentang",
        "perubahan",
        "penyelenggaraan",
        "pengelolaan",
        "toba",
        "balige",
        "porsea",
        "laguboti",
        "soposurung",
        "parsoburan",
        "tandang",
        "buhit",
        "hkbp",
        "pasar",
    }
)

# Kata aspek spesifik yang menuntut kecocokan konsep nyata di excerpt (konservatif bila absen)
_STRICT_GAP_ASPECTS: Tuple[frozenset, ...] = (
    frozenset(
        {
            "gaji",
            "tunjangan",
            "upah",
            "honorarium",
            "insentif",
            "penghasilan",
            "besaran gaji",
        }
    ),
    frozenset({"dosis", "takaran", "miligram", "mg"}),
    frozenset({"diagnosa", "diagnosis", "mendiagnosis", "gejala", "terapi"}),
    frozenset({"jadwal", "jam", "praktik", "praktek", "poli", "poliklinik"}),
    frozenset({"tarif", "ongkos", "tiket", "harga", "biaya", "anggaran"}),
    frozenset({"pidana", "penjara", "kurungan", "kriminal", "hukuman"}),
    frozenset({"denda"}),
    frozenset({"sanksi"}),
    frozenset({"ventilator", "respirator", "intubasi"}),
    frozenset({"icu", "picu", "nicu", "hcu"}),
    frozenset({"rontgen", "radiologi", "xray", "ct-scan", "mri", "usg"}),
    frozenset({"operasi", "bedah", "pembedahan", "anestesi"}),
)

# Sinonim domain logistik kesehatan & rantai dingin yang terukur untuk kueri parafrasa/sinonim
_DOMAIN_CONCEPT_GROUPS: Tuple[frozenset, ...] = (
    frozenset({"suhu", "temperatur", "derajat", "°c", "kisaran", "rentang", "celsius"}),
    frozenset({"beku", "pembekuan", "freeze", "sensitif", "rentan"}),
    frozenset({"dingin", "rantai", "cold", "chain", "pendingin", "pendinginan"}),
    frozenset({"simpan", "penyimpanan", "menyimpan", "disimpan", "peyimpan", "tempat"}),
    frozenset(
        {
            "lemari",
            "kulkas",
            "refrigerator",
            "freezer",
            "chiller",
            "room",
            "kotak",
            "box",
            "insulasi",
            "carrier",
        }
    ),
    frozenset({"vaksin", "imunisasi"}),
    frozenset({"darah", "kantong", "transfusi"}),
    frozenset(
        {
            "distribusi",
            "pendistribusian",
            "kirim",
            "pengiriman",
            "transportasi",
            "bawa",
            "pembawa",
        }
    ),
    frozenset({"pengepakan", "kemasan", "packing", "pak"}),
    frozenset(
        {
            "perubahan",
            "revisi",
            "ubah",
            "ketentuan",
            "aturan",
            "syarat",
            "persyaratan",
            "prosedur",
        }
    ),
    frozenset({"regulasi", "peraturan", "permenkes", "pmk"}),
)


class GroundingError(ValueError):
    """Base exception untuk kesalahan verifikasi grounding atau evidence."""


class InvalidEvidenceError(GroundingError):
    """Dilempar ketika metadata atau isi evidence tidak valid atau tidak lengkap."""


class SessionMismatchError(GroundingError):
    """Dilempar ketika sitasi atau evidence berasal dari sesi yang berbeda."""


def _tokenize_terms(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9°]+", (text or "").lower())


def _normalize_stem(token: str) -> str:
    """Normalisasi ringan awalan/akhiran kata bahasa Indonesia tanpa mengubah makna dasar."""
    t = token.lower()
    if len(t) <= 4 or t.isdigit():
        return t
    for suffix in ("nya", "kan", "an"):
        if t.endswith(suffix) and len(t) - len(suffix) >= 4:
            t = t[: -len(suffix)]
            break
    for prefix in (
        "peny",
        "peng",
        "pem",
        "pen",
        "men",
        "mem",
        "meng",
        "per",
        "ter",
        "ber",
        "di",
    ):
        if t.startswith(prefix) and len(t) - len(prefix) >= 4:
            t = t[len(prefix) :]
            break
    return t


def _expand_token_variants(token: str) -> Set[str]:
    variants: Set[str] = {token, _normalize_stem(token)}
    for group in _DOMAIN_CONCEPT_GROUPS:
        if token in group or _normalize_stem(token) in group:
            variants.update(group)
    return variants


@dataclass(frozen=True)
class VerifiedEvidence:
    """Satu unit bukti hasil retrieval Knowledge Base yang telah lolos validasi metadata."""

    session_id: str
    chunk_id: str
    document_id: str
    document_name: str
    document_title: str
    page_number: int
    excerpt: str
    retrieval_score: Optional[float] = None
    dense_similarity: Optional[float] = None
    bm25_score: Optional[float] = None
    source_tool: str = "search_policy_knowledge_base"

    def to_citation_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "document_title": self.document_title,
            "page_number": self.page_number,
            "retrieval_score": self.retrieval_score,
            "dense_similarity": self.dense_similarity,
            "bm25_score": self.bm25_score,
            "excerpt": self.excerpt,
        }


class VerifiedEvidenceStore:
    """
    Penyimpanan evidence per sesi yang menjamin seluruh sitasi berasal dari
    hasil retrieval aktual sesi berjalan dan menolak metadata tidak lengkap.
    """

    def __init__(self, session_id: Optional[str] = None) -> None:
        sid = (session_id or uuid.uuid4().hex).strip()
        if not sid:
            raise InvalidEvidenceError("session_id tidak boleh kosong.")
        self.session_id: str = sid
        self._by_chunk_id: Dict[str, VerifiedEvidence] = {}

    def _assert_session(self, session_id: Optional[str]) -> None:
        if session_id is not None and session_id.strip() != self.session_id:
            raise SessionMismatchError(
                f"Sitasi atau evidence berasal dari sesi berbeda ('{session_id}' != '{self.session_id}')."
            )

    @staticmethod
    def _coerce_float(val: Any) -> Optional[float]:
        if val is None or isinstance(val, bool):
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    def _parse_raw_item(
        self, raw: Dict[str, Any], *, source_tool: str = "search_policy_knowledge_base"
    ) -> VerifiedEvidence:
        if not isinstance(raw, dict):
            raise InvalidEvidenceError("Item evidence harus berupa dictionary.")

        # Cegah penyimpanan field sensitif (API key/token)
        forbidden_keys = {
            k for k in raw if "api_key" in str(k).lower() or "secret" in str(k).lower()
        }
        if forbidden_keys:
            raise InvalidEvidenceError(
                f"Evidence tidak boleh mengandung field sensitif: {sorted(forbidden_keys)}."
            )

        meta = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}

        chunk_id = str(raw.get("chunk_id") or "").strip()
        doc_id = str(raw.get("document_id") or meta.get("document_id") or "").strip()
        doc_name = str(
            raw.get("document_name")
            or meta.get("file_name")
            or meta.get("source")
            or ""
        ).strip()
        doc_title = str(raw.get("document_title") or meta.get("title") or "").strip()
        excerpt = str(raw.get("excerpt") or raw.get("text") or "").strip()

        raw_page = raw.get("page_number")
        if raw_page is None:
            raw_page = meta.get("page_number")
        if raw_page is None:
            raw_page = meta.get("page_start")

        if not chunk_id:
            raise InvalidEvidenceError(
                "Metadata evidence wajib memiliki 'chunk_id' yang valid."
            )
        if not doc_id or doc_id.upper() == "UNKNOWN":
            raise InvalidEvidenceError(
                "Metadata evidence wajib memiliki 'document_id' yang valid."
            )
        if not doc_name or doc_name.upper() == "UNKNOWN":
            raise InvalidEvidenceError(
                "Metadata evidence wajib memiliki 'document_name' yang valid."
            )
        if isinstance(raw_page, bool) or raw_page is None:
            raise InvalidEvidenceError(
                "Metadata evidence wajib memiliki 'page_number' bilangan bulat >= 1."
            )
        try:
            page_num = int(raw_page)
        except (TypeError, ValueError) as exc:
            raise InvalidEvidenceError(
                "Nilai 'page_number' pada evidence bukan bilangan bulat valid."
            ) from exc
        if page_num < 1:
            raise InvalidEvidenceError("Nilai 'page_number' pada evidence harus >= 1.")
        if not excerpt:
            raise InvalidEvidenceError(
                "Evidence wajib memiliki teks 'excerpt' yang tidak kosong."
            )

        retrieval_score = self._coerce_float(raw.get("retrieval_score"))
        if retrieval_score is None:
            retrieval_score = self._coerce_float(raw.get("rrf_score"))
        dense_sim = self._coerce_float(raw.get("dense_similarity"))
        if dense_sim is None:
            dense_sim = self._coerce_float(raw.get("similarity"))
        bm25_score = self._coerce_float(raw.get("bm25_score"))

        return VerifiedEvidence(
            session_id=self.session_id,
            chunk_id=chunk_id,
            document_id=doc_id,
            document_name=doc_name,
            document_title=doc_title,
            page_number=page_num,
            excerpt=excerpt,
            retrieval_score=retrieval_score,
            dense_similarity=dense_sim,
            bm25_score=bm25_score,
            source_tool=source_tool,
        )

    def parse_candidate(
        self,
        raw_evidence: Dict[str, Any],
        *,
        session_id: Optional[str] = None,
        source_tool: str = "search_policy_knowledge_base",
    ) -> VerifiedEvidence:
        """
        Memvalidasi metadata dan sesi kandidat evidence tanpa langsung menyimpannya ke store.
        Dipakai sebagai tahap staging sebelum lolos pemeriksaan kecukupan substansi.
        """
        self._assert_session(session_id)
        return self._parse_raw_item(raw_evidence, source_tool=source_tool)

    def add_evidence(
        self,
        raw_evidence: Dict[str, Any],
        *,
        session_id: Optional[str] = None,
        source_tool: str = "search_policy_knowledge_base",
    ) -> VerifiedEvidence:
        """
        Memvalidasi dan mendaftarkan satu item evidence terverifikasi untuk sesi aktif.
        Menolak duplikasi `chunk_id` tanpa menggandakan entri.
        """
        parsed = self.parse_candidate(
            raw_evidence,
            session_id=session_id,
            source_tool=source_tool,
        )
        return self.commit_verified_item(parsed, session_id=session_id)

    def commit_verified_item(
        self,
        evidence: VerifiedEvidence,
        *,
        session_id: Optional[str] = None,
    ) -> VerifiedEvidence:
        """
        Mendaftarkan objek `VerifiedEvidence` yang sudah tervalidasi struktur & kecukupannya
        ke dalam registry resmi sesi aktif.
        """
        self._assert_session(session_id)
        self._assert_session(evidence.session_id)
        if evidence.chunk_id not in self._by_chunk_id:
            self._by_chunk_id[evidence.chunk_id] = evidence
        return self._by_chunk_id[evidence.chunk_id]

    def add_many(
        self,
        items: Iterable[Dict[str, Any]],
        *,
        session_id: Optional[str] = None,
        source_tool: str = "search_policy_knowledge_base",
    ) -> List[VerifiedEvidence]:
        """Menambahkan beberapa item evidence secara ketat (menolak jika ada item invalid)."""
        self._assert_session(session_id)
        added: List[VerifiedEvidence] = []
        seen_batch: Set[str] = set()
        for raw in items:
            ev = self.add_evidence(raw, session_id=session_id, source_tool=source_tool)
            if ev.chunk_id not in seen_batch:
                seen_batch.add(ev.chunk_id)
                added.append(ev)
        return added

    def get_by_chunk_id(
        self,
        chunk_id: str,
        *,
        session_id: Optional[str] = None,
    ) -> Optional[VerifiedEvidence]:
        """Mengambil evidence berdasarkan `chunk_id` hanya untuk sesi yang cocok."""
        self._assert_session(session_id)
        key = (chunk_id or "").strip()
        if not key:
            return None
        return self._by_chunk_id.get(key)

    def list_evidence(
        self, *, session_id: Optional[str] = None
    ) -> List[VerifiedEvidence]:
        """Mengembalikan seluruh evidence terverifikasi pada sesi aktif."""
        self._assert_session(session_id)
        return list(self._by_chunk_id.values())

    def evidence_ids(self, *, session_id: Optional[str] = None) -> List[str]:
        self._assert_session(session_id)
        return list(self._by_chunk_id.keys())

    def count(self) -> int:
        return len(self._by_chunk_id)

    def clear(self) -> None:
        """Membersihkan seluruh bukti sesi ketika sesi berakhir."""
        self._by_chunk_id.clear()


@dataclass(frozen=True)
class GroundingResult:
    """Struktur hasil verifikasi grounding yang konsisten untuk dikonsumsi ReAct Agent."""

    status: str
    is_grounded: bool
    is_sufficient: bool
    verified_citations: List[Dict[str, Any]]
    evidence_ids: List[str]
    rejection_reason: Optional[str]
    source_type: str
    simulation_label: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "is_grounded": self.is_grounded,
            "is_sufficient": self.is_sufficient,
            "verified_citations": self.verified_citations,
            "evidence_ids": self.evidence_ids,
            "rejection_reason": self.rejection_reason,
            "source_type": self.source_type,
            "simulation_label": self.simulation_label,
            "details": self.details,
        }


class GroundingVerifier:
    """
    Evaluator grounding untuk memverifikasi kelengkapan evidence, keabsahan sitasi,
    kecukupan substansi terhadap pertanyaan (termasuk mitigasi near-OOD), dan pemisahan
    sumber Knowledge Base vs data simulasi SQLite / algoritma M1-M2.
    """

    def __init__(self, evidence_store: Optional[VerifiedEvidenceStore] = None) -> None:
        self.store = evidence_store or VerifiedEvidenceStore()

    @staticmethod
    def _unwrap_mcp_payload(
        tool_result: Dict[str, Any],
    ) -> Tuple[bool, Optional[str], Dict[str, Any]]:
        """
        Menormalisasi baik wrapper `MCPToolBridge.call_tool()` maupun payload langsung
        dari `search_policy_knowledge_base` / `KnowledgeBaseRetriever`.
        """
        if not isinstance(tool_result, dict):
            return False, "Hasil tool bukan dictionary JSON yang valid.", {}

        if "is_error" in tool_result and "data" in tool_result:
            if tool_result.get("is_error") or tool_result.get("transport_error"):
                return (
                    False,
                    str(tool_result.get("message") or "Pemanggilan MCP tool gagal."),
                    {},
                )
            inner = tool_result.get("data")
            if not isinstance(inner, dict):
                return False, "Payload `data` hasil MCP tool bukan dictionary.", {}
            return True, None, inner

        return True, None, tool_result

    @staticmethod
    def _extract_focus_terms(query: str) -> Tuple[List[str], List[str]]:
        """
        Memisahkan kata tanya menjadi:
        - `substantive_terms`: kata isi bermakna di luar stopwords & boilerplate regulasi.
        - `anchor_terms`: kata non-stopword termasuk boilerplate bila seluruh query hanya berisi boilerplate.
        """
        tokens = _tokenize_terms(query)
        anchor_terms = [
            t for t in tokens if t not in _STOPWORDS and (len(t) >= 2 or t.isdigit())
        ]
        substantive_terms = [
            t
            for t in anchor_terms
            if t not in _REGULATORY_BOILERPLATE_TERMS
            and not (t.isdigit() and len(t) == 4)
        ]
        # Buang nomor regulasi singkat (mis. "74" setelah "nomor"/"permenkes") agar tidak mengaburkan fokus inti
        filtered_substantive: List[str] = []
        for idx, tok in enumerate(tokens):
            if tok not in substantive_terms:
                continue
            prev_tok = tokens[idx - 1] if idx > 0 else ""
            if tok.isdigit() and prev_tok in {
                "permenkes",
                "nomor",
                "no",
                "pasal",
                "ayat",
                "bab",
                "uu",
                "pmk",
            }:
                continue
            filtered_substantive.append(tok)
        return filtered_substantive, anchor_terms

    @classmethod
    def check_evidence_sufficiency(
        cls,
        query: Optional[str],
        evidences: List[VerifiedEvidence],
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Memeriksa kecukupan substansi kumpulan excerpt terhadap pertanyaan pengguna secara deterministik.
        Mengatasi kasus near-OOD (mis. gaji/tunjangan apoteker Permenkes 74/2016) di mana judul regulasi
        memiliki similarity tinggi padahal aspek inti pertanyaan tidak ada dalam excerpt.
        """
        if not evidences:
            return (
                False,
                "Tidak ada evidence terverifikasi untuk dievaluasi.",
                {"matched_terms": [], "missing_terms": []},
            )

        if query is None or not query.strip():
            # Bila tidak ada query pembanding, tetap tolak secara konservatif apabila diminta verifikasi kecukupan
            return (
                False,
                "Pertanyaan pengguna kosong sehingga kecukupan bukti tidak dapat diverifikasi.",
                {
                    "matched_terms": [],
                    "missing_terms": [],
                },
            )

        combined_corpus_tokens: Set[str] = set()
        for ev in evidences:
            for tok in _tokenize_terms(ev.excerpt):
                combined_corpus_tokens.add(tok)
                combined_corpus_tokens.add(_normalize_stem(tok))
        combined_text_lower = " ".join(ev.excerpt.lower() for ev in evidences)

        substantive_terms, anchor_terms = cls._extract_focus_terms(query)
        if not substantive_terms:
            # Query sangat ambigu/underspecified (mis. hanya "standar puskesmas") -> konservatif tolak
            return (
                False,
                (
                    "Pertanyaan terlalu umum/ambigu dan tidak memuat aspek topik spesifik yang dapat diverifikasi pada excerpt."
                ),
                {
                    "substantive_terms": [],
                    "anchor_terms": anchor_terms,
                    "coverage": 0.0,
                },
            )

        # 1. Cek aspek kritis (mis. gaji, tunjangan, dosis, diagnosa, jadwal, tarif, sanksi)
        missing_strict_aspects: List[str] = []
        for term in substantive_terms:
            stem = _normalize_stem(term)
            for aspect_family in _STRICT_GAP_ASPECTS:
                if term in aspect_family or stem in aspect_family:
                    if not any(
                        (cand in combined_corpus_tokens or cand in combined_text_lower)
                        for cand in aspect_family
                    ):
                        missing_strict_aspects.append(term)
                    break

        if missing_strict_aspects:
            return (
                False,
                (
                    "Excerpt dokumen tidak memuat informasi mengenai aspek inti yang ditanyakan "
                    f"({', '.join(dict.fromkeys(missing_strict_aspects))}), meskipun mungkin merujuk regulasi yang sama."
                ),
                {
                    "substantive_terms": substantive_terms,
                    "matched_terms": [],
                    "missing_terms": list(dict.fromkeys(missing_strict_aspects)),
                    "coverage": 0.0,
                },
            )

        # 2. Evaluasi cakupan istilah substantif di seluruh excerpt
        matched_terms: List[str] = []
        missing_terms: List[str] = []
        for term in dict.fromkeys(substantive_terms):
            variants = _expand_token_variants(term)
            if any(
                (
                    v in combined_corpus_tokens
                    or (len(v) >= 4 and v in combined_text_lower)
                )
                for v in variants
            ):
                matched_terms.append(term)
            else:
                missing_terms.append(term)

        unique_count = len(matched_terms) + len(missing_terms)
        coverage = (len(matched_terms) / unique_count) if unique_count else 0.0

        # Aturan konservatif:
        # - Untuk query singkat (1-2 konsep inti), minimal cakupan >= 0.50 (dan minimal 1 konsep cocok)
        # - Untuk query panjang (>= 3 konsep inti), minimal 2 konsep cocok dan cakupan >= 0.40
        if unique_count <= 2:
            sufficient = (len(matched_terms) >= 1) and (coverage >= 0.50)
        else:
            sufficient = (len(matched_terms) >= 2) and (coverage >= 0.40)
        if not sufficient:
            reason = (
                "Bukti dalam excerpt belum cukup menjawab substansi pertanyaan secara langsung "
                f"(cakupan konsep inti {len(matched_terms)}/{unique_count}; konsep belum ditemukan: "
                f"{', '.join(missing_terms)})."
            )
            return (
                False,
                reason,
                {
                    "substantive_terms": substantive_terms,
                    "matched_terms": matched_terms,
                    "missing_terms": missing_terms,
                    "coverage": round(coverage, 3),
                },
            )

        return (
            True,
            "Bukti excerpt mendukung aspek inti pertanyaan.",
            {
                "substantive_terms": substantive_terms,
                "matched_terms": matched_terms,
                "missing_terms": missing_terms,
                "coverage": round(coverage, 3),
            },
        )

    def verify_rag_evidence(
        self,
        *,
        query: str,
        rag_payload: Dict[str, Any],
        session_id: Optional[str] = None,
    ) -> GroundingResult:
        """
        Memverifikasi output `search_policy_knowledge_base` (atau retriever M3) dengan
        siklus integritas 3 tahap:
        1. Validasi sesi, status (`OUT_OF_DOMAIN`, `NO_EVIDENCE`, `OK`), dan flag `rejected`.
        2. Staging & validasi metadata tiap kandidat (`parse_candidate`) tanpa mengotori `VerifiedEvidenceStore`.
        3. Evaluasi kecukupan substansi excerpt (`check_evidence_sufficiency`).
           HANYA jika lolos kecukupan substansi, evidence di-commit ke `VerifiedEvidenceStore`.
           Jika gagal (`INSUFFICIENT_EVIDENCE`), store tidak diubah dan bukti sah sebelumnya tetap aman.
        """
        try:
            self.store._assert_session(session_id)
        except SessionMismatchError as exc:
            return GroundingResult(
                status=STATUS_INVALID_CITATION,
                is_grounded=False,
                is_sufficient=False,
                verified_citations=[],
                evidence_ids=[],
                rejection_reason=str(exc),
                source_type=SOURCE_KNOWLEDGE_BASE,
            )

        ok_unwrap, unwrap_err, payload = self._unwrap_mcp_payload(rag_payload)
        if not ok_unwrap:
            return GroundingResult(
                status=STATUS_INVALID_EVIDENCE,
                is_grounded=False,
                is_sufficient=False,
                verified_citations=[],
                evidence_ids=[],
                rejection_reason=unwrap_err,
                source_type=SOURCE_KNOWLEDGE_BASE,
            )

        raw_status = str(payload.get("status") or "").strip().upper()
        rejected_flag = bool(payload.get("rejected", False))
        is_ood_flag = bool(payload.get("is_out_of_domain", False))

        if raw_status == "OUT_OF_DOMAIN" or is_ood_flag:
            return GroundingResult(
                status=STATUS_OUT_OF_DOMAIN,
                is_grounded=False,
                is_sufficient=False,
                verified_citations=[],
                evidence_ids=[],
                rejection_reason=str(
                    payload.get("message")
                    or payload.get("rejection_reason")
                    or "Pertanyaan berada di luar domain korpus SmartCare Logistics."
                ),
                source_type=SOURCE_KNOWLEDGE_BASE,
                details={"retrieval_status": raw_status or "OUT_OF_DOMAIN"},
            )

        if raw_status == "NO_EVIDENCE" or rejected_flag:
            return GroundingResult(
                status=STATUS_INSUFFICIENT_EVIDENCE,
                is_grounded=False,
                is_sufficient=False,
                verified_citations=[],
                evidence_ids=[],
                rejection_reason=str(
                    payload.get("message")
                    or payload.get("rejection_reason")
                    or "Bukti relevan tidak cukup ditemukan pada Knowledge Base."
                ),
                source_type=SOURCE_KNOWLEDGE_BASE,
                details={"retrieval_status": raw_status or "NO_EVIDENCE"},
            )

        if raw_status != "OK":
            return GroundingResult(
                status=STATUS_INVALID_EVIDENCE,
                is_grounded=False,
                is_sufficient=False,
                verified_citations=[],
                evidence_ids=[],
                rejection_reason=f"Status retrieval tidak valid atau tidak dikenal: '{raw_status or '<empty>'}'.",
                source_type=SOURCE_KNOWLEDGE_BASE,
            )

        # Ekstrak daftar citations (dari MCP Server) atau results (dari retriever langsung)
        if "citations" in payload and isinstance(payload["citations"], list):
            raw_items = payload["citations"]
        elif "results" in payload and isinstance(payload["results"], list):
            raw_items = payload["results"]
        else:
            return GroundingResult(
                status=STATUS_INVALID_EVIDENCE,
                is_grounded=False,
                is_sufficient=False,
                verified_citations=[],
                evidence_ids=[],
                rejection_reason="Payload retrieval berstatus OK tidak menyertakan daftar `citations` atau `results`.",
                source_type=SOURCE_KNOWLEDGE_BASE,
            )

        if not raw_items:
            return GroundingResult(
                status=STATUS_INVALID_EVIDENCE,
                is_grounded=False,
                is_sufficient=False,
                verified_citations=[],
                evidence_ids=[],
                rejection_reason="Hasil retrieval berstatus OK tetapi daftar bukti kosong.",
                source_type=SOURCE_KNOWLEDGE_BASE,
            )

        # Tahap 2: Staging kandidat tervalidasi struktur tanpa langsung memasukkannya ke store
        staged_candidates: List[VerifiedEvidence] = []
        staged_chunk_ids: Set[str] = set()
        invalid_errors: List[str] = []
        for idx, item in enumerate(raw_items):
            try:
                candidate = self.store.parse_candidate(item, session_id=session_id)
                if candidate.chunk_id not in staged_chunk_ids:
                    staged_chunk_ids.add(candidate.chunk_id)
                    staged_candidates.append(candidate)
            except InvalidEvidenceError as exc:
                invalid_errors.append(f"Item[{idx}]: {exc}")

        if not staged_candidates:
            return GroundingResult(
                status=STATUS_INVALID_EVIDENCE,
                is_grounded=False,
                is_sufficient=False,
                verified_citations=[],
                evidence_ids=[],
                rejection_reason="; ".join(invalid_errors)
                or "Seluruh bukti gagal validasi metadata.",
                source_type=SOURCE_KNOWLEDGE_BASE,
                details={"invalid_items": invalid_errors},
            )

        # Tahap 3: Evaluasi kecukupan substansi bukti SEBELUM registrasi ke VerifiedEvidenceStore
        is_sufficient, suff_reason, suff_details = self.check_evidence_sufficiency(
            query, staged_candidates
        )
        if invalid_errors:
            suff_details["ignored_invalid_items"] = invalid_errors

        if not is_sufficient:
            suff_details["rejected_candidate_ids"] = [
                ev.chunk_id for ev in staged_candidates
            ]
            return GroundingResult(
                status=STATUS_INSUFFICIENT_EVIDENCE,
                is_grounded=False,
                is_sufficient=False,
                verified_citations=[],
                evidence_ids=[],
                rejection_reason=suff_reason,
                source_type=SOURCE_KNOWLEDGE_BASE,
                details=suff_details,
            )

        # Hanya evidence yang lolos struktur DAN kecukupan substansi yang masuk VerifiedEvidenceStore
        committed_evidences: List[VerifiedEvidence] = [
            self.store.commit_verified_item(ev, session_id=session_id)
            for ev in staged_candidates
        ]

        return GroundingResult(
            status=STATUS_GROUNDED,
            is_grounded=True,
            is_sufficient=True,
            verified_citations=[ev.to_citation_dict() for ev in committed_evidences],
            evidence_ids=[ev.chunk_id for ev in committed_evidences],
            rejection_reason=None,
            source_type=SOURCE_KNOWLEDGE_BASE,
            details=suff_details,
        )

    def validate_citations(
        self,
        claimed_citations: List[Dict[str, Any]],
        *,
        session_id: Optional[str] = None,
    ) -> GroundingResult:
        """
        Memvalidasi daftar sitasi yang akan ditampilkan pada jawaban akhir terhadap
        `VerifiedEvidenceStore` sesi aktif (mencegah dokumen/halaman fiktif atau lintas sesi).
        """
        try:
            self.store._assert_session(session_id)
        except SessionMismatchError as exc:
            return GroundingResult(
                status=STATUS_INVALID_CITATION,
                is_grounded=False,
                is_sufficient=False,
                verified_citations=[],
                evidence_ids=[],
                rejection_reason=str(exc),
                source_type=SOURCE_KNOWLEDGE_BASE,
            )

        if not isinstance(claimed_citations, list) or not claimed_citations:
            return GroundingResult(
                status=STATUS_INVALID_CITATION,
                is_grounded=False,
                is_sufficient=False,
                verified_citations=[],
                evidence_ids=[],
                rejection_reason="Daftar sitasi tidak boleh kosong saat memvalidasi jawaban berbasis dokumen.",
                source_type=SOURCE_KNOWLEDGE_BASE,
            )

        verified_list: List[Dict[str, Any]] = []
        seen_chunk_ids: Set[str] = set()
        errors: List[str] = []

        for idx, claim in enumerate(claimed_citations):
            if not isinstance(claim, dict):
                errors.append(f"Sitasi[{idx}] bukan dictionary.")
                continue

            cid = str(claim.get("chunk_id") or "").strip()
            claimed_doc_id = str(claim.get("document_id") or "").strip()
            claimed_doc_name = str(claim.get("document_name") or "").strip()
            claimed_page = claim.get("page_number")

            stored = (
                self.store.get_by_chunk_id(cid, session_id=session_id) if cid else None
            )
            if stored is None:
                errors.append(
                    f"Sitasi[{idx}] merujuk chunk_id '{cid or '<kosong>'}' yang tidak terdaftar pada sesi aktif."
                )
                continue

            if not claimed_doc_id or claimed_doc_id != stored.document_id:
                errors.append(
                    f"Sitasi[{idx}] memiliki document_id tidak cocok ('{claimed_doc_id}' != '{stored.document_id}')."
                )
                continue

            if claimed_doc_name and claimed_doc_name != stored.document_name:
                errors.append(
                    f"Sitasi[{idx}] memiliki document_name tidak cocok ('{claimed_doc_name}' != '{stored.document_name}')."
                )
                continue

            if isinstance(claimed_page, bool) or claimed_page is None:
                errors.append(f"Sitasi[{idx}] tidak mencantumkan page_number valid.")
                continue
            try:
                page_int = int(claimed_page)
            except (TypeError, ValueError):
                errors.append(f"Sitasi[{idx}] memiliki page_number non-numerik.")
                continue
            if page_int != stored.page_number:
                errors.append(
                    f"Sitasi[{idx}] memiliki page_number tidak sesuai ({page_int} != {stored.page_number})."
                )
                continue

            if cid not in seen_chunk_ids:
                seen_chunk_ids.add(cid)
                verified_list.append(stored.to_citation_dict())

        if errors:
            return GroundingResult(
                status=STATUS_INVALID_CITATION,
                is_grounded=False,
                is_sufficient=False,
                verified_citations=[],
                evidence_ids=[],
                rejection_reason="; ".join(errors),
                source_type=SOURCE_KNOWLEDGE_BASE,
                details={"citation_errors": errors},
            )

        return GroundingResult(
            status=STATUS_GROUNDED,
            is_grounded=True,
            is_sufficient=True,
            verified_citations=verified_list,
            evidence_ids=[c["chunk_id"] for c in verified_list],
            rejection_reason=None,
            source_type=SOURCE_KNOWLEDGE_BASE,
        )

    def verify_mcp_tool_result(
        self,
        *,
        tool_name: str,
        tool_result: Dict[str, Any],
        query: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> GroundingResult:
        """
        Router verifikasi terpadu yang memisahkan sumber Knowledge Base (M3),
        Operational Database (SQLite simulasi), dan hasil komputasi Algoritma (M1 & M2).
        """
        tname = (tool_name or "").strip()
        if tname in KNOWLEDGE_BASE_TOOLS:
            return self.verify_rag_evidence(
                query=query or "",
                rag_payload=tool_result,
                session_id=session_id,
            )

        if tname in OPERATIONAL_DB_TOOLS:
            ok_unwrap, err_msg, payload = self._unwrap_mcp_payload(tool_result)
            if not ok_unwrap or payload.get("ok") is False:
                return GroundingResult(
                    status=STATUS_INSUFFICIENT_EVIDENCE,
                    is_grounded=False,
                    is_sufficient=False,
                    verified_citations=[],
                    evidence_ids=[],
                    rejection_reason=err_msg
                    or str(
                        payload.get("message")
                        or f"Operasi '{tname}' gagal atau data tidak ditemukan."
                    ),
                    source_type=SOURCE_OPERATIONAL_DB,
                    simulation_label=OPERATIONAL_SIMULATION_LABEL,
                    details={"error_code": payload.get("error_code")},
                )
            return GroundingResult(
                status=STATUS_SIMULATION_DATA,
                is_grounded=True,
                is_sufficient=True,
                verified_citations=[],
                evidence_ids=[],
                rejection_reason=None,
                source_type=SOURCE_OPERATIONAL_DB,
                simulation_label=OPERATIONAL_SIMULATION_LABEL,
                details={
                    "tool_name": tname,
                    "is_simulation_data": bool(payload.get("is_simulation_data", True)),
                },
            )

        if tname in ALGORITHM_TOOLS:
            ok_unwrap, err_msg, payload = self._unwrap_mcp_payload(tool_result)
            if not ok_unwrap or payload.get("ok") is False:
                return GroundingResult(
                    status=STATUS_INSUFFICIENT_EVIDENCE,
                    is_grounded=False,
                    is_sufficient=False,
                    verified_citations=[],
                    evidence_ids=[],
                    rejection_reason=err_msg
                    or str(
                        payload.get("message")
                        or f"Komputasi algoritma '{tname}' tidak menghasilkan solusi."
                    ),
                    source_type=SOURCE_ALGORITHM,
                    simulation_label=ALGORITHM_SIMULATION_LABEL,
                    details={"error_code": payload.get("error_code")},
                )
            return GroundingResult(
                status=STATUS_SIMULATION_DATA,
                is_grounded=True,
                is_sufficient=True,
                verified_citations=[],
                evidence_ids=[],
                rejection_reason=None,
                source_type=SOURCE_ALGORITHM,
                simulation_label=ALGORITHM_SIMULATION_LABEL,
                details={
                    "tool_name": tname,
                    "source_module": payload.get("source_module"),
                },
            )

        return GroundingResult(
            status=STATUS_INVALID_EVIDENCE,
            is_grounded=False,
            is_sufficient=False,
            verified_citations=[],
            evidence_ids=[],
            rejection_reason=f"Sumber tool '{tool_name}' tidak dikenal oleh GroundingVerifier.",
            source_type=SOURCE_UNKNOWN,
        )
