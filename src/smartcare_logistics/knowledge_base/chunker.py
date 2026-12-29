"""
Modul Recursive Word-Aware Document Chunker.
Melakukan pemotongan dokumen secara hierarkis (Bab/Pasal -> Paragraf -> Kalimat -> Kata)
dengan mempertahankan konteks regulasi kesehatan, overlap kata, dan metadata penelusuran.
"""

import re
from typing import Any, Callable, Dict, List, Optional


class RecursiveWordChunker:
    """
    Pemotong teks berbasis recursive splitting dengan perhitungan kata (word-aware)
    dan penjagaan batas token (token-safe) agar tidak melebihi batas model embedding.
    Mempertahankan kelengkapan klausa, nomor pasal, nomor halaman, dan trailing text.
    """

    def __init__(
        self,
        chunk_size: int = 300,
        chunk_overlap: int = 50,
        max_tokens: Optional[int] = None,
        token_counter: Optional[Callable[[str], int]] = None,
    ):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap harus lebih kecil daripada chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_tokens = max_tokens
        self.token_counter = token_counter

        # Pola batas judul regulasi (Pasal, BAB, Bagian, Lampiran)
        self.heading_pattern = re.compile(
            r"(?:\n|^)(?=(?:BAB\s+[IVXLCDM]+|Pasal\s+\d+|Bagian\s+[A-Za-z0-9]+|LAMPIRAN(?:\s+[IVXLCDM]+)?)\b)",
            re.IGNORECASE,
        )

        # Pola batas kalimat
        self.sentence_split_pattern = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

    def _within_limits(self, text: str) -> bool:
        """Memeriksa apakah teks memenuhi batas kata dan batas token (jika tersedia)."""
        if len(text.split()) > self.chunk_size:
            return False
        if self.token_counter is not None and self.max_tokens is not None:
            return self.token_counter(text) <= self.max_tokens
        return True

    def _split_into_sections(self, text: str) -> List[str]:
        """Memisahkan teks pada batas heading regulasi (BAB/Pasal/Bagian/Lampiran)."""
        parts = self.heading_pattern.split(text)
        return [p.strip() for p in parts if p and p.strip()]

    def _split_into_paragraphs(self, text: str) -> List[str]:
        """
        Memisahkan teks berdasarkan pergantian paragraf ganda atau pergantian pasal.
        """
        raw_paras = re.split(r"\n\s*\n", text)
        cleaned_paras = [p.strip() for p in raw_paras if p.strip()]
        return cleaned_paras

    def _split_into_sentences(self, paragraph: str) -> List[str]:
        """
        Memisahkan paragraf menjadi kalimat-kalimat.
        """
        sentences = self.sentence_split_pattern.split(paragraph)
        return [s.strip() for s in sentences if s.strip()]

    def _split_words_safe(self, words: List[str]) -> List[List[str]]:
        """
        Memecah daftar kata agar setiap segmen <= chunk_size kata dan <= max_tokens (bila diset).
        Menjamin tidak ada trailing kata yang hilang.
        """
        segments: List[List[str]] = []
        n = len(words)
        start = 0

        while start < n:
            end = min(start + self.chunk_size, n)
            candidate_words = words[start:end]

            # Jika batas token aktif dan terlampaui, perkecil end dengan binary search
            if self.token_counter is not None and self.max_tokens is not None:
                if self.token_counter(" ".join(candidate_words)) > self.max_tokens:
                    lo, hi = start + 1, end
                    best = start + 1
                    while lo <= hi:
                        mid = (lo + hi) // 2
                        if (
                            self.token_counter(" ".join(words[start:mid]))
                            <= self.max_tokens
                        ):
                            best = mid
                            lo = mid + 1
                        else:
                            hi = mid - 1
                    end = max(start + 1, best)
                    candidate_words = words[start:end]

            segments.append(candidate_words)
            if end >= n:
                break

            # Hitung awal segmen berikutnya dengan overlap yang tidak melampaui segmen saat ini
            next_start = max(start + 1, end - self.chunk_overlap)
            start = next_start

        return segments

    def _split_recursive_units(self, text: str) -> List[str]:
        """
        Memecah teks secara hierarkis (Section/Pasal -> Paragraf -> Kalimat -> Kata)
        hingga tiap unit atomik memenuhi batas ukuran kata dan token.
        """
        if self._within_limits(text):
            return [text.strip()]

        units: List[str] = []
        sections = self._split_into_sections(text)
        if len(sections) <= 1:
            sections = self._split_into_paragraphs(text)

        for sec in sections:
            if self._within_limits(sec):
                units.append(sec)
                continue

            paras = self._split_into_paragraphs(sec)
            if len(paras) <= 1:
                paras = self._split_into_sentences(sec)

            for para in paras:
                if self._within_limits(para):
                    units.append(para)
                    continue

                sentences = self._split_into_sentences(para)
                if len(sentences) <= 1:
                    # Fallback ke pemotongan kata yang aman terhadap batas token
                    for w_seg in self._split_words_safe(para.split()):
                        units.append(" ".join(w_seg))
                else:
                    for sent in sentences:
                        if self._within_limits(sent):
                            units.append(sent)
                        else:
                            for w_seg in self._split_words_safe(sent.split()):
                                units.append(" ".join(w_seg))

        return [u for u in units if u.strip()]

    def chunk_page(self, page_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Membuat chunk dari satu halaman dokumen bersih secara hierarkis dengan overlap
        dan jaminan tidak ada trailing chunk yang terbuang.
        """
        raw_text = page_data.get("clean_text") or page_data.get("raw_text", "")
        if not raw_text.strip():
            return []

        doc_meta = page_data.get("metadata", {})
        page_num = page_data.get("page_number", 1)
        doc_id = page_data.get("doc_id", "DOC")

        text_stripped = raw_text.strip()
        words = text_stripped.split()
        total_words = len(words)

        if self._within_limits(text_stripped):
            chunk_obj = {
                "chunk_id": f"{doc_id}_P{page_num:03d}_C001",
                "text": text_stripped,
                "word_count": total_words,
                "char_count": len(text_stripped),
                "metadata": {
                    **doc_meta,
                    "page_start": page_num,
                    "page_end": page_num,
                    "page_number": page_num,
                    "chunk_index": 1,
                    "total_page_chunks": 1,
                    "word_count": total_words,
                },
            }
            return [chunk_obj]

        # Pecah menjadi unit hierarkis, lalu gabungkan unit menjadi chunk dengan overlap kata
        units = self._split_recursive_units(text_stripped)
        chunk_texts: List[str] = []
        current_units: List[str] = []

        for unit in units:
            candidate = "\n\n".join(current_units + [unit]) if current_units else unit
            if current_units and not self._within_limits(candidate):
                chunk_texts.append("\n\n".join(current_units))
                # Ambil overlap kata dari akhir chunk sebelumnya jika masih muat bersama unit baru.
                # Hindari overlap melintasi batas cabang bagan alur ('Cabang (...):') agar dua
                # cabang berbeda tidak bercampur dalam satu chunk.
                prev_words = current_units[-1].split()
                is_branch_boundary = unit.lstrip().startswith("Cabang (")
                if self.chunk_overlap > 0 and prev_words and not is_branch_boundary:
                    overlap_str = " ".join(prev_words[-self.chunk_overlap :])
                    with_overlap = f"{overlap_str}\n\n{unit}"
                    if self._within_limits(with_overlap):
                        current_units = [overlap_str, unit]
                    else:
                        current_units = [unit]
                else:
                    current_units = [unit]
            else:
                current_units.append(unit)

        if current_units:
            chunk_texts.append("\n\n".join(current_units))

        chunks: List[Dict[str, Any]] = []
        for chunk_idx, chunk_text in enumerate(chunk_texts, start=1):
            w_count = len(chunk_text.split())
            chunk_obj = {
                "chunk_id": f"{doc_id}_P{page_num:03d}_C{chunk_idx:03d}",
                "text": chunk_text,
                "word_count": w_count,
                "char_count": len(chunk_text),
                "metadata": {
                    **doc_meta,
                    "page_start": page_num,
                    "page_end": page_num,
                    "page_number": page_num,
                    "chunk_index": chunk_idx,
                    "word_count": w_count,
                },
            }
            chunks.append(chunk_obj)

        for c in chunks:
            c["metadata"]["total_page_chunks"] = len(chunks)

        return chunks

    def chunk_corpus(
        self, cleaned_corpus: Dict[str, List[Dict[str, Any]]]
    ) -> List[Dict[str, Any]]:
        """
        Membuat chunk untuk seluruh korpus dokumen yang telah dibersihkan.
        """
        all_chunks: List[Dict[str, Any]] = []
        global_idx = 1

        for doc_id in sorted(cleaned_corpus.keys()):
            pages = cleaned_corpus[doc_id]
            for page in pages:
                page_chunks = self.chunk_page(page)
                for chunk in page_chunks:
                    chunk["metadata"]["global_chunk_index"] = global_idx
                    # Konversi array atau list ke format string / serializable jika diperlukan oleh ChromaDB
                    if "related_documents" in chunk["metadata"] and isinstance(
                        chunk["metadata"]["related_documents"], list
                    ):
                        chunk["metadata"]["related_documents_str"] = ", ".join(
                            chunk["metadata"]["related_documents"]
                        )
                    all_chunks.append(chunk)
                    global_idx += 1

        return all_chunks
