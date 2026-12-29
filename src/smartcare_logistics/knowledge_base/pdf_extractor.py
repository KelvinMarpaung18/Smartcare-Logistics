"""
Modul Ekstraksi Dokumen PDF menggunakan PyMuPDF (fitz).
Mengekstrak teks halaman per halaman secara terstruktur dengan pelacakan nomor halaman asli.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import pymupdf

from .config import OCR_ENABLED
from .document_metadata import OFFICIAL_DOCUMENTS_REGISTRY, get_document_metadata
from .ocr_extractor import TesseractOCRExtractor, compute_file_sha256


class PDFExtractor:
    """
    Ekstraktor teks dokumen PDF berbasis PyMuPDF.
    Mempertahankan nomor halaman fisik dokumen dan struktur teks per halaman.
    Mendukung OCR otomatis OpenCV + Tesseract dengan cache SHA-256 lintas seluruh dokumen.
    """

    def __init__(
        self,
        documents_dir: Path,
        enable_ocr: bool = OCR_ENABLED,
        ocr_extractor: Optional[TesseractOCRExtractor] = None,
    ):
        self.documents_dir = Path(documents_dir)
        self.enable_ocr = enable_ocr
        self.ocr_extractor = (
            ocr_extractor if ocr_extractor is not None else TesseractOCRExtractor()
        )

    def extract_document(self, doc_id: str) -> List[Dict[str, Any]]:
        """
        Mengekstrak seluruh halaman dari dokumen yang ditentukan oleh doc_id.
        Menerapkan filter halaman khusus jika terdefinisi di metadata (misal DOC06).

        Returns:
            List of dict berisi:
                - doc_id: ID dokumen (misal 'DOC01')
                - page_num: Nomor halaman PDF fisik (1-based)
                - raw_text: Teks mentah hasil ekstraksi
                - metadata: Metadata resmi dokumen
        """
        meta = get_document_metadata(doc_id)
        if not meta:
            raise ValueError(
                f"Metadata untuk dokumen '{doc_id}' tidak ditemukan dalam registri resmi."
            )

        file_path = self.documents_dir / meta["file_name"]
        if not file_path.exists():
            raise FileNotFoundError(f"File PDF tidak ditemukan: {file_path}")

        extracted_pages: List[Dict[str, Any]] = []
        page_filter = meta.get("page_filter")  # misal (108, 150) untuk DOC06

        doc = pymupdf.open(str(file_path))
        try:
            total_pages = len(doc)
            start_range, end_range = (
                page_filter if page_filter is not None else (1, total_pages)
            )
            pdf_sha256: Optional[str] = None
            skip_xrefs: Optional[Set[int]] = None
            seen_image_hashes: Set[str] = set()
            if self.enable_ocr:
                pdf_sha256 = compute_file_sha256(file_path)
                ocr_available, _ = self.ocr_extractor.check_availability()
                if ocr_available:
                    skip_xrefs = self.ocr_extractor.compute_recurring_xrefs(
                        doc, start_range, end_range
                    )

            for idx in range(total_pages):
                page_num = idx + 1  # 1-based indexing

                # Terapkan filter halaman jika didefinisikan
                if page_filter is not None:
                    start_page, end_page = page_filter
                    if not (start_page <= page_num <= end_page):
                        continue

                page = doc[idx]
                text = page.get_text("text")
                ocr_text = ""
                ocr_applied = False
                ocr_warning: Optional[str] = None

                if self.enable_ocr and self.ocr_extractor.is_target_page(
                    doc_id, page_num
                ):
                    ocr_text = self.ocr_extractor.extract_page_ocr(
                        doc,
                        page,
                        doc_id,
                        page_num,
                        pdf_path=file_path,
                        pdf_sha256=pdf_sha256,
                        skip_xrefs=skip_xrefs,
                        seen_image_hashes=seen_image_hashes,
                        warn_if_no_image=False,
                    )
                    if ocr_text:
                        ocr_applied = True
                        ocr_source = self.ocr_extractor.last_ocr_source
                        text = (
                            f"{text.rstrip()}\n\n"
                            f"[Teks OCR Gambar/Tabel - {doc_id} Halaman {page_num}]\n"
                            f"{ocr_text}"
                        )
                    else:
                        ocr_source = None
                        if not self.ocr_extractor._is_available:
                            ocr_warning = self.ocr_extractor.last_warning
                else:
                    ocr_source = None

                # Simpan metadata per halaman
                page_meta = {
                    "document_id": meta["document_id"],
                    "title": meta["title"],
                    "publisher": meta["publisher"],
                    "publication_year": meta["publication_year"],
                    "document_type": meta["document_type"],
                    "category": meta["category"],
                    "source": meta["file_name"],
                    "file_name": meta["file_name"],
                    "page_number": page_num,
                    "related_documents": meta.get("related_documents", []),
                }
                if ocr_applied:
                    page_meta["ocr_applied"] = True
                    page_meta["ocr_engine"] = "opencv+tesseract"
                    page_meta["ocr_languages"] = self.ocr_extractor.languages
                    if ocr_source:
                        page_meta["ocr_source"] = ocr_source

                page_data = {
                    "doc_id": doc_id,
                    "file_name": meta["file_name"],
                    "page_number": page_num,
                    "total_pdf_pages": total_pages,
                    "raw_text": text,
                    "ocr_applied": ocr_applied,
                    "ocr_text": ocr_text,
                    "metadata": page_meta,
                }
                if ocr_source:
                    page_data["ocr_source"] = ocr_source
                if ocr_warning:
                    page_data["ocr_warning"] = ocr_warning
                extracted_pages.append(page_data)
        finally:
            doc.close()

        return extracted_pages

    def extract_all_documents(self) -> Dict[str, List[Dict[str, Any]]]:
        """
        Mengekstrak seluruh 10 dokumen resmi yang terdaftar.
        """
        all_corpus: Dict[str, List[Dict[str, Any]]] = {}
        for doc_id in sorted(OFFICIAL_DOCUMENTS_REGISTRY.keys()):
            pages = self.extract_document(doc_id)
            all_corpus[doc_id] = pages
        return all_corpus
