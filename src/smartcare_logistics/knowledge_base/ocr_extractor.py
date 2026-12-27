"""
Modul OCR Selektif berbasis OpenCV + Tesseract (ind+eng).
Digunakan khusus untuk halaman PDF yang memuat tabel atau diagram berupa gambar
(dibatasi secara default hanya pada DOC06 halaman 137 dan 145).

Strategi ekstraksi berbasis struktur visual OpenCV (tanpa teks tabel/bagan hardcoded):
1. Jika terdeteksi kisi garis tabel (grid), baca tiap sel header dan wilayah warna data
   secara terpisah lalu pertahankan hubungan baris-kolom serta sub-header.
2. Jika terdeteksi panel kotak bagan alur (flowchart) di atas latar berwarna, baca tiap
   kotak secara terpisah (potong per baris dengan proyeksi horizontal), lalu pasangkan
   judul cabang dengan kotak isi di bawahnya agar cabang kiri/kanan tidak pernah tercampur.
3. Selain itu, fallback ke pengelompokan baris TSV Tesseract.

Jika Tesseract atau paket bahasa yang dibutuhkan tidak tersedia di komputer lain,
modul ini TIDAK akan membuat aplikasi atau tes crash — hanya mengeluarkan
peringatan (warning) yang jelas dan mengembalikan string kosong.
"""

import csv
import hashlib
import io
import json
import logging
import re
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pymupdf

from .config import DOCUMENTS_DIR, OCR_CACHE_DIR, OCR_LANGUAGES, OCR_TARGET_PAGES
from .document_metadata import get_document_metadata

logger = logging.getLogger(__name__)


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Menghitung hash SHA-256 isi file secara bertahap (hemat memori)."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


class TesseractOCRExtractor:
    """
    Ekstraktor teks OCR selektif berbasis OpenCV (grid tabel / panel bagan) dan CLI Tesseract.
    Tidak membutuhkan dependensi Python tambahan seperti pytesseract.
    """

    def __init__(
        self,
        languages: str = OCR_LANGUAGES,
        target_pages: Optional[Dict[str, Tuple[int, ...]]] = None,
        tesseract_cmd: Optional[str] = None,
        scale: float = 3.0,
        min_conf: float = 25.0,
        timeout_seconds: int = 45,
        psm: int = 11,
        dpi: int = 300,
        cache_dir: Optional[Path] = OCR_CACHE_DIR,
        use_cache: bool = True,
        write_cache: bool = False,
    ):
        self.languages = languages
        self.target_pages: Dict[str, Tuple[int, ...]] = (
            dict(OCR_TARGET_PAGES) if target_pages is None else dict(target_pages)
        )
        self.tesseract_cmd = tesseract_cmd
        self.scale = scale
        self.min_conf = min_conf
        self.timeout_seconds = timeout_seconds
        self.psm = psm
        self.dpi = dpi
        self.cache_dir: Optional[Path] = Path(cache_dir) if cache_dir is not None else None
        self.use_cache = use_cache
        self.write_cache = write_cache

        self._availability_checked = False
        self._is_available = False
        self._resolved_cmd: Optional[str] = None
        self._last_warning: Optional[str] = None
        self._last_ocr_source: Optional[str] = None

    @property
    def last_warning(self) -> Optional[str]:
        """Mengembalikan pesan peringatan terakhir (jika Tesseract tidak siap atau gagal)."""
        return self._last_warning

    @property
    def last_ocr_source(self) -> Optional[str]:
        """Mengembalikan sumber teks OCR terakhir: 'tesseract', 'cache', atau None."""
        return self._last_ocr_source

    def get_cache_path(self, doc_id: str, page_number: int) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"{doc_id}_P{page_number:03d}.json"

    def load_cached_ocr(self, doc_id: str, page_number: int, pdf_sha256: str) -> str:
        """
        Memuat teks OCR dari cache JSON bila tersedia dan hash SHA-256 PDF cocok.
        Jika PDF telah berubah atau cache rusak, cache ditolak dengan peringatan jelas.
        """
        cache_path = self.get_cache_path(doc_id, page_number)
        if cache_path is None or not cache_path.exists():
            return ""

        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            self._emit_warning(
                f"Peringatan OCR: Cache '{cache_path.name}' gagal dibaca ({exc}). "
                "Cache diabaikan dan aplikasi menggunakan teks asli PyMuPDF."
            )
            return ""

        if not isinstance(payload, dict):
            self._emit_warning(
                f"Peringatan OCR: Format cache '{cache_path.name}' tidak valid. "
                "Cache diabaikan dan aplikasi menggunakan teks asli PyMuPDF."
            )
            return ""

        cached_hash = str(payload.get("pdf_sha256") or "").strip().lower()
        current_hash = pdf_sha256.strip().lower()
        if not cached_hash or cached_hash != current_hash:
            self._emit_warning(
                f"Peringatan OCR: File PDF {doc_id} berubah sehingga cache '{cache_path.name}' "
                "tidak berlaku lagi (hash SHA-256 tidak cocok). Jalankan ulang pembuatan cache "
                "di komputer yang memiliki Tesseract."
            )
            return ""

        cached_lang = str(payload.get("ocr_languages") or "").strip()
        if cached_lang and cached_lang != self.languages:
            self._emit_warning(
                f"Peringatan OCR: Bahasa cache '{cache_path.name}' ({cached_lang}) berbeda "
                f"dari konfigurasi ({self.languages}). Cache diabaikan."
            )
            return ""

        ocr_text = str(payload.get("ocr_text") or "").strip()
        if not ocr_text:
            return ""

        msg = (
            f"Peringatan OCR: Tesseract tidak tersedia, memakai cache OCR '{cache_path.name}' "
            f"untuk {doc_id} halaman {page_number}."
        )
        self._emit_warning(msg)
        return ocr_text

    def save_cached_ocr(
        self,
        doc_id: str,
        page_number: int,
        file_name: str,
        pdf_sha256: str,
        ocr_text: str,
    ) -> Optional[Path]:
        """Menyimpan hasil OCR Tesseract beserta hash SHA-256 PDF ke file JSON cache."""
        cache_path = self.get_cache_path(doc_id, page_number)
        if cache_path is None or not ocr_text.strip():
            return None

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "doc_id": doc_id,
            "file_name": file_name,
            "page_number": page_number,
            "pdf_sha256": pdf_sha256,
            "ocr_engine": "opencv+tesseract",
            "ocr_languages": self.languages,
            "ocr_text": ocr_text,
        }
        cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return cache_path

    def is_target_page(self, doc_id: str, page_number: int) -> bool:
        """Memeriksa apakah pasangan (doc_id, page_number) masuk daftar izin OCR."""
        return page_number in self.target_pages.get(doc_id, ())

    def _emit_warning(self, message: str) -> None:
        self._last_warning = message
        logger.warning(message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)

    def _required_languages(self) -> List[str]:
        return [lang.strip() for lang in self.languages.split("+") if lang.strip()]

    def check_availability(self, force: bool = False) -> Tuple[bool, str]:
        """
        Mengecek apakah binary Tesseract dan seluruh paket bahasa yang diminta tersedia.
        Mengeluarkan peringatan sekali per instance bila tidak tersedia, tanpa melempar error.
        """
        if self._availability_checked and not force:
            return self._is_available, self._last_warning or ""

        self._availability_checked = True
        self._is_available = False
        self._resolved_cmd = None
        self._last_warning = None

        cmd = self.tesseract_cmd or shutil.which("tesseract")
        if not cmd:
            msg = (
                "Peringatan OCR: Tesseract tidak ditemukan di PATH komputer ini. "
                "OCR untuk DOC06 halaman 137 dan 145 dilewati; "
                "aplikasi tetap berjalan menggunakan teks asli PyMuPDF."
            )
            self._emit_warning(msg)
            return False, msg

        try:
            proc = subprocess.run(
                [cmd, "--list-langs"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            msg = (
                f"Peringatan OCR: Tesseract ditemukan di '{cmd}' tetapi gagal dijalankan ({exc}). "
                "OCR dilewati dan aplikasi tetap menggunakan teks asli PyMuPDF."
            )
            self._emit_warning(msg)
            return False, msg

        if proc.returncode != 0:
            err_detail = (proc.stderr or proc.stdout or "").strip()
            msg = (
                f"Peringatan OCR: Gagal memeriksa bahasa Tesseract (kode keluar {proc.returncode}: "
                f"{err_detail}). OCR dilewati dan aplikasi tetap menggunakan teks asli PyMuPDF."
            )
            self._emit_warning(msg)
            return False, msg

        installed_langs = set()
        for line in proc.stdout.splitlines():
            token = line.strip()
            if not token or token.lower().startswith("list of available languages"):
                continue
            installed_langs.add(token)

        missing_langs = [lang for lang in self._required_languages() if lang not in installed_langs]
        if missing_langs:
            msg = (
                f"Peringatan OCR: Paket bahasa Tesseract {', '.join(missing_langs)} tidak tersedia "
                f"(bahasa terpasang: {', '.join(sorted(installed_langs)) or 'tidak ada'}). "
                "OCR dilewati dan aplikasi tetap menggunakan teks asli PyMuPDF."
            )
            self._emit_warning(msg)
            return False, msg

        self._resolved_cmd = cmd
        self._is_available = True
        return True, ""

    def preprocess_image(self, image_bgr: np.ndarray) -> np.ndarray:
        """
        Pra-pemrosesan gambar umum dengan OpenCV untuk memperjelas teks:
        grayscale, pembesaran cubic, dan penambahan tepi putih (quiet border).
        """
        if image_bgr.ndim == 3:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        else:
            gray = image_bgr.copy()

        if self.scale != 1.0:
            gray = cv2.resize(
                gray,
                None,
                fx=self.scale,
                fy=self.scale,
                interpolation=cv2.INTER_CUBIC,
            )

        gray = cv2.copyMakeBorder(gray, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        return gray

    def _run_tesseract(self, image_gray: np.ndarray, psm: int, extra_args: Tuple[str, ...] = ()) -> str:
        """Menjalankan Tesseract CLI pada array gambar grayscale yang sudah diproses."""
        if not self._resolved_cmd or image_gray.size == 0:
            return ""

        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_file:
                tmp_path = Path(tmp_file.name)
            if not cv2.imwrite(str(tmp_path), image_gray):
                self._emit_warning("Peringatan OCR: OpenCV gagal menyimpan gambar sementara untuk Tesseract.")
                return ""

            proc = subprocess.run(
                [
                    self._resolved_cmd,
                    str(tmp_path),
                    "stdout",
                    "-l",
                    self.languages,
                    "--psm",
                    str(psm),
                    "--dpi",
                    str(self.dpi),
                    *extra_args,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_seconds,
            )
            if proc.returncode != 0:
                err_detail = (proc.stderr or "").strip()
                self._emit_warning(
                    f"Peringatan OCR: Tesseract gagal memproses gambar (kode {proc.returncode}: {err_detail})."
                )
                return ""
            return proc.stdout
        except (OSError, subprocess.SubprocessError) as exc:
            self._emit_warning(f"Peringatan OCR: Eksekusi Tesseract gagal ({exc}). OCR dilewati.")
            return ""
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    def _ocr_crop(
        self,
        image: np.ndarray,
        psm: int = 6,
        scale: Optional[float] = None,
        binarize: bool = False,
        pad: int = 16,
    ) -> str:
        """Membaca potongan gambar kecil (sel tabel / label / baris) dengan OpenCV + Tesseract."""
        if image is None or image.size == 0:
            return ""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
        sc = self.scale if scale is None else scale
        if sc != 1.0:
            gray = cv2.resize(gray, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        if binarize:
            _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        gray = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        raw = self._run_tesseract(gray, psm=psm)
        if psm in (7, 13):
            return " ".join(raw.split())
        return "\n".join(line.strip() for line in raw.splitlines() if line.strip())

    def _ocr_lines_by_projection(
        self,
        image_bgr: np.ndarray,
        dark_thresh: int = 180,
        min_row_pixels: int = 5,
        min_line_height: int = 5,
        scale: float = 3.0,
    ) -> List[str]:
        """
        Memotong setiap baris teks berdasarkan proyeksi horizontal piksel gelap.
        Untuk tiap baris dicoba --psm 7 terlebih dahulu, lalu otomatis fallback ke
        --psm 13 bila --psm 7 mengembalikan teks kosong agar tidak ada baris terlewat.
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
        height = gray.shape[0]
        proj = (gray < dark_thresh).sum(axis=1)

        bands: List[Tuple[int, int]] = []
        start: Optional[int] = None
        for y, count in enumerate(proj):
            if count >= min_row_pixels and start is None:
                start = y
            elif count < min_row_pixels and start is not None:
                if y - start >= min_line_height:
                    bands.append((start, y))
                start = None
        if start is not None and height - start >= min_line_height:
            bands.append((start, height))

        lines: List[str] = []
        for s, e in bands:
            crop = gray[max(0, s - 3) : min(height, e + 3), :]
            text = self._ocr_crop(crop, psm=7, scale=scale, binarize=False, pad=20)
            if not text:
                text = self._ocr_crop(crop, psm=13, scale=scale, binarize=False, pad=20)
            text = text.strip()
            if text and self._is_meaningful_token(text):
                lines.append(text)
        return lines

    def extract_main_image_from_page(
        self,
        doc: pymupdf.Document,
        page: pymupdf.Page,
        min_width: int = 400,
        min_height: int = 250,
    ) -> Optional[np.ndarray]:
        """
        Mengambil gambar konten utama terbesar pada halaman PDF
        (mengabaikan logo/header kecil yang berulang).
        """
        candidates = [
            info
            for info in page.get_image_info(xrefs=True)
            if info.get("width", 0) >= min_width and info.get("height", 0) >= min_height
        ]
        if not candidates:
            return None

        main_info = max(candidates, key=lambda i: i.get("width", 0) * i.get("height", 0))
        xref = main_info.get("xref")

        if xref:
            try:
                raw = doc.extract_image(xref)
                buf = np.frombuffer(raw["image"], dtype=np.uint8)
                decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if decoded is not None:
                    smask_xref = raw.get("smask")
                    if smask_xref:
                        sm_raw = doc.extract_image(smask_xref)
                        sm_buf = np.frombuffer(sm_raw["image"], dtype=np.uint8)
                        alpha = cv2.imdecode(sm_buf, cv2.IMREAD_GRAYSCALE)
                        if alpha is not None and alpha.shape[:2] == decoded.shape[:2]:
                            a = alpha.astype(np.float32)[..., None] / 255.0
                            white = np.full_like(decoded, 255, dtype=np.float32)
                            decoded = np.clip(decoded.astype(np.float32) * a + white * (1.0 - a), 0, 255).astype(
                                np.uint8
                            )
                    return decoded
            except Exception as exc:
                logger.debug("Gagal extract_image native (xref=%s), fallback ke render clip: %s", xref, exc)

        clip = pymupdf.Rect(main_info["bbox"]) & page.rect
        if clip.is_empty:
            return None
        pix = page.get_pixmap(dpi=self.dpi, clip=clip, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 4:
            return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
        if pix.n == 3:
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        return arr

    # ================= 1. DETEKSI & OCR TABEL BERKISI =================

    @staticmethod
    def _find_line_positions(mask: np.ndarray, axis: int, min_gap: int = 10, min_len_ratio: float = 0.15) -> List[int]:
        proj = (mask > 0).sum(axis=1 if axis == 0 else 0)
        thresh = (mask.shape[1] if axis == 0 else mask.shape[0]) * min_len_ratio
        idxs = np.where(proj >= thresh)[0]
        if len(idxs) == 0:
            return []
        groups = [[int(idxs[0])]]
        for i in idxs[1:]:
            val = int(i)
            if val - groups[-1][-1] <= min_gap:
                groups[-1].append(val)
            else:
                groups.append([val])
        return [int(np.mean(g)) for g in groups]

    @staticmethod
    def _merge_positions(values: List[int], min_gap: int = 10) -> List[int]:
        if not values:
            return []
        ordered = sorted(values)
        groups = [[ordered[0]]]
        for val in ordered[1:]:
            if val - groups[-1][-1] <= min_gap:
                groups[-1].append(val)
            else:
                groups.append([val])
        return [int(np.mean(g)) for g in groups]

    def _detect_table_grid(self, image_bgr: np.ndarray) -> Optional[Tuple[List[int], List[int]]]:
        """
        Mendeteksi kisi baris dan kolom tabel menggunakan gabungan tepi Canny dan
        gradien batas warna LAB (menangani garis tipis maupun sel berwarna pastel).
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // 15), 1))
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, h // 15)))

        edges = cv2.Canny(gray, 25, 80)
        hl_edge = cv2.morphologyEx(edges, cv2.MORPH_OPEN, hk)
        vl_edge = cv2.morphologyEx(edges, cv2.MORPH_OPEN, vk)

        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        gy = np.linalg.norm(np.diff(lab, axis=0), axis=2)
        gx = np.linalg.norm(np.diff(lab, axis=1), axis=2)
        hl_col = cv2.morphologyEx((gy > 8).astype(np.uint8) * 255, cv2.MORPH_OPEN, hk)
        vl_col = cv2.morphologyEx((gx > 8).astype(np.uint8) * 255, cv2.MORPH_OPEN, vk)

        ys = self._merge_positions(
            self._find_line_positions(hl_edge, axis=0, min_len_ratio=0.15)
            + self._find_line_positions(hl_col, axis=0, min_len_ratio=0.18)
        )
        xs = self._merge_positions(
            self._find_line_positions(vl_edge, axis=1, min_len_ratio=0.15)
            + self._find_line_positions(vl_col, axis=1, min_len_ratio=0.18)
        )

        # Pastikan benar-benar kisi tabel (bukan diagram panel).
        if len(xs) >= 4 and len(ys) >= 4:
            # Cek bahwa garis luar mencakup sebagian besar gambar.
            if (xs[-1] - xs[0]) >= 0.7 * w and (ys[-1] - ys[0]) >= 0.7 * h:
                # Hindari salah deteksi flowchart berpanel cabang berdampingan.
                panels = self._detect_white_panels(image_bgr)
                if len(panels) >= 4 and self._has_side_by_side_branches(panels, w):
                    return None
                return ys, xs
        return None

    def _has_vertical_border(self, gray: np.ndarray, x: int, y1: int, y2: int) -> bool:
        """
        Mendeteksi garis vertikal nyata antar sel (bukan huruf yang melintas).
        Memeriksa apakah ada kolom piksel yang kontinu gelap hampir sepanjang tinggi sel.
        """
        if y2 - y1 < 6:
            return False
        seg = gray[y1 + 2 : y2 - 2, max(0, x - 2) : min(gray.shape[1], x + 3)]
        if seg.size == 0:
            return False
        dark = (seg < 185).astype(np.uint8)
        # Garis batas sejati gelap terus-menerus >= 85% tinggi segmen pada satu kolom x.
        col_coverage = dark.mean(axis=0).max()
        return float(col_coverage) >= 0.85

    def _extract_table_by_grid(self, image_bgr: np.ndarray, ys: List[int], xs: List[int]) -> str:
        """
        Mengekstrak tabel berkisi sel-demi-sel:
        - Membaca tiap baris/kolom header (termasuk sel gabungan / merged cells) dengan Otsu.
        - Mengelompokkan sel data berdasarkan kemiripan warna latar (LAB) untuk membaca
          teks pada sel gabungan tanpa terpotong garis kisi.
        - Memetakan setiap baris label di kolom paling kiri ke setiap kolom beserta judul
          dan sub-header (misal masa simpan) dari kolom tersebut.
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        h, w = gray.shape
        n_cols = len(xs) - 1

        # Tentukan batas antara area header dan area data (baris dengan garis mendatar padat).
        header_end_idx = 1
        for r in range(len(ys) - 1):
            row_h = ys[r + 1] - ys[r]
            if row_h > 0.25 * h:
                break
            # Baris header biasanya memiliki latar warna pucat merata dan garis batas antar kolom.
            row_lab = lab[ys[r] + 2 : ys[r + 1] - 2, xs[1] + 2 : xs[-1] - 2]
            if row_lab.size == 0:
                break
            sat_proxy = np.std(row_lab[:, :, 1:])
            if sat_proxy > 12.0:
                break
            # Cek apakah baris ini masih merupakan header (di atas pita data berwarna).
            if r < 4:
                header_end_idx = r + 1
            else:
                break

        if header_end_idx >= len(ys) - 1:
            header_end_idx = max(1, (len(ys) - 1) // 2)

        # 1. Baca kolom label paling kiri (kolom 0) sebagai nama kategori baris.
        col0_header = self._ocr_crop(
            image_bgr[ys[0] + 2 : ys[header_end_idx] - 2, xs[0] + 2 : xs[1] - 2],
            psm=6,
            scale=4.0,
            binarize=True,
        ).replace("\n", " ")

        # 2. Baca header tiap kolom data (kolom 1..n_cols-1), deteksi sub-header gabungan.
        col_top_headers: List[str] = []
        col_sub_headers: List[str] = []
        merged_group_labels: Dict[Tuple[int, int], str] = {}

        for r in range(1, header_end_idx - 1):
            # Cari rentang kolom yang tergabung tanpa garis vertikal di tengahnya.
            start_c = 1
            while start_c < n_cols:
                end_c = start_c + 1
                while end_c < n_cols and not self._has_vertical_border(gray, xs[end_c], ys[r], ys[r + 1]):
                    end_c += 1
                if end_c - start_c > 1:
                    span_crop = image_bgr[ys[r] + 2 : ys[r + 1] - 2, xs[start_c] + 2 : xs[end_c] - 2]
                    span_txt = self._ocr_crop(span_crop, psm=6, scale=4.0, binarize=False).replace("\n", " ").strip()
                    if span_txt:
                        merged_group_labels[(r, start_c)] = span_txt
                        for c_idx in range(start_c, end_c):
                            merged_group_labels[(r, c_idx)] = span_txt
                start_c = end_c

        for c in range(1, n_cols):
            x1, x2 = xs[c] + 2, xs[c + 1] - 2
            top_txt = self._ocr_crop(
                image_bgr[ys[0] + 2 : ys[1] - 2, x1:x2],
                psm=6,
                scale=4.0,
                binarize=True,
            ).replace("\n", " ").strip()

            # Jika kolom paling kanan tidak memiliki sub-header bawah (merged vertikal), baca penuh.
            sub_txt = ""
            if header_end_idx >= 3:
                bottom_txt = self._ocr_crop(
                    image_bgr[ys[header_end_idx - 1] + 2 : ys[header_end_idx] - 2, x1:x2],
                    psm=6,
                    scale=4.0,
                    binarize=True,
                ).replace("\n", " ").strip()
                if bottom_txt and self._is_meaningful_token(bottom_txt):
                    sub_txt = bottom_txt
                else:
                    # Kemungkinan header kolom ini membentang vertikal dari baris 0 sampai header_end_idx.
                    top_txt = self._ocr_crop(
                        image_bgr[ys[0] + 2 : ys[header_end_idx] - 2, x1:x2],
                        psm=6,
                        scale=4.0,
                        binarize=True,
                    ).replace("\n", " ").strip()

            # Bersihkan spasi berlebih sekitar tanda miring "/" dari sel multi-baris.
            top_txt = re.sub(r"\s*/\s*", "/", top_txt)
            col_top_headers.append(top_txt or f"Kolom {c}")
            col_sub_headers.append(sub_txt)

        # Kumpulkan label grup header gabungan yang unik untuk baris konteks.
        unique_group_labels: List[str] = []
        for lbl in merged_group_labels.values():
            if lbl not in unique_group_labels:
                unique_group_labels.append(lbl)

        # 3. Klasterisasi warna latar di area data untuk membaca teks sel gabungan.
        cell_colors: Dict[Tuple[int, int], np.ndarray] = {}
        for r in range(header_end_idx, len(ys) - 1):
            for c in range(1, n_cols):
                sub = lab[ys[r] + 3 : ys[r + 1] - 3, xs[c] + 3 : xs[c + 1] - 3]
                bg = sub[sub[:, :, 0] > 140]
                if len(bg) > 0:
                    cell_colors[(r, c)] = np.median(bg, axis=0)

        clusters: List[Dict[str, object]] = []
        for rc, col in cell_colors.items():
            for cl in clusters:
                center: np.ndarray = cl["center"]  # type: ignore[assignment]
                if float(np.linalg.norm(col - center)) < 10.0:
                    cells: List[Tuple[int, int]] = cl["cells"]  # type: ignore[assignment]
                    cells.append(rc)
                    cl["center"] = np.mean([cell_colors[item] for item in cells], axis=0)
                    break
            else:
                clusters.append({"center": col, "cells": [rc]})

        cluster_labels: List[str] = []
        for cl in clusters:
            mask = np.zeros((h, w), dtype=np.uint8)
            for r, c in cl["cells"]:  # type: ignore[attr-defined]
                mask[ys[r] + 2 : ys[r + 1] - 2, xs[c] + 2 : xs[c + 1] - 2] = 255
            ty, tx = np.where((gray < 140) & (mask > 0))
            if len(ty) == 0:
                cluster_labels.append("")
                continue
            y1, y2 = max(0, int(ty.min()) - 8), min(h, int(ty.max()) + 9)
            x1, x2 = max(0, int(tx.min()) - 8), min(w, int(tx.max()) + 9)
            crop = gray[y1:y2, x1:x2]
            lbl = self._ocr_crop(crop, psm=7, scale=3.0, binarize=False, pad=16)
            cluster_labels.append(lbl)

        # 4. Deteksi setiap baris label di kolom paling kiri (kolom 0) dengan proyeksi horizontal.
        data_y1, data_y2 = ys[header_end_idx] + 2, ys[-1] - 2
        col0_data = gray[data_y1:data_y2, xs[0] + 2 : xs[1] - 2]
        row_proj = (col0_data < 140).sum(axis=1)
        text_ys = np.where(row_proj > 2)[0]
        row_bands: List[Tuple[int, int]] = []
        if len(text_ys) > 0:
            cur = [int(text_ys[0])]
            for yv in text_ys[1:]:
                val = int(yv)
                if val - cur[-1] <= 3:
                    cur.append(val)
                else:
                    row_bands.append((data_y1 + cur[0], data_y1 + cur[-1]))
                    cur = [val]
            row_bands.append((data_y1 + cur[0], data_y1 + cur[-1]))

        # Bentuk kolom deskriptif yang selalu menggabungkan judul kolom + sub-header.
        col_display_headers: List[str] = []
        for idx in range(len(col_top_headers)):
            top_h = col_top_headers[idx]
            sub_h = col_sub_headers[idx]
            if sub_h:
                col_display_headers.append(f"{top_h} ({sub_h})")
            else:
                col_display_headers.append(top_h)

        # Susun output terstruktur agar relasi kolom <-> sub-header <-> baris selalu utuh.
        output_blocks: List[str] = []

        header_lines: List[str] = []
        group_title = " / ".join(unique_group_labels) if unique_group_labels else "Header Kolom"
        header_lines.append(f"Ringkasan {group_title}:")
        for top_h, sub_h in zip(col_top_headers, col_sub_headers):
            if sub_h:
                header_lines.append(f"- {top_h}: {sub_h}")
            else:
                header_lines.append(f"- {top_h}")
        output_blocks.append("\n".join(header_lines))

        # Kelompokkan baris yang memiliki kombinasi nilai kolom identik agar tetap ringkas
        # dan seluruh tabel dapat masuk ke satu chunk utuh tanpa kehilangan relasi kolom.
        grouped_rows: List[Tuple[Tuple[str, ...], List[str]]] = []
        row_group_index: Dict[Tuple[str, ...], int] = {}
        for by1, by2 in row_bands:
            crop_row = gray[max(0, by1 - 4) : min(h, by2 + 5), xs[0] + 2 : xs[1] - 2]
            row_label = self._ocr_crop(crop_row, psm=7, scale=4.0, binarize=False, pad=16)
            if not row_label:
                row_label = self._ocr_crop(crop_row, psm=13, scale=4.0, binarize=False, pad=16)
            if not row_label or not self._is_meaningful_token(row_label):
                continue

            yc = (by1 + by2) // 2
            values: List[str] = []
            for c in range(1, n_cols):
                sub = lab[max(0, yc - 4) : min(h, yc + 5), xs[c] + 3 : xs[c + 1] - 3]
                bg = sub[sub[:, :, 0] > 140]
                if len(bg) == 0 or not clusters:
                    values.append("-")
                    continue
                med = np.median(bg, axis=0)
                best_i = min(
                    range(len(clusters)),
                    key=lambda i: float(np.linalg.norm(med - clusters[i]["center"])),  # type: ignore[operator]
                )
                values.append(cluster_labels[best_i] or "-")

            sig = tuple(values)
            if sig in row_group_index:
                grouped_rows[row_group_index[sig]][1].append(row_label)
            else:
                row_group_index[sig] = len(grouped_rows)
                grouped_rows.append((sig, [row_label]))

        row_lines: List[str] = [f"Tabel ({col0_header or 'Baris'} | {' | '.join(col_display_headers)}):"]
        for sig, labels in grouped_rows:
            unique_vals = list(dict.fromkeys(sig))
            if len(unique_vals) == 1:
                detail = f"semua level ({', '.join(col_display_headers)}) = {unique_vals[0]}"
            else:
                # Kelompokkan kolom berurutan/bernilai sama agar ringkas namun tetap eksplisit.
                by_val: Dict[str, List[str]] = {}
                for hdr, val in zip(col_display_headers, sig):
                    by_val.setdefault(val, []).append(hdr)
                detail = "; ".join(f"{', '.join(hdrs)} = {val}" for val, hdrs in by_val.items())
            row_lines.append(f"- {', '.join(labels)}: {detail}")

        output_blocks.append("\n".join(row_lines))
        return "\n\n".join(output_blocks)

    # ================= 2. DETEKSI & OCR KOTAK BAGAN ALUR (FLOWCHART) =================

    def _detect_white_panels(self, image_bgr: np.ndarray) -> List[Dict[str, object]]:
        """
        Mendeteksi panel putih tertutup (kotak teks maupun belah ketupat keputusan)
        di atas latar belakang berwarna pada diagram/bagan alur.
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        h, w = gray.shape

        white_mask = ((hsv[:, :, 1] < 35) & (gray > 200)).astype(np.uint8)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(white_mask)

        panels: List[Dict[str, object]] = []
        for i in range(1, num):
            x, y, pw, ph, area = (
                int(stats[i, 0]),
                int(stats[i, 1]),
                int(stats[i, 2]),
                int(stats[i, 3]),
                int(stats[i, 4]),
            )
            if pw >= 60 and ph >= 25 and area >= 2000 and area < 0.8 * w * h:
                mask = (labels == i).astype(np.uint8) * 255
                cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(mask, cnts, -1, 255, thickness=-1)
                mask = cv2.erode(mask, np.ones((5, 5), np.uint8), iterations=1)
                panels.append({"x": x, "y": y, "w": pw, "h": ph, "mask": mask})

        panels.sort(key=lambda p: (int(p["y"]), int(p["x"])))  # type: ignore[arg-type]
        return panels

    @staticmethod
    def _has_side_by_side_branches(panels: List[Dict[str, object]], image_width: int) -> bool:
        """Memastikan ada minimal 2 panel berdampingan secara horizontal (pola cabang)."""
        tall_panels = [p for p in panels if int(p["h"]) >= 120 and int(p["w"]) < 0.65 * image_width]  # type: ignore[arg-type]
        for i in range(len(tall_panels)):
            for j in range(i + 1, len(tall_panels)):
                a, b = tall_panels[i], tall_panels[j]
                ax1, ax2 = int(a["x"]), int(a["x"]) + int(a["w"])  # type: ignore[arg-type]
                bx1, bx2 = int(b["x"]), int(b["x"]) + int(b["w"])  # type: ignore[arg-type]
                ay1, ay2 = int(a["y"]), int(a["y"]) + int(a["h"])  # type: ignore[arg-type]
                by1, by2 = int(b["y"]), int(b["y"]) + int(b["h"])  # type: ignore[arg-type]
                x_overlap = min(ax2, bx2) - max(ax1, bx1)
                y_overlap = min(ay2, by2) - max(ay1, by1)
                if x_overlap <= 0 and y_overlap > 60:
                    return True
        return False

    def _ocr_panel_text(self, image_bgr: np.ndarray, panel: Dict[str, object], is_small: bool) -> str:
        """Membaca teks di dalam satu panel bagan yang terisolasi."""
        x, y, pw, ph = int(panel["x"]), int(panel["y"]), int(panel["w"]), int(panel["h"])  # type: ignore[arg-type]
        mask: np.ndarray = panel["mask"]  # type: ignore[assignment]
        sub_bgr = image_bgr[y : y + ph, x : x + pw]
        sub_mask = mask[y : y + ph, x : x + pw]

        lab = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2LAB)
        dark = (lab[:, :, 0] < 175) & (sub_mask > 0)
        ys, xs = np.where(dark)
        if len(ys) == 0:
            return ""

        y1, y2 = max(0, int(ys.min()) - 4), min(ph, int(ys.max()) + 5)
        x1, x2 = max(0, int(xs.min()) - 4), min(pw, int(xs.max()) + 5)
        crop_bgr = sub_bgr[y1:y2, x1:x2].copy()
        crop_m = sub_mask[y1:y2, x1:x2]
        # Putihkannya area di luar mask panel agar tepi belah ketupat/bingkai tidak mengganggu OCR.
        crop_bgr[crop_m == 0] = (255, 255, 255)

        if is_small:
            txt_otsu = self._ocr_crop(crop_bgr, psm=7, scale=4.0, binarize=True, pad=20)
            if txt_otsu and self._is_meaningful_token(txt_otsu):
                return txt_otsu
            return self._ocr_crop(crop_bgr, psm=7, scale=4.0, binarize=False, pad=20)

        # Panel multi-baris: potong tiap baris dengan proyeksi horizontal + fallback --psm 13.
        lines = self._ocr_lines_by_projection(crop_bgr, dark_thresh=180, scale=3.0)
        if not lines:
            fallback = self._ocr_crop(crop_bgr, psm=6, scale=3.0, binarize=False, pad=20)
            lines = [ln for ln in fallback.splitlines() if ln.strip()]
        return "\n".join(lines)

    def _extract_transition_labels(
        self,
        image_bgr: np.ndarray,
        y_min: int,
        y_max: int,
    ) -> List[Tuple[int, str]]:
        """Mendeteksi label panah berwarna hijau/kontras (teks terang di atas latar gelap)."""
        if y_max <= y_min:
            return []
        band = image_bgr[y_min:y_max, :]
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        green_mask = cv2.inRange(hsv, (35, 50, 40), (85, 255, 255))
        cnts, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        found: List[Tuple[int, str]] = []
        for cnt in cnts:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if cw >= 60 and ch >= 30:
                sub = cv2.cvtColor(band[y : y + ch, x : x + cw], cv2.COLOR_BGR2GRAY)
                inv = 255 - sub
                p5, p95 = np.percentile(inv, (5, 95))
                inv_norm = np.clip((inv.astype(np.float32) - p5) * (255.0 / max(1.0, p95 - p5)), 0, 255).astype(
                    np.uint8
                )
                txt = self._ocr_crop(inv_norm, psm=6, scale=3.0, binarize=True, pad=16).replace("\n", " ").strip()
                if txt and self._is_meaningful_token(txt):
                    found.append((x, txt))
        found.sort(key=lambda item: item[0])
        return found

    def _extract_flowchart_by_panels(self, image_bgr: np.ndarray, panels: List[Dict[str, object]]) -> str:
        """
        Membaca setiap kotak bagan alur secara terpisah dan memasangkan judul cabang
        dengan kotak isi tepat di bawahnya. Setiap cabang diformat sebagai satu paragraf
        utuh (dipisahkan '\\n\\n') agar tidak mudah terpotong antar chunk.
        """
        w = image_bgr.shape[1]
        body_panels = [p for p in panels if int(p["h"]) >= 120 and int(p["w"]) < 0.65 * w]  # type: ignore[arg-type]
        body_panels.sort(key=lambda p: int(p["x"]))  # type: ignore[arg-type]
        body_ids = {id(p) for p in body_panels}

        min_body_y = min(int(p["y"]) for p in body_panels)  # type: ignore[arg-type]
        max_body_y2 = max(int(p["y"]) + int(p["h"]) for p in body_panels)  # type: ignore[arg-type]

        # Pasangkan tiap kotak label cabang (di atas body panel dan beririsan secara horizontal).
        paired_header_ids = set()
        branch_pairs: List[Tuple[Optional[Dict[str, object]], Dict[str, object]]] = []
        for bp in body_panels:
            bx1, bx2 = int(bp["x"]), int(bp["x"]) + int(bp["w"])  # type: ignore[arg-type]
            by1 = int(bp["y"])  # type: ignore[arg-type]
            best_hdr: Optional[Dict[str, object]] = None
            best_dist = 10**9
            for cand in panels:
                if id(cand) in body_ids or id(cand) in paired_header_ids:
                    continue
                cy1, cy2 = int(cand["y"]), int(cand["y"]) + int(cand["h"])  # type: ignore[arg-type]
                ch = int(cand["h"])  # type: ignore[arg-type]
                cx1, cx2 = int(cand["x"]), int(cand["x"]) + int(cand["w"])  # type: ignore[arg-type]
                if ch > 60 or cy2 > by1 + 10:
                    continue
                overlap = min(bx2, cx2) - max(bx1, cx1)
                if overlap >= 0.4 * (cx2 - cx1):
                    dist = by1 - cy2
                    if 0 <= dist < best_dist:
                        best_dist = dist
                        best_hdr = cand
            if best_hdr is not None:
                paired_header_ids.add(id(best_hdr))
            branch_pairs.append((best_hdr, bp))

        top_panels = [
            p
            for p in panels
            if id(p) not in body_ids and id(p) not in paired_header_ids and int(p["y"]) < min_body_y  # type: ignore[arg-type]
        ]
        bottom_panels = [
            p
            for p in panels
            if id(p) not in body_ids and id(p) not in paired_header_ids and int(p["y"]) >= max_body_y2 - 20  # type: ignore[arg-type]
        ]

        sections: List[str] = []

        # Bagian judul dan kotak pertanyaan/keputusan di atas cabang.
        header_lines: List[str] = []
        for tp in top_panels:
            is_small = int(tp["h"]) <= 75 and int(tp["w"]) <= 220  # type: ignore[arg-type]
            txt = self._ocr_panel_text(image_bgr, tp, is_small=is_small)
            if txt:
                header_lines.append(txt)
        if header_lines:
            sections.append("\n".join(header_lines))

        # Setiap cabang menjadi SATU blok paragraf utuh (hanya '\n' di dalam cabang).
        for idx, (hdr_panel, body_panel) in enumerate(branch_pairs, start=1):
            hdr_txt = self._ocr_panel_text(image_bgr, hdr_panel, is_small=True) if hdr_panel is not None else f"Cabang {idx}"
            body_txt = self._ocr_panel_text(image_bgr, body_panel, is_small=False)
            if body_txt:
                sections.append(f"Cabang ({hdr_txt}):\n{body_txt}")

        # Bagian penutup (beserta label panah hijau di antara cabang dan penutup bila ada).
        footer_lines: List[str] = []
        if bottom_panels:
            min_bot_y = min(int(p["y"]) for p in bottom_panels)  # type: ignore[arg-type]
            transitions = self._extract_transition_labels(image_bgr, max_body_y2 - 5, min_bot_y + 5)
            if transitions:
                footer_lines.append("Transisi: " + " | ".join(lbl for _, lbl in transitions))
        for bp in bottom_panels:
            txt = self._ocr_panel_text(image_bgr, bp, is_small=False)
            if txt:
                footer_lines.append(txt)
        if footer_lines:
            sections.append("\n".join(footer_lines))

        return "\n\n".join(sections)

    # ================= 3. FALLBACK TSV =================

    @staticmethod
    def _is_meaningful_token(text: str) -> bool:
        """Menyaring noise simbol acak tanpa membuang angka, satuan, atau kata pendek."""
        stripped = text.strip()
        if not stripped:
            return False
        return bool(re.search(r"[A-Za-z0-9]", stripped))

    def _parse_tsv_to_text(self, tsv_output: str) -> str:
        """
        Mengurai keluaran TSV Tesseract, menyaring token berkeyakinan rendah,
        dan mengelompokkan ulang kata berdasarkan baris visual (y_center)
        dengan pemisah ' | ' untuk jarak kolom lebar.
        """
        words: List[Dict[str, float]] = []
        reader = csv.DictReader(
            io.StringIO(tsv_output),
            delimiter="\t",
            quoting=csv.QUOTE_NONE,
        )
        for row in reader:
            raw_text = (row.get("text") or "").strip()
            if not self._is_meaningful_token(raw_text):
                continue
            try:
                conf = float(row.get("conf", -1))
                left = int(row.get("left", 0))
                top = int(row.get("top", 0))
                width = int(row.get("width", 0))
                height = int(row.get("height", 0))
            except (TypeError, ValueError):
                continue

            if conf < self.min_conf:
                continue

            words.append(
                {
                    "text": raw_text,
                    "conf": conf,
                    "left": left,
                    "top": top,
                    "width": width,
                    "height": height,
                    "y_center": top + height / 2.0,
                }
            )

        if not words:
            return ""

        heights = sorted(w["height"] for w in words)
        med_h = heights[len(heights) // 2]
        row_tolerance = max(6.0, med_h * 0.6)

        lines: List[Dict[str, object]] = []
        for word in sorted(words, key=lambda w: (w["y_center"], w["left"])):
            placed = False
            for line in lines:
                if abs(word["y_center"] - line["y_avg"]) <= row_tolerance:
                    line_words: List[Dict[str, float]] = line["words"]  # type: ignore[assignment]
                    line_words.append(word)
                    line["y_avg"] = sum(w["y_center"] for w in line_words) / len(line_words)
                    placed = True
                    break
            if not placed:
                lines.append({"y_avg": word["y_center"], "words": [word]})

        rendered_lines: List[str] = []
        col_gap_threshold = max(12.0, med_h * 2.2)
        for line in sorted(lines, key=lambda l: l["y_avg"]):  # type: ignore[arg-type,return-value]
            line_words = sorted(line["words"], key=lambda w: w["left"])  # type: ignore[arg-type]
            parts = [str(line_words[0]["text"])]
            for prev_w, cur_w in zip(line_words, line_words[1:]):
                gap = cur_w["left"] - (prev_w["left"] + prev_w["width"])
                sep = " | " if gap > col_gap_threshold else " "
                parts.append(sep + str(cur_w["text"]))
            rendered_lines.append("".join(parts))

        return "\n".join(rendered_lines)

    def _extract_by_tsv(self, image_bgr: np.ndarray) -> str:
        processed = self.preprocess_image(image_bgr)
        raw_tsv = self._run_tesseract(processed, psm=self.psm, extra_args=("tsv",))
        if not raw_tsv:
            return ""
        return self._parse_tsv_to_text(raw_tsv)

    # ================= ENTRY POINT =================

    def run_ocr_on_image(self, image_bgr: np.ndarray) -> str:
        """
        Menjalankan OCR terstruktur OpenCV + Tesseract pada gambar BGR.
        Otomatis memilih mode tabel berkisi, bagan panel bercabang, atau fallback TSV.
        Mengembalikan string kosong bila Tesseract tidak tersedia atau terjadi kegagalan.
        """
        available, _ = self.check_availability()
        if not available or not self._resolved_cmd:
            return ""

        # 1. Coba deteksi bagan alur berpanel cabang terlebih dahulu.
        panels = self._detect_white_panels(image_bgr)
        if len(panels) >= 4 and self._has_side_by_side_branches(panels, image_bgr.shape[1]):
            text = self._extract_flowchart_by_panels(image_bgr, panels)
            if text.strip():
                return text

        # 2. Coba deteksi kisi tabel (baris, kolom, header gabungan, dan warna sel data).
        grid = self._detect_table_grid(image_bgr)
        if grid is not None:
            ys, xs = grid
            text = self._extract_table_by_grid(image_bgr, ys, xs)
            if text.strip():
                return text

        # 3. Fallback umum TSV.
        return self._extract_by_tsv(image_bgr)

    def extract_page_ocr(
        self,
        doc: pymupdf.Document,
        page: pymupdf.Page,
        doc_id: str,
        page_number: int,
        pdf_path: Optional[Path] = None,
    ) -> str:
        """
        Menjalankan OCR hanya jika (doc_id, page_number) termasuk target yang diizinkan.
        Jika Tesseract tidak tersedia dan `use_cache=True`, otomatis memakai cache JSON
        selama hash SHA-256 PDF masih cocok.
        """
        self._last_ocr_source = None
        if not self.is_target_page(doc_id, page_number):
            return ""

        pdf_sha256: Optional[str] = None
        if pdf_path is not None and Path(pdf_path).exists():
            pdf_sha256 = compute_file_sha256(Path(pdf_path))

        available, _ = self.check_availability()
        if not available:
            if self.use_cache and pdf_sha256:
                cached_text = self.load_cached_ocr(doc_id, page_number, pdf_sha256)
                if cached_text:
                    self._last_ocr_source = "cache"
                    return cached_text
            return ""

        image_bgr = self.extract_main_image_from_page(doc, page)
        if image_bgr is None:
            self._emit_warning(
                f"Peringatan OCR: Tidak ditemukan gambar konten utama pada {doc_id} halaman {page_number}."
            )
            return ""

        ocr_text = self.run_ocr_on_image(image_bgr)
        if ocr_text:
            self._last_ocr_source = "tesseract"
            if self.write_cache and pdf_sha256 and pdf_path is not None:
                self.save_cached_ocr(
                    doc_id=doc_id,
                    page_number=page_number,
                    file_name=Path(pdf_path).name,
                    pdf_sha256=pdf_sha256,
                    ocr_text=ocr_text,
                )
        return ocr_text


def build_ocr_cache(
    documents_dir: Path = DOCUMENTS_DIR,
    cache_dir: Path = OCR_CACHE_DIR,
    target_pages: Optional[Dict[str, Tuple[int, ...]]] = None,
    languages: str = OCR_LANGUAGES,
) -> List[Path]:
    """
    Membuat atau memperbarui file cache JSON hasil OCR otomatis dari Tesseract
    untuk seluruh target halaman (default: DOC06 halaman 137 dan 145).
    """
    extractor = TesseractOCRExtractor(
        languages=languages,
        target_pages=target_pages,
        cache_dir=cache_dir,
        use_cache=False,
        write_cache=True,
    )
    available, reason = extractor.check_availability()
    if not available:
        raise RuntimeError(reason or "Tesseract tidak tersedia untuk membangun cache OCR.")

    written_files: List[Path] = []
    for doc_id, page_numbers in sorted(extractor.target_pages.items()):
        meta = get_document_metadata(doc_id)
        if not meta:
            raise ValueError(f"Metadata untuk dokumen '{doc_id}' tidak ditemukan.")
        file_path = Path(documents_dir) / meta["file_name"]
        if not file_path.exists():
            raise FileNotFoundError(f"File PDF tidak ditemukan: {file_path}")

        pdf_sha256 = compute_file_sha256(file_path)
        doc = pymupdf.open(str(file_path))
        try:
            for page_num in page_numbers:
                if not (1 <= page_num <= len(doc)):
                    continue
                page = doc[page_num - 1]
                text = extractor.extract_page_ocr(
                    doc=doc,
                    page=page,
                    doc_id=doc_id,
                    page_number=page_num,
                    pdf_path=file_path,
                )
                if text:
                    cache_path = extractor.get_cache_path(doc_id, page_num)
                    if cache_path is not None and cache_path.exists():
                        written_files.append(cache_path)
                        print(f"[OCR Cache] Tersimpan: {cache_path} (sha256={pdf_sha256[:12]}...)")
        finally:
            doc.close()

    return written_files


if __name__ == "__main__":
    files = build_ocr_cache()
    print(f"Selesai membuat {len(files)} file cache OCR.")
