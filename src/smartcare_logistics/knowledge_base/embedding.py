"""
Modul Dense Vector Embedding menggunakan model intfloat/multilingual-e5-base.
Mengelola pembuatan embedding teks 768 dimensi dengan prefix wajib (passage: dan query:),
serta validasi jumlah token untuk mencegah silent truncation.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from .config import (
    BASE_DIR,
    EMBEDDING_MODEL_NAME,
    PASSAGE_PREFIX,
    QUERY_PREFIX,
)


class EmbeddingModelNotReadyError(RuntimeError):
    """Dilempar ketika model embedding lokal belum tersedia/belum terunduh."""


def _find_hf_cached_snapshot(model_name: str = EMBEDDING_MODEL_NAME) -> Optional[Path]:
    """Mencari snapshot lengkap model HuggingFace di cache lokal tanpa koneksi jaringan."""
    repo_folder = f"models--{model_name.replace('/', '--')}"
    candidate_hub_dirs: List[Path] = []
    if os.environ.get("HF_HUB_CACHE"):
        candidate_hub_dirs.append(Path(os.environ["HF_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        candidate_hub_dirs.append(Path(os.environ["HF_HOME"]) / "hub")
    candidate_hub_dirs.append(Path.home() / ".cache" / "huggingface" / "hub")

    for hub_dir in candidate_hub_dirs:
        snapshots_dir = hub_dir / repo_folder / "snapshots"
        if not snapshots_dir.is_dir():
            continue
        for snap in sorted(snapshots_dir.iterdir(), reverse=True):
            if not snap.is_dir():
                continue
            has_weights = (snap / "model.safetensors").exists() or (
                snap / "pytorch_model.bin"
            ).exists()
            has_cfg = (snap / "config.json").exists()
            if has_weights and has_cfg:
                return snap
    return None


def check_embedding_model_availability(
    model_path_or_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Memeriksa apakah model embedding `intfloat/multilingual-e5-base` sudah tersedia di cache lokal.
    Tidak mengunduh model atau melakukan permintaan jaringan.
    """
    if model_path_or_name is not None:
        p = Path(model_path_or_name)
        if p.exists():
            has_weights = (p / "model.safetensors").exists() or (
                p / "pytorch_model.bin"
            ).exists()
            return {
                "available": has_weights,
                "source": "explicit_path",
                "resolved_path": str(p),
                "model_name": EMBEDDING_MODEL_NAME,
                "message": (
                    f"Model embedding tersedia pada path lokal '{p}'."
                    if has_weights
                    else f"Path model lokal '{p}' belum memiliki file bobot model.safetensors."
                ),
            }
        return {
            "available": False,
            "source": "explicit_name",
            "resolved_path": None,
            "model_name": model_path_or_name,
            "message": f"Model '{model_path_or_name}' tidak ditemukan secara lokal.",
        }

    local_model_dir = (
        BASE_DIR / "knowledge_base" / "model_cache" / "intfloat_multilingual-e5-base"
    )
    if (
        (local_model_dir / "model.safetensors").exists()
        or (local_model_dir / "pytorch_model.bin").exists()
    ) and (local_model_dir / "config.json").exists():
        return {
            "available": True,
            "source": "knowledge_base_model_cache",
            "resolved_path": str(local_model_dir),
            "model_name": EMBEDDING_MODEL_NAME,
            "message": f"Model embedding siap dari cache proyek ({local_model_dir}).",
        }

    hf_snapshot = _find_hf_cached_snapshot(EMBEDDING_MODEL_NAME)
    if hf_snapshot is not None:
        return {
            "available": True,
            "source": "huggingface_local_cache",
            "resolved_path": str(hf_snapshot),
            "model_name": EMBEDDING_MODEL_NAME,
            "message": f"Model embedding siap dari cache HuggingFace lokal ({hf_snapshot}).",
        }

    return {
        "available": False,
        "source": "not_cached",
        "resolved_path": None,
        "model_name": EMBEDDING_MODEL_NAME,
        "message": (
            f"Model embedding '{EMBEDDING_MODEL_NAME}' belum terunduh di cache lokal "
            f"('knowledge_base/model_cache/intfloat_multilingual-e5-base' maupun cache HuggingFace). "
            "Unduh model terlebih dahulu sesuai langkah penyiapan di README sebelum menjalankan pencarian dokumen."
        ),
    }


class EmbeddingPipeline:
    """
    Pipeline pembuatan representasi vektor dense berdimensi 768 menggunakan multilingual-e5-base.
    """

    def __init__(
        self,
        model_path_or_name: Optional[str] = None,
        *,
        local_files_only: Optional[bool] = None,
    ):
        status = check_embedding_model_availability(model_path_or_name)
        offline_env = str(os.environ.get("HF_HUB_OFFLINE", "")).strip().lower() in (
            "1",
            "true",
            "yes",
        )
        effective_local_only = (
            offline_env if local_files_only is None else bool(local_files_only)
        )

        if model_path_or_name is None:
            if status["available"] and status["resolved_path"]:
                self.model_identifier = str(status["resolved_path"])
                effective_local_only = True
            elif effective_local_only:
                raise EmbeddingModelNotReadyError(status["message"])
            else:
                self.model_identifier = EMBEDDING_MODEL_NAME
        else:
            self.model_identifier = model_path_or_name

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            self.model = SentenceTransformer(
                self.model_identifier,
                device=self.device,
                local_files_only=effective_local_only,
            )
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_identifier,
                local_files_only=effective_local_only,
            )
        except Exception as exc:
            if not status["available"]:
                raise EmbeddingModelNotReadyError(status["message"]) from exc
            raise

    def count_tokens(self, text: str) -> int:
        """
        Menghitung jumlah token aktual suatu teks menggunakan tokenizer resmi model.
        """
        tokens = self.tokenizer.encode(text, add_special_tokens=True, truncation=False)
        return len(tokens)

    def embed_passages(
        self, texts: List[str], batch_size: int = 32, show_progress: bool = False
    ) -> List[List[float]]:
        """
        Menghasilkan dense embedding untuk teks dokumen/passage.
        Secara otomatis menambahkan prefix 'passage: ' sesuai spesifikasi model E5.
        """
        prefixed_texts = [f"{PASSAGE_PREFIX}{t}" for t in texts]
        embeddings = self.model.encode(
            prefixed_texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """
        Menghasilkan dense embedding untuk teks query pencarian pengguna.
        Secara otomatis menambahkan prefix 'query: ' sesuai spesifikasi model E5.
        """
        prefixed_query = f"{QUERY_PREFIX}{query}"
        embedding = self.model.encode(
            prefixed_query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return embedding.tolist()
