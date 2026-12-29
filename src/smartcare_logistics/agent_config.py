"""
SmartCare Logistics - Sub-tahap 3A: Konfigurasi Gemini API & Agent.

Mengelola konfigurasi model default `gemini-3.5-flash-lite` (pengganti resmi Google AI
untuk `gemini-2.5-flash` yang mengembalikan 404 NOT_FOUND bagi pengguna baru, dengan tetap
mendukung override melalui `SMARTCARE_GEMINI_MODEL` maupun `--model`), pembacaan aman
`GEMINI_API_KEY` dari environment variable, batas iterasi ReAct agent, dan timeout MCP/LLM
tanpa pernah menuliskan atau mencetak API key ke log maupun repr.
"""

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional

from google import genai
from google.genai import types

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_MAX_ITERATIONS = 8
DEFAULT_MCP_STARTUP_TIMEOUT_SECONDS = 30.0
DEFAULT_MCP_CALL_TIMEOUT_SECONDS = 90.0
DEFAULT_GEMINI_TIMEOUT_SECONDS = 60.0
DEFAULT_GEMINI_TEMPERATURE = 0.1
DEFAULT_GEMINI_TOP_P = 0.9

_PLACEHOLDER_KEYS = frozenset(
    {
        "your_gemini_api_key_here",
        "changeme",
        "replace_me",
        "none",
        "null",
    }
)


class GeminiConfigurationError(ValueError):
    """Dilempar ketika konfigurasi Gemini API atau parameter agent tidak valid."""


def mask_api_key(api_key: Optional[str]) -> str:
    """Mengembalikan representasi aman (ter-mask) untuk mencegah kebocoran API key di log."""
    if not api_key or not api_key.strip():
        return "<unset>"
    return "***REDACTED***"


@dataclass(frozen=True)
class AgentConfig:
    """
    Konfigurasi aman untuk Gemini API (default `gemini-3.5-flash-lite`) dan MCP Client Bridge.

    Catatan keamanan:
    - `gemini_api_key` tidak pernah dicetak di `__repr__` maupun `to_safe_dict()`.
    - API key hanya dibaca dari environment variable `GEMINI_API_KEY` atau parameter eksplisit.
    """

    model_name: str = DEFAULT_GEMINI_MODEL
    max_iterations: int = DEFAULT_MAX_ITERATIONS
    mcp_startup_timeout_seconds: float = DEFAULT_MCP_STARTUP_TIMEOUT_SECONDS
    mcp_call_timeout_seconds: float = DEFAULT_MCP_CALL_TIMEOUT_SECONDS
    gemini_timeout_seconds: float = DEFAULT_GEMINI_TIMEOUT_SECONDS
    temperature: float = DEFAULT_GEMINI_TEMPERATURE
    top_p: float = DEFAULT_GEMINI_TOP_P
    include_thoughts: bool = False
    gemini_api_key: Optional[str] = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.model_name or not self.model_name.strip():
            raise GeminiConfigurationError("model_name tidak boleh kosong.")
        if self.max_iterations < 1 or self.max_iterations > 25:
            raise GeminiConfigurationError(
                "max_iterations harus berada pada rentang 1 s/d 25."
            )
        if self.mcp_startup_timeout_seconds <= 0:
            raise GeminiConfigurationError("mcp_startup_timeout_seconds harus > 0.")
        if self.mcp_call_timeout_seconds <= 0:
            raise GeminiConfigurationError("mcp_call_timeout_seconds harus > 0.")
        if self.gemini_timeout_seconds <= 0:
            raise GeminiConfigurationError("gemini_timeout_seconds harus > 0.")
        if not (0.0 <= self.temperature <= 2.0):
            raise GeminiConfigurationError(
                "temperature harus berada pada rentang 0.0 s/d 2.0."
            )
        if not (0.0 < self.top_p <= 1.0):
            raise GeminiConfigurationError(
                "top_p harus berada pada rentang (0.0, 1.0]."
            )

    def __repr__(self) -> str:
        return (
            f"AgentConfig(model_name={self.model_name!r}, "
            f"max_iterations={self.max_iterations!r}, "
            f"mcp_startup_timeout_seconds={self.mcp_startup_timeout_seconds!r}, "
            f"mcp_call_timeout_seconds={self.mcp_call_timeout_seconds!r}, "
            f"gemini_timeout_seconds={self.gemini_timeout_seconds!r}, "
            f"temperature={self.temperature!r}, "
            f"top_p={self.top_p!r}, "
            f"include_thoughts={self.include_thoughts!r}, "
            f"gemini_api_key={mask_api_key(self.gemini_api_key)!r})"
        )

    @classmethod
    def from_env(
        cls,
        environ: Optional[Mapping[str, str]] = None,
        *,
        require_api_key: bool = False,
    ) -> "AgentConfig":
        """
        Memuat konfigurasi agent dari environment variable tanpa menyimpan API key secara statis.
        """
        env = environ if environ is not None else os.environ
        raw_key = env.get("GEMINI_API_KEY")
        cleaned_key = (
            raw_key.strip() if isinstance(raw_key, str) and raw_key.strip() else None
        )

        model_name = (env.get("SMARTCARE_GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
        try:
            max_iter = int(
                env.get("SMARTCARE_AGENT_MAX_ITERATIONS") or DEFAULT_MAX_ITERATIONS
            )
            mcp_startup_to = float(
                env.get("SMARTCARE_MCP_STARTUP_TIMEOUT_SECONDS")
                or DEFAULT_MCP_STARTUP_TIMEOUT_SECONDS
            )
            mcp_call_to = float(
                env.get("SMARTCARE_MCP_CALL_TIMEOUT_SECONDS")
                or DEFAULT_MCP_CALL_TIMEOUT_SECONDS
            )
            gemini_to = float(
                env.get("GEMINI_TIMEOUT_SECONDS") or DEFAULT_GEMINI_TIMEOUT_SECONDS
            )
            raw_temp = env.get("SMARTCARE_GEMINI_TEMPERATURE")
            temperature = (
                float(raw_temp)
                if raw_temp is not None and str(raw_temp).strip() != ""
                else DEFAULT_GEMINI_TEMPERATURE
            )
            raw_top_p = env.get("SMARTCARE_GEMINI_TOP_P")
            top_p = (
                float(raw_top_p)
                if raw_top_p is not None and str(raw_top_p).strip() != ""
                else DEFAULT_GEMINI_TOP_P
            )
        except ValueError as exc:
            raise GeminiConfigurationError(
                "Nilai konfigurasi numerik environment variable tidak valid."
            ) from exc

        cfg = cls(
            model_name=model_name,
            max_iterations=max_iter,
            mcp_startup_timeout_seconds=mcp_startup_to,
            mcp_call_timeout_seconds=mcp_call_to,
            gemini_timeout_seconds=gemini_to,
            temperature=temperature,
            top_p=top_p,
            gemini_api_key=cleaned_key,
        )
        if require_api_key:
            cfg.require_api_key()
        return cfg

    def require_api_key(self) -> str:
        """
        Memvalidasi bahwa `GEMINI_API_KEY` tersedia dan bukan placeholder sebelum Client dibuat.
        Tidak pernah memasukkan nilai API key ke pesan error.
        """
        key = (self.gemini_api_key or "").strip()
        if not key or key.lower() in _PLACEHOLDER_KEYS:
            raise GeminiConfigurationError(
                "Environment variable GEMINI_API_KEY belum diatur atau masih berisi placeholder. "
                "Atur GEMINI_API_KEY di environment sebelum menginisialisasi Gemini Client."
            )
        return key

    def to_safe_dict(self) -> Dict[str, Any]:
        """Mengembalikan ringkasan konfigurasi yang aman untuk logging/audit (API key ter-mask)."""
        return {
            "model_name": self.model_name,
            "max_iterations": self.max_iterations,
            "mcp_startup_timeout_seconds": self.mcp_startup_timeout_seconds,
            "mcp_call_timeout_seconds": self.mcp_call_timeout_seconds,
            "gemini_timeout_seconds": self.gemini_timeout_seconds,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "include_thoughts": self.include_thoughts,
            "gemini_api_key_configured": bool(
                self.gemini_api_key
                and self.gemini_api_key.strip()
                and self.gemini_api_key.strip().lower() not in _PLACEHOLDER_KEYS
            ),
            "gemini_api_key": mask_api_key(self.gemini_api_key),
        }


def sanitize_error_text(text: str, api_key: Optional[str]) -> str:
    """Menyaring kemunculan string API key dari teks error atau log jika ada."""
    cleaned = str(text or "")
    key = (api_key or "").strip()
    if key and len(key) >= 4:
        cleaned = cleaned.replace(key, "***REDACTED***")
    return cleaned


def create_gemini_client(config: Optional[AgentConfig] = None) -> genai.Client:
    """
    Membuat instance `google.genai.Client` setelah memvalidasi `GEMINI_API_KEY`.
    """
    cfg = config or AgentConfig.from_env(require_api_key=True)
    api_key = cfg.require_api_key()
    timeout_ms = int(cfg.gemini_timeout_seconds * 1000)
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )
