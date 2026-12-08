"""Settings, read from the environment (or a .env file at the project root).

Kept as a plain dataclass: a handful of values does not need a settings framework.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from finrag.models import DEFAULT_MODEL

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    # SEC asks every automated client to identify itself with a name and a contact
    # address (https://www.sec.gov/os/accessing-edgar-data). No default on purpose.
    sec_user_agent: str = field(default_factory=lambda: os.environ.get("SEC_USER_AGENT", ""))
    data_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("FINRAG_DATA", ROOT / "data"))
    )
    # "sec": SEC 10-K/10-Q filings (scope by company and fiscal year, the eval suites).
    # "documents": any document corpus under data/docs (here service-public.fr pages):
    # no company scope, prompt and refusal in the corpus's language.
    domain: str = os.environ.get("FINRAG_DOMAIN", "sec")
    collection: str = os.environ.get("FINRAG_COLLECTION", "sec_filings")
    # Empty: Qdrant in local mode under data/qdrant (one process). A URL
    # (http://qdrant:6333): a Qdrant server shared by every API replica (Kubernetes).
    qdrant_url: str = os.environ.get("FINRAG_QDRANT_URL", "")
    # Passages per embedding call. 0: fastembed's default. Lower caps memory (16 in
    # deploy/k8s, where the ingestion Job has a 2 GiB limit); results are the same.
    embed_batch: int = int(os.environ.get("FINRAG_EMBED_BATCH", "0"))
    embed_model: str = os.environ.get("FINRAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    ollama_url: str = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    # A vLLM server (OpenAI-compatible API) on our own GPU, for presets with provider "vllm".
    vllm_url: str = os.environ.get("VLLM_URL", "http://localhost:8000/v1")
    # Optional: vLLM started with --api-key. repr=False like every other secret.
    vllm_api_key: str = field(default_factory=lambda: os.environ.get("VLLM_API_KEY", ""),
                              repr=False)
    # A preset name from finrag.models.MODEL_REGISTRY; unset: finrag.models.DEFAULT_MODEL.
    model: str = os.environ.get("FINRAG_MODEL", DEFAULT_MODEL)
    # The GPU the model runs on, for the cost estimate (finrag.models.GPU_USD_PER_HOUR).
    gpu: str = os.environ.get("FINRAG_GPU", "L4")
    # Hosted models (opt-in) and tracing. repr=False: a printed Settings never shows a key.
    openai_api_key: str = field(default_factory=lambda: os.environ.get("OPENAI_API_KEY", ""),
                                repr=False)
    anthropic_api_key: str = field(
        default_factory=lambda: os.environ.get("ANTHROPIC_API_KEY", ""), repr=False)
    langfuse_public_key: str = field(
        default_factory=lambda: os.environ.get("LANGFUSE_PUBLIC_KEY", ""), repr=False)
    langfuse_secret_key: str = field(
        default_factory=lambda: os.environ.get("LANGFUSE_SECRET_KEY", ""), repr=False)
    # Langfuse Cloud, EU region (the owner's choice, 2026-11-09). The SDK's name is
    # LANGFUSE_BASE_URL; LANGFUSE_HOST is accepted too.
    langfuse_base_url: str = (os.environ.get("LANGFUSE_BASE_URL")
                              or os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com"))
    # Sign-in (Clerk): the session token is verified here; groups come from Clerk.
    clerk_publishable_key: str = os.environ.get("CLERK_PUBLISHABLE_KEY", "")
    clerk_secret_key: str = field(default_factory=lambda: os.environ.get("CLERK_SECRET_KEY", ""),
                                  repr=False)
    # Origins allowed to obtain the tokens we accept (Clerk's `azp` claim).
    site_origins: str = os.environ.get("FINRAG_SITE_ORIGINS", "https://finrag-ten.vercel.app")
    # Separates traces in Langfuse: development (here), production (Modal), eval.
    environment: str = os.environ.get("FINRAG_ENV", "development")
    # Personal data in questions, masked before the model and the traces (finrag.pii):
    # off | regex (checked numbers, emails, phones) | full (+ names, spaCy: extra `pii`).
    pii: str = os.environ.get("FINRAG_PII", "regex")
    top_k: int = int(os.environ.get("FINRAG_TOP_K", "5"))
    # Below this cosine score the best passage is not treated as evidence.
    # 0.72: calibrated on eval/suites/seed.jsonl, real 10-Ks (2026-11-07). Lowest
    # answerable best score 0.748, highest separable unanswerable 0.700. Tuned on the
    # seed suite, so NOT held-out; re-check on the Week 2 suite. See README "Status".
    min_score: float = float(os.environ.get("FINRAG_MIN_SCORE", "0.72"))

    @property
    def preset(self):
        from finrag.models import get

        return get(self.model)

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def docs_dir(self) -> Path:
        """Documents mode: one JSON file per document (finrag.documents.Document)."""
        return self.data_dir / "docs"

    @property
    def manifest_path(self) -> Path:
        return self.data_dir / "manifest.json"

    @property
    def qdrant_path(self) -> Path:
        return self.data_dir / "qdrant"

    @property
    def sec_names_path(self) -> Path:
        return self.data_dir / "company_tickers.json"


def get_settings() -> Settings:
    return Settings()
