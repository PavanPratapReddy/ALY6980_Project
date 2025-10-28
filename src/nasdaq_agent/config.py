from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

from dotenv import load_dotenv


load_dotenv()


def _env(name: str, default: Optional[str] = None) -> str:
    value = os.getenv(name, default)
    if value is None:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: Optional[str] = os.getenv("ANTHROPIC_API_KEY")
    mongo_uri: str = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
    mongo_database: str = os.getenv("MONGODB_DATABASE", "nanda_agents")
    anthropic_model: str = os.getenv("DEFAULT_MODEL", "claude-3-sonnet-20240229")
    langchain_tracing_v2: bool = os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true"
    langchain_endpoint: Optional[str] = os.getenv("LANGCHAIN_ENDPOINT")
    nanda_agent_id: Optional[str] = os.getenv("NANDA_AGENT_ID")
    nanda_agent_secret: Optional[str] = os.getenv("NANDA_AGENT_SECRET")
    nanda_api_base: Optional[str] = os.getenv("NANDA_API_BASE")
    nanda_a2a_inbox: str = os.getenv("NANDA_A2A_INBOX", "/agents/{agent_id}/inbox")
    nanda_a2a_outbox: str = os.getenv("NANDA_A2A_OUTBOX", "/agents/{agent_id}/outbox")
    nanda_tls_cert_path: Optional[str] = os.getenv("NANDA_TLS_CERT_PATH")
    nanda_tls_key_path: Optional[str] = os.getenv("NANDA_TLS_KEY_PATH")


@lru_cache
def get_settings() -> Settings:
    return Settings()
