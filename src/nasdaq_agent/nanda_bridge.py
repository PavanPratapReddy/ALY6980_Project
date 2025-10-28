from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional

import requests

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from nasdaq_agent.config import Settings, get_settings  # type: ignore
else:
    from .config import Settings, get_settings


logger = logging.getLogger(__name__)


@dataclass
class NandaMessage:
    id: str
    sender: str
    payload: Dict[str, Any]
    raw: Dict[str, Any]


class NandaBridge:
    """Placeholder wrapper for the NANDA A2A HTTP interface."""

    def __init__(self, *, settings: Optional[Settings] = None, session: Optional[requests.Session] = None) -> None:
        self.settings = settings or get_settings()
        self.session = session or requests.Session()
        self.session.headers.update({"Content-Type": "application/json", "Accept": "application/json"})
        if self.settings.nanda_agent_id and self.settings.nanda_agent_secret:
            self.session.headers["X-NANDA-Agent-ID"] = self.settings.nanda_agent_id
            self.session.headers["X-NANDA-Agent-Secret"] = self.settings.nanda_agent_secret

        self._cert = None
        if self.settings.nanda_tls_cert_path and self.settings.nanda_tls_key_path:
            self._cert = (self.settings.nanda_tls_cert_path, self.settings.nanda_tls_key_path)

    def _assert_ready(self) -> None:
        if not (self.settings.nanda_api_base and self.settings.nanda_agent_id):
            raise RuntimeError("NANDA configuration incomplete; set NANDA_API_BASE and credentials.")

    def _url(self, path_template: str) -> str:
        return f"{self.settings.nanda_api_base.rstrip('/')}{path_template.format(agent_id=self.settings.nanda_agent_id)}"

    def register_agent(self) -> Dict[str, Any]:
        self._assert_ready()
        payload = {
            "agent_id": self.settings.nanda_agent_id,
            "capabilities": ["nasdaq-summary", "recommendation"],
            "description": "Summarises NASDAQ stocks using Anthropic models and yfinance data.",
        }
        url = self._url("/agents/register")
        logger.debug("Registering agent at %s", url)
        resp = self.session.post(url, data=json.dumps(payload), timeout=10, cert=self._cert)
        resp.raise_for_status()
        return resp.json()

    def poll_messages(self, limit: int = 10) -> Iterable[NandaMessage]:
        self._assert_ready()
        url = self._url(self.settings.nanda_a2a_inbox)
        resp = self.session.get(url, params={"limit": limit}, timeout=10, cert=self._cert)
        resp.raise_for_status()
        data = resp.json()
        for item in data.get("messages", []):
            yield NandaMessage(
                id=str(item.get("id")),
                sender=str(item.get("sender")),
                payload=item.get("payload", {}),
                raw=item,
            )

    def acknowledge(self, message_id: str) -> None:
        self._assert_ready()
        url = self._url(f"{self.settings.nanda_a2a_inbox}/{message_id}/ack")
        resp = self.session.post(url, timeout=10, cert=self._cert)
        resp.raise_for_status()

    def send_message(self, payload: Dict[str, Any], *, recipient: Optional[str] = None) -> Dict[str, Any]:
        self._assert_ready()
        url = self._url(self.settings.nanda_a2a_outbox)
        body: Dict[str, Any] = {"payload": payload}
        if recipient:
            body["recipient"] = recipient
        resp = self.session.post(url, data=json.dumps(body), timeout=10, cert=self._cert)
        resp.raise_for_status()
        return resp.json()
