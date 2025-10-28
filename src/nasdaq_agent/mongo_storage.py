from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from pymongo import MongoClient
from pymongo.collection import Collection

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from nasdaq_agent.config import get_settings  # type: ignore
else:
    from .config import get_settings


class MongoConversationStore:
    """Persist agent interactions for auditing."""

    def __init__(self, client: Optional[MongoClient] = None) -> None:
        settings = get_settings()
        self._client = client or MongoClient(settings.mongo_uri)
        self._collection: Collection = self._client[settings.mongo_database]["interactions"]

    def log(
        self,
        *,
        user_id: Optional[str],
        ticker: str,
        analysis: Dict[str, Any],
        response: str,
    ) -> None:
        document = {
            "timestamp": datetime.now(tz=timezone.utc),
            "user_id": user_id,
            "ticker": ticker.upper(),
            "analysis": analysis,
            "response": response,
        }
        self._collection.insert_one(document)

    def healthy(self) -> bool:
        try:
            self._client.admin.command("ping")
            return True
        except Exception:
            return False
