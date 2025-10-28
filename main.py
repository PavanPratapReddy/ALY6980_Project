from __future__ import annotations

import logging
import sys
from pathlib import Path

from fastapi import FastAPI

sys.path.append(str(Path(__file__).resolve().parent / "src"))

from nasdaq_agent.api import router as nasdaq_router  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

app = FastAPI(title="NASDAQ Stock Summarizer", version="0.1.0")
app.include_router(nasdaq_router)
