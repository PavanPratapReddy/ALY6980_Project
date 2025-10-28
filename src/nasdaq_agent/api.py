from __future__ import annotations

from functools import lru_cache
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from nasdaq_agent.service import NasdaqAgentService  # type: ignore
else:
    from .service import NasdaqAgentService


router = APIRouter()


@lru_cache(maxsize=1)
def get_service() -> NasdaqAgentService:
    return NasdaqAgentService()


class AnalyseRequest(BaseModel):
    ticker: str = Field(..., description="NASDAQ ticker symbol, e.g. MSFT")
    user_context: Optional[str] = Field(default=None, description="Optional additional context or user query.")
    user_id: Optional[str] = Field(default=None, description="Optional user identifier.")


class AnalyseResponse(BaseModel):
    ticker: str
    response: str
    analysis: dict


@router.get("/health")
def health(service: NasdaqAgentService = Depends(get_service)) -> dict:
    healthy = service.store.healthy() if service.store else True
    return {"status": "ok" if healthy else "degraded"}


@router.post("/analyse", response_model=AnalyseResponse)
def analyse(request: AnalyseRequest, service: NasdaqAgentService = Depends(get_service)) -> AnalyseResponse:
    ticker = request.ticker.strip().upper()
    if not ticker:
        raise HTTPException(status_code=400, detail="Ticker is required.")
    result = service.summarise(ticker, user_context=request.user_context, user_id=request.user_id)
    return AnalyseResponse(ticker=ticker, response=result["response"], analysis=result["analysis"])


@router.post("/nanda/register")
def register(service: NasdaqAgentService = Depends(get_service)) -> dict:
    outcome = service.register_with_nanda()
    if outcome is None:
        raise HTTPException(status_code=503, detail="NANDA bridge disabled or misconfigured.")
    return {"registered": True, "details": outcome}
