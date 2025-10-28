from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from langchain.agents import AgentExecutor
from langchain.schema import AgentAction

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from nasdaq_agent.agent import build_agent, run_agent  # type: ignore
    from nasdaq_agent.mongo_storage import MongoConversationStore  # type: ignore
    from nasdaq_agent.nanda_bridge import NandaBridge, NandaMessage  # type: ignore
else:
    from .agent import build_agent, run_agent
    from .mongo_storage import MongoConversationStore
    from .nanda_bridge import NandaBridge, NandaMessage


logger = logging.getLogger(__name__)


def _extract_analysis(intermediate_steps: Any) -> Dict[str, Any]:
    artifacts: Dict[str, Any] = {"tools": []}
    if not intermediate_steps:
        return artifacts
    for step in intermediate_steps:
        if not isinstance(step, tuple) or len(step) != 2:
            continue
        action, observation = step
        if isinstance(action, AgentAction):
            artifacts["tools"].append(
                {
                    "tool": action.tool,
                    "input": action.tool_input,
                    "log": action.log,
                    "observation": observation,
                }
            )
    return artifacts


class NasdaqAgentService:
    """Coordinates AI agent execution, persistence, and optional NANDA communications."""

    def __init__(self, *, verbose: bool = False, enable_storage: bool = True, enable_bridge: bool = True) -> None:
        self._agent_executor: Optional[AgentExecutor] = None
        self._agent_verbose = verbose
        self.store = MongoConversationStore() if enable_storage else None
        self.bridge = NandaBridge() if enable_bridge else None

    def summarise(
        self,
        ticker: str,
        *,
        user_id: Optional[str] = None,
        user_context: Optional[str] = None,
        chat_history: Optional[Any] = None,
    ) -> Dict[str, Any]:
        logger.info("Summarising ticker %s", ticker)
        executor = self._ensure_agent_executor()
        result = run_agent(executor, ticker=ticker, user_context=user_context, chat_history=chat_history)
        analysis = _extract_analysis(result.get("intermediate_steps"))

        if self.store:
            try:
                self.store.log(user_id=user_id, ticker=ticker, analysis=analysis, response=result["response"])
            except Exception as exc:
                logger.warning("Failed to persist interaction: %s", exc)

        return {"response": result["response"], "analysis": analysis}

    def register_with_nanda(self) -> Optional[Dict[str, Any]]:
        if not self.bridge:
            logger.info("NANDA bridge disabled; skip registration.")
            return None
        return self.bridge.register_agent()

    def handle_nanda_message(self, message: NandaMessage) -> None:
        if not self.bridge:
            logger.warning("Received NANDA message but bridge disabled.")
            return
        ticker = message.payload.get("ticker")
        if not ticker:
            logger.warning("Message missing ticker: %s", message.raw)
            return
        summary = self.summarise(
            ticker,
            user_context=message.payload.get("context"),
            user_id=message.payload.get("user_id") or message.sender,
        )
        response_payload = {
            "in_reply_to": message.id,
            "ticker": ticker,
            "response": summary["response"],
            "analysis": summary["analysis"],
        }
        self.bridge.send_message(response_payload, recipient=message.sender)
        self.bridge.acknowledge(message.id)

    def _ensure_agent_executor(self) -> AgentExecutor:
        if self._agent_executor is None:
            self._agent_executor = build_agent(verbose=self._agent_verbose)
        return self._agent_executor
