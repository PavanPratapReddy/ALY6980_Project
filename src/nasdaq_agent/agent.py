from __future__ import annotations

from typing import Any, Dict, Optional

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_anthropic import ChatAnthropic

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from nasdaq_agent.config import get_settings  # type: ignore
    from nasdaq_agent.tools import stock_snapshot_tool  # type: ignore
else:
    from .config import get_settings
    from .tools import stock_snapshot_tool


def build_agent(verbose: bool = False) -> AgentExecutor:
    settings = get_settings()

    if not settings.anthropic_api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not configured. Set it in your environment or .env file.")

    llm = ChatAnthropic(
        model=settings.anthropic_model,
        anthropic_api_key=settings.anthropic_api_key,
        temperature=0.1,
        max_output_tokens=800,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are an investment insights specialist focused on NASDAQ-listed companies. "
                    "Use the provided tools to fetch market data, then return a concise summary (~200 words) "
                    "covering price action, catalysts, analyst sentiment, and risk factors. Conclude with a "
                    "clear recommendation tag: Bullish, Neutral, or Cautious, plus supporting rationale and "
                    "reminders about market uncertainty."
                ),
            ),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )

    agent_runnable = create_tool_calling_agent(llm=llm, tools=[stock_snapshot_tool], prompt=prompt)
    return AgentExecutor(
        agent=agent_runnable,
        tools=[stock_snapshot_tool],
        verbose=verbose,
        return_intermediate_steps=True,
        handle_parsing_errors=True,
    )


def run_agent(
    executor: AgentExecutor,
    ticker: str,
    user_context: Optional[str] = None,
    chat_history: Optional[Any] = None,
) -> Dict[str, Any]:
    query = f"Analyse NASDAQ ticker {ticker}."
    if user_context:
        query += f" Additional context: {user_context}"

    payload: Dict[str, Any] = {"input": query}
    if chat_history:
        payload["chat_history"] = chat_history

    result = executor.invoke(payload)
    return {
        "response": result.get("output", ""),
        "intermediate_steps": result.get("intermediate_steps", []),
    }
