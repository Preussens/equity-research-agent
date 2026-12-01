"""
src/utils/llm.py

Thin wrapper around the Anthropic API for all agent LLM calls.

Single responsibility: provide call_llm() that handles:
  - Structured (Pydantic) output via tool use
  - Token usage tracking (returned alongside response)
  - Model configuration in one place

Why Anthropic over OpenAI (for README):
  - claude-sonnet-4-6 has a 200K context window, useful for long SEC filings
  - Extended thinking mode (available in claude-sonnet-4-6) can be enabled
    for the thesis agent on high-complexity analyses
  - Native support for structured output via tool_use

What virattt does:
  - Wraps multiple providers (OpenAI, Anthropic, Groq, DeepSeek, Ollama)
    through a unified call_llm() that dynamically picks the provider
  - We simplify to Anthropic-only to reduce complexity and use the best
    single model rather than juggling provider configs
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Type, get_args, get_origin

import anthropic
from pydantic import BaseModel

_client: Optional[anthropic.Anthropic] = None


# ---------------------------------------------------------------------------
# Mock mode — run the whole pipeline without calling (or paying for) Claude
# ---------------------------------------------------------------------------

_mock_dir: Optional[Path] = None
_mock_calls = 0

# Values that keep the pipeline on its normal path (QA PASS ends the run)
_MOCK_VALUES = {
    "verdict": "PASS",
    "signal": "neutral",
    "recommendation": "HOLD",
    "conviction": "LOW",
    "confidence": 0.5,
    "revision_notes": "",
    "failed_criteria": [],
    "unsupported_numbers": [],
}


def enable_mock_llm(log_dir: Path) -> Path:
    """
    Switch call_llm() to mock mode. No API calls are made; every prompt that
    would have been sent is written to a new run folder under log_dir.
    Returns that run folder.
    """
    global _mock_dir, _mock_calls
    _mock_dir = Path(log_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    _mock_dir.mkdir(parents=True, exist_ok=True)
    _mock_calls = 0
    return _mock_dir


def _mock_value(name: str, annotation: Any, metadata: list) -> Any:
    if name in _MOCK_VALUES:
        return _MOCK_VALUES[name]
    if annotation is float:
        return 0.5
    if annotation is int:
        return 1
    if get_origin(annotation) is list:
        min_len = max([getattr(m, "min_length", 0) for m in metadata] + [1])
        return [f"[mock] {name} {i + 1}" for i in range(min_len)]
    return f"[mock] {name}"


def _mock_response(response_model: Optional[Type[BaseModel]]) -> Any:
    if response_model is None:
        return (
            "## Executive Summary\n\n"
            "[mock] This brief was produced with --mock-llm. No LLM was called.\n"
        )
    data = {
        name: _mock_value(name, field.annotation, field.metadata)
        for name, field in response_model.model_fields.items()
    }
    return response_model(**data)


def _log_mock_call(system_prompt: str, user_message: str,
                   response_model: Optional[Type[BaseModel]], model: str) -> int:
    """Write the prompt to disk; return a rough input-token estimate (~4 chars/token)."""
    global _mock_calls
    _mock_calls += 1
    label = response_model.__name__ if response_model else "text"
    est_tokens = (len(system_prompt) + len(user_message)) // 4
    (_mock_dir / f"{_mock_calls:02d}_{label}.md").write_text(
        f"# Mock call {_mock_calls}: {label}\n\n"
        f"- model: {model}\n"
        f"- estimated input tokens: ~{est_tokens}\n\n"
        f"## System prompt\n\n{system_prompt}\n\n"
        f"## User message\n\n{user_message}\n",
        encoding="utf-8",
    )
    return est_tokens


def get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "ANTHROPIC_API_KEY not set. "
                "Copy .env.example to .env and add your key."
            )
        _client = anthropic.Anthropic(api_key=api_key)
    return _client


# Default model — change here to switch all agents at once
DEFAULT_MODEL = "claude-sonnet-4-6"
DEFAULT_MAX_TOKENS = 4096


def call_llm(
    system_prompt: str,
    user_message: str,
    response_model: Optional[Type[BaseModel]] = None,
    model: str = DEFAULT_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> tuple[Any, int]:
    """
    Call the Anthropic API and return (parsed_response, tokens_used).

    If response_model is provided (a Pydantic class), we use tool_use to
    force structured output and parse the result into that model.

    If response_model is None, returns the raw text string.

    Token usage is always returned as the second element so callers can
    accumulate it into state["token_usage"].

    Example:
        class SentimentOut(BaseModel):
            signal: str
            confidence: float

        result, tokens = call_llm(
            system_prompt="You are a sentiment analyst.",
            user_message="Classify these headlines: ...",
            response_model=SentimentOut,
        )
        # result is a SentimentOut instance
    """
    if _mock_dir is not None:
        tokens = _log_mock_call(system_prompt, user_message, response_model, model)
        return _mock_response(response_model), tokens

    client = get_client()

    if response_model is not None:
        # Build a tool definition from the Pydantic model's JSON schema
        schema = response_model.model_json_schema()
        tools = [
            {
                "name": "structured_output",
                "description": (
                    f"Return your analysis as a structured {response_model.__name__} object."
                ),
                "input_schema": schema,
            }
        ]

        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system_prompt,
            tools=tools,
            tool_choice={"type": "tool", "name": "structured_output"},
            messages=[{"role": "user", "content": user_message}],
        )

        tokens_used = response.usage.input_tokens + response.usage.output_tokens

        # Extract the tool_use block
        for block in response.content:
            if block.type == "tool_use" and block.name == "structured_output":
                return response_model(**block.input), tokens_used

        raise ValueError(
            f"LLM did not return a tool_use block for structured output. "
            f"Raw response: {response.content}"
        )

    else:
        # Plain text response
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        tokens_used = response.usage.input_tokens + response.usage.output_tokens
        text = response.content[0].text if response.content else ""
        return text, tokens_used
