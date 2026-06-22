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
from typing import Any, Optional, Type

import anthropic
from pydantic import BaseModel

_client: Optional[anthropic.Anthropic] = None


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
