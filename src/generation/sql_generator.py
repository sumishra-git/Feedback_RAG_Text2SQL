"""
SQL Query Generator (Section 3.10).

Calls the configured OpenAI chat model (gpt-4o-mini) with the prompt built by PromptBuilder, then parses the raw LLM
response into a clean SQL string (stripping markdown fences / stray
whitespace) and runs a basic syntax check before handing off to the
Execution Engine.
"""
from __future__ import annotations

import re

from openai import OpenAI

from src.config import settings


class SqlGenerator:
    def __init__(self, model: str | None = None, temperature: float | None = None):
        self.model = model or settings.llm_model
        self.temperature = temperature if temperature is not None else settings.temperature
        self._client: OpenAI | None = None

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(api_key=settings.openai_api_key)
        return self._client

    def generate(self, messages: list[dict[str, str]]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=settings.raw["generation"]["max_output_tokens"],
            messages=messages,
        )
        raw_text = response.choices[0].message.content
        return self._clean_sql(raw_text)

    # -- parsing / cleanup --------------------------------------------------------

    _CODE_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

    def _clean_sql(self, raw_text: str) -> str:
        text = raw_text.strip()
        fence_match = self._CODE_FENCE_RE.search(text)
        if fence_match:
            text = fence_match.group(1).strip()
        text = text.strip().rstrip(";").strip() + ";"
        self._basic_syntax_check(text)
        return text

    def _basic_syntax_check(self, sql: str) -> None:
        if not re.match(r"^\s*(SELECT|WITH)\b", sql, re.IGNORECASE):
            raise ValueError(
                f"Generated text does not look like a SELECT/CTE query: {sql[:120]}..."
            )
