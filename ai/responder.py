from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Optional

import httpx

from ai.prompts import SYSTEM_PROMPT, format_event_prompt
from events.rules import Event


FALLBACK_RESPONSES: dict[str, str] = {
    "visitor_detected": "Welcome. I see you.",
    "package_delivered": "Package noted. Thank you.",
    "visitor_lingering": "Still here? Noted.",
    "package_removed": "Package has been collected.",
}


class Responder:
    def __init__(
        self,
        llm_config: dict[str, Any],
        disabled: bool = False,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self.llm_config = llm_config
        self.disabled = disabled
        self.timeout_seconds = 5.0
        self.api_key = os.environ.get(llm_config["api_key_env"])

    @staticmethod
    def fallback_for_event(event_type: str) -> str:
        return FALLBACK_RESPONSES.get(event_type, "Noted.")

    @staticmethod
    def _sanitize_response(text: str) -> str:
        cleaned = " ".join(text.strip().strip("\"'").split())
        if not cleaned:
            return ""

        cleaned = cleaned.replace("?", ".")
        words = cleaned.split()
        if len(words) > 15:
            cleaned = " ".join(words[:15]).rstrip(",;:") + "."
        return cleaned

    async def generate_response(self, event: Event) -> str:
        if self.disabled:
            return self.fallback_for_event(event.event_type)
        if not self.api_key:
            self.logger.warning("LLM API key missing. Falling back to canned response.")
            return self.fallback_for_event(event.event_type)

        payload = {
            "model": self.llm_config["model"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": format_event_prompt(event)},
            ],
            "max_tokens": int(self.llm_config["max_tokens"]),
            "temperature": float(self.llm_config["temperature"]),
        }
        endpoint = f"{self.llm_config['api_base'].rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(endpoint, json=payload, headers=headers)
                response.raise_for_status()
                data = response.json()
        except Exception as exc:
            self.logger.warning("LLM request failed: %s", exc)
            return self.fallback_for_event(event.event_type)

        raw_response = ""
        try:
            raw_response = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            self.logger.warning("Unexpected LLM response payload: %s", exc)
            return self.fallback_for_event(event.event_type)

        self.logger.debug("Raw LLM response: %s", raw_response)
        cleaned = self._sanitize_response(raw_response)
        if not cleaned:
            return self.fallback_for_event(event.event_type)
        return cleaned

    def generate_response_sync(self, event: Event) -> str:
        try:
            return asyncio.run(self.generate_response(event))
        except RuntimeError:
            # Fallback path if called from an existing event loop.
            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(self.generate_response(event))
            finally:
                loop.close()
