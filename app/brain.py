from __future__ import annotations

import json
import re
from typing import Any

import requests

from .models import ActionProposal, APIConfig
from .prompt_builder import SYSTEM_PROMPT


class LLMBrain:
    def __init__(self, config: APIConfig):
        self.config = config

    def propose_action(self, user_prompt: str) -> ActionProposal:
        content = self._call_api(user_prompt)
        payload = self._parse_json(content)
        return ActionProposal.from_dict(payload)

    def _call_api(self, user_prompt: str) -> str:
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        response = requests.post(
            f"{self.config.base_url}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {self.config.api_key}"},
            timeout=60,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    def _parse_json(self, content: str) -> dict[str, Any]:
        stripped = content.strip()
        if stripped.startswith("```"):
            stripped = self._strip_code_fence(stripped)
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            candidate = self._extract_json_object(stripped)
            if candidate is None:
                raise
            return json.loads(candidate)

    def _strip_code_fence(self, content: str) -> str:
        lines = content.splitlines()
        if not lines:
            return content
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        if lines and lines[0].strip().lower() == "json":
            lines = lines[1:]
        return "\n".join(lines).strip()

    def _extract_json_object(self, content: str) -> str | None:
        match = re.search(r"\{.*\}", content, re.DOTALL)
        return match.group(0) if match else None
