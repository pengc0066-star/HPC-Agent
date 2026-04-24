from __future__ import annotations

from pathlib import Path
from typing import Any

from .models import APIConfig, AppConfig, HPCConfig, Settings


def _parse_scalar(value: str) -> Any:
    stripped = value.strip()
    if not stripped:
        return ""
    if stripped.startswith(("\"", "'")) and stripped.endswith(("\"", "'")) and len(stripped) >= 2:
        return stripped[1:-1]
    lowered = stripped.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        if "." in stripped:
            return float(stripped)
        return int(stripped)
    except ValueError:
        return stripped


def _simple_yaml_load(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]

    for raw_line in text.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        line = raw_line.strip()
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()

        while stack and indent <= stack[-1][0]:
            stack.pop()
        current = stack[-1][1]

        if value == "":
            child: dict[str, Any] = {}
            current[key] = child
            stack.append((indent, child))
        else:
            current[key] = _parse_scalar(value)
    return root


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    text = config_path.read_text(encoding="utf-8")
    try:
        import yaml

        payload: dict[str, Any] = yaml.safe_load(text) or {}
    except ModuleNotFoundError:
        payload = _simple_yaml_load(text)

    api_payload = payload.get("api", {})
    hpc_payload = payload.get("hpc", {})
    settings_payload = payload.get("settings", {})

    return AppConfig(
        api=APIConfig(
            provider=api_payload["provider"],
            api_key=api_payload["api_key"],
            base_url=api_payload["base_url"],
            model=api_payload["model"],
            temperature=float(api_payload.get("temperature", 0.1)),
            max_tokens=int(api_payload.get("max_tokens", 1500)),
            max_retries=int(api_payload.get("max_retries", 3)),
        ),
        hpc=HPCConfig(
            host=hpc_payload["host"],
            port=int(hpc_payload.get("port", 22)),
            username=hpc_payload["username"],
            key_path=hpc_payload.get("key_path"),
            connect_timeout=int(hpc_payload.get("connect_timeout", 15)),
            command_timeout=int(hpc_payload.get("command_timeout", 60)),
        ),
        settings=Settings(
            log_level=str(settings_payload.get("log_level", "INFO")),
            confirm_before_exec=bool(settings_payload.get("confirm_before_exec", True)),
            max_iterations=int(settings_payload.get("max_iterations", 30)),
            log_tail_lines=int(settings_payload.get("log_tail_lines", 100)),
            polling_interval=int(settings_payload.get("polling_interval", 20)),
            async_submit=bool(settings_payload.get("async_submit", False)),
        ),
    )
