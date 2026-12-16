"""Render project-scoped client settings. Only digests go into state and logs."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import tomllib

CODEX = ".codex/config.toml"
CLAUDE_MCP = ".mcp.json"
CLAUDE_LOCAL = ".claude/settings.local.json"
DESTINATIONS = frozenset({CODEX, CLAUDE_MCP, CLAUDE_LOCAL})


def digest(content: bytes) -> str:
    return "sha256:" + hashlib.sha256(content).hexdigest()


def _toml(value: object) -> str:
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{_toml(k)} = {_toml(v)}" for k, v in value.items()) + " }"
    if isinstance(value, list):
        return "[" + ", ".join(map(_toml, value)) + "]"
    if isinstance(value, (str, bool, int, float)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False).replace("\x7f", "\\u007f")
    raise ValueError("null is not supported in Codex settings")


def _check_sections(agent: str, settings: dict) -> None:
    mcp, plugins = ("mcp_servers", "plugins") if agent == "codex" else ("mcpServers", "enabledPlugins")
    if set(settings) - {mcp, plugins, "hooks"}:
        raise ValueError(f"unsupported {agent} settings section")
    for name, section in settings.items():
        if not isinstance(section, dict) or any(not key.strip() for key in section):
            raise ValueError(f"{agent}.{name} must be an object with nonempty keys")
        for item in section.values():
            if name == mcp:
                if not isinstance(item, dict) or not any(
                    isinstance(item.get(k), str) and item[k].strip() for k in ("command", "url")
                ):
                    raise ValueError(f"{agent}.{mcp} requires a command or URL per server")
            elif name == plugins:
                enabled = item.get("enabled") if agent == "codex" and isinstance(item, dict) else item
                if not isinstance(enabled, bool) or (agent == "codex" and not isinstance(item, dict)):
                    raise ValueError(f"invalid {agent} plugin activation")
            elif not isinstance(item, list) or not all(isinstance(rule, dict) for rule in item):
                raise ValueError(f"{agent}.hooks events require arrays of rules")


def render(settings: object, agents: list[str]) -> dict[str, bytes]:
    if not isinstance(settings, dict) or set(settings) - set(agents):
        raise ValueError("settings must be an object keyed by selected agents")
    files = {}
    for agent, sections in settings.items():
        if not isinstance(sections, dict):
            raise ValueError(f"settings.{agent} must be an object")
        _check_sections(agent, sections)
        sections = {key: value for key, value in sections.items() if value}
        if agent == "codex" and sections:
            text = "\n".join(
                f"[{section}]\n" + "".join(f"{_toml(k)} = {_toml(v)}\n" for k, v in entries.items())
                for section, entries in sections.items()
            )
            if tomllib.loads(text) != sections:
                raise ValueError("Codex settings did not round-trip")
            files[CODEX] = text.encode()
        if agent == "claude":
            servers = sections.pop("mcpServers", None)
            for destination, payload in ((CLAUDE_MCP, {"mcpServers": servers} if servers else {}),
                                         (CLAUDE_LOCAL, sections)):
                if payload:
                    files[destination] = (json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    return files


def current(path: Path, destination: str) -> tuple[bool, str | None, bool]:
    """Return existence, ownership token and whether the expected file type matches."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False, None, False
    if destination not in DESTINATIONS:
        if stat.S_ISLNK(info.st_mode):
            return True, os.readlink(path), True
    elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            if os.path.samestat(info, os.fstat(fd)):
                return True, "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest(), True
    return True, None, False
