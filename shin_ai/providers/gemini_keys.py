"""Gemini key loading and passive health reporting.

The key file is generated from YAML at startup. Runtime rotation never rewrites secrets;
pair health is maintained by the shared coordination backend.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from shin_ai.paths import DATA_DIR
from shin_ai.settings import AISettings, get_settings
from shin_ai.utils.logger_config import logger

GEMINI_KEYS_FILE = DATA_DIR / "gemini_keys.json"


def initialize_keys(settings: AISettings) -> None:
    """Replace the shared key file from all configured Gemini providers."""
    global _api_keys
    keys = {
        alias: key
        for provider in settings.providers.values()
        if provider.type == "gemini"
        for alias, key in provider.api_keys.items()
    }
    GEMINI_KEYS_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=GEMINI_KEYS_FILE.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(keys, temporary, indent=2)
            temporary.write("\n")
        os.replace(temporary_path, GEMINI_KEYS_FILE)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    _api_keys = None


def load_keys() -> dict[str, str]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not GEMINI_KEYS_FILE.exists():
        logger.warning(
            "Gemini key file %s is missing; start the application to generate it from config.yaml.",
            GEMINI_KEYS_FILE,
        )
        return {}
    try:
        decoded = json.loads(GEMINI_KEYS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        logger.error("Failed to load Gemini keys from %s: %s", GEMINI_KEYS_FILE, error)
        return {}
    if not isinstance(decoded, dict):
        logger.error("Gemini key file %s must contain a JSON object.", GEMINI_KEYS_FILE)
        return {}
    return {
        str(name): str(value) for name, value in decoded.items() if str(name).strip() and str(value).strip()
    }


async def get_gemini_stats_message(detailed: bool = False) -> str:
    """Return the complete report for callers without a message size limit."""
    return "\n\n".join(await get_gemini_stats_pages(detailed))


async def get_gemini_stats_pages(detailed: bool = False) -> list[str]:
    """Keep each Telegram page readable without probing Gemini or taking a lease."""
    from shin_ai.providers.gemini import get_gemini_scheduler

    providers = [provider for provider in get_settings().ai.providers.values() if provider.type == "gemini"]
    if not providers:
        return ["No Gemini chat providers configured."]

    pages = ["**Gemini chat rotation**\nEligible keys can be tried now. Remaining Google quota is unknown."]
    for provider in providers:
        snapshot = await get_gemini_scheduler(provider).health_snapshot()
        header = f"**Provider: {_label(provider.name)}**\n```\n"
        footer = "\n```"
        block = ""
        for model_lines in _format_model_health(snapshot, detailed):
            # Keep the model summary together. Repeat its name if the list
            # of key issues continues on another page.
            for index, line in enumerate(model_lines):
                separator = "\n" if index else "\n\n"
                candidate = block + separator + line if block else header + line
                if len((pages[-1] + "\n\n" + candidate + footer).encode("utf-16-le")) > 8_000:
                    if block:
                        pages[-1] = (pages[-1] + "\n\n" + block + footer).strip()
                    pages.append("")
                    title = model_lines[0].splitlines()[0] + "\n" if index else ""
                    block = header + title + line
                else:
                    block = candidate
        if block:
            pages[-1] = (pages[-1] + "\n\n" + block + footer).strip()
    return pages


def _label(value: str) -> str:
    return " ".join(value.split()).replace("`", "'")[:160]


def _format_model_health(snapshot: dict, detailed: bool) -> list[list[str]]:
    lines = []
    models = snapshot["models"]
    order = snapshot["model_order"]
    unavailable = [name for name, data in models.items() if not data["available"]]
    for rank, model in enumerate(order + unavailable, 1):
        data = models[model]
        pairs = data["pairs"]
        eligible = [pair for pair in pairs if pair["eligible"]]
        healthy = sum(pair["status"] == "healthy" for pair in eligible)
        unknown = sum(pair["status"] == "unknown" for pair in eligible)
        busy = sum(pair["busy"] for pair in pairs)
        cooling = sum(pair["cooling"] for pair in pairs)
        priority = f"#{rank}" if eligible else "unavailable"
        if any(pair["slow"] for pair in eligible):
            priority += " · slow"
        summary = (
            f"Model: {_label(model)} ({priority})\n"
            f"Eligible keys: {len(eligible)}/{data['total_keys']} | Busy: {busy} | Cooling: {cooling}\n"
            f"  Last OK: {healthy} | Unknown: {unknown} | Retryable: {len(eligible) - healthy - unknown}"
        )
        model_lines = [summary]
        if detailed:
            for pair in pairs:
                if pair["busy"]:
                    reason = "busy"
                elif pair["cooling"]:
                    expiry = pair["cooldown_until"]
                    when = (
                        datetime.fromtimestamp(expiry, UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
                        if expiry
                        else None
                    )
                    reason = pair["status"] + (f" until {when}" if when else " (temporary)")
                elif pair["slow"]:
                    reason = "slow, eligible"
                elif pair["status"] not in {"unknown", "healthy"}:
                    reason = f"retryable after {pair['status']}"
                else:
                    continue
                model_lines.append(f"• {_label(pair['key'])}: {reason}")
        lines.append(model_lines)
    return lines


_api_keys: dict[str, str] | None = None


def get_api_keys() -> dict[str, str]:
    """Read the key file once, on first use rather than at import."""
    global _api_keys
    if _api_keys is None:
        _api_keys = load_keys()
    return _api_keys
