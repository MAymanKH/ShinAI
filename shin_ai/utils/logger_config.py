"""Correlated console and rotating file logging."""

from __future__ import annotations

import contextvars
import json
import logging
import multiprocessing
import sys
import warnings
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from concurrent_log_handler import ConcurrentRotatingFileHandler

if TYPE_CHECKING:
    from shin_ai.settings import LoggingSettings

warnings.filterwarnings("ignore", message=".*automatic function calling.*")
warnings.filterwarnings("ignore", message=".*unauthenticated requests to the HF Hub.*")

_SUPPRESSED_SDK_MESSAGES = (
    "automatic function calling",
    "AFC is disabled",
    "AFC will be disabled",
    "unauthenticated requests to the HF Hub",
)

_log_context: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "shinai_log_context",
    default=None,
)


_CONTEXT_FIELDS = {
    "interaction_id": "rid",
    "platform": "platform",
    "chat_id": "chat",
    "message_id": "msg",
    "user_id": "user",
}


def content_preview(text: str) -> str:
    from shin_ai.settings import get_settings

    limit = get_settings().logging.content_preview_chars
    if limit == 0:
        return "<hidden>"
    line = " ".join(text.split())
    return line[:limit] + ("..." if len(line) > limit else "")


def current_log_context() -> dict[str, str]:
    """Return a shallow copy of the bound log correlation context."""
    return dict(_log_context.get() or {})


@contextmanager
def bind_log_context(**fields):
    """Attach stable identifiers to all logs emitted in the current task."""
    current = _log_context.get() or {}
    merged = {**current, **{key: str(value) for key, value in fields.items() if value is not None}}
    token = _log_context.set(merged)
    try:
        yield
    finally:
        _log_context.reset(token)


class ApplicationLogFilter(logging.Filter):
    """Add safe formatter fields and suppress unhelpful SDK warnings."""

    def __init__(self, *, compact_context: bool = False) -> None:
        super().__init__()
        self.compact_context = compact_context

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if any(fragment in message for fragment in _SUPPRESSED_SDK_MESSAGES):
            return False

        context = _log_context.get() or {}
        record.event_name = getattr(record, "event_name", None) or (
            f"{record.module}.{record.levelname.lower()}"
        )
        context_fields = ("interaction_id", "platform") if self.compact_context else _CONTEXT_FIELDS
        record.log_context = " ".join(
            f"{_CONTEXT_FIELDS[key]}={context[key]}" for key in context_fields if context.get(key)
        )
        if record.log_context:
            record.log_context += " | "
        return True


class ThirdPartyNoiseFilter(logging.Filter):
    """Drop repeated SDK notices that do not help operate or debug the bot."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return not any(fragment in message for fragment in _SUPPRESSED_SDK_MESSAGES)


class ApplicationLogger(logging.Logger):
    """Preserve tracebacks for errors logged from an active exception block."""

    def error(self, msg, *args, **kwargs) -> None:
        if "exc_info" not in kwargs and sys.exc_info()[0] is not None:
            kwargs["exc_info"] = True
        kwargs["stacklevel"] = kwargs.get("stacklevel", 1) + 1
        super().error(msg, *args, **kwargs)


class ConsoleFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        rendered = super().format(record)
        if record.levelno >= logging.WARNING:
            rendered += f" | source={record.module}:{record.funcName}:{record.lineno}"
        return rendered


class JsonLogFormatter(logging.Formatter):
    """Write one JSON object per physical file line, including tracebacks."""

    def format(self, record: logging.LogRecord) -> str:
        context = _log_context.get() or {}
        fields = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "event": record.event_name,
            "message": record.getMessage(),
            "pid": record.process,
            "source": f"{record.module}:{record.funcName}:{record.lineno}",
        }
        for key in _CONTEXT_FIELDS:
            if context.get(key):
                fields["request_id" if key == "interaction_id" else key] = context[key]
        event_fields = getattr(record, "event_fields", None)
        if event_fields:
            fields["fields"] = event_fields
        if record.exc_info:
            fields["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            fields["stack"] = self.formatStack(record.stack_info)
        return json.dumps(fields, ensure_ascii=False, default=str)


_CONSOLE_FORMATTER = ConsoleFormatter(
    "%(asctime)s | %(levelname)-7s | %(event_name)-22s | %(log_context)s%(message)s",
    datefmt="%H:%M:%S",
)
_FILE_FORMATTER = logging.Formatter(
    "%(asctime)s.%(msecs)03d | %(levelname)-8s | %(event_name)-22s | "
    "%(module)s:%(funcName)s:%(lineno)d | %(log_context)s%(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def setup_logger(
    name: str = "shin_ai",
    *,
    log_file: Path | str | None = None,
    debug: bool = False,
    max_bytes: int = 25_000_000,
    backup_count: int = 5,
    file_format: Literal["text", "json"] = "text",
) -> logging.Logger:
    """Create one console handler and an optional rotating file handler."""
    previous_logger_class = logging.getLoggerClass()
    logging.setLoggerClass(ApplicationLogger)
    try:
        application_logger = logging.getLogger(name)
    finally:
        logging.setLoggerClass(previous_logger_class)
    application_logger.propagate = False
    for handler in application_logger.handlers[:]:
        application_logger.removeHandler(handler)
        handler.close()
    level = logging.DEBUG if debug else logging.INFO
    application_logger.setLevel(level)

    console_filter = ApplicationLogFilter(compact_context=not debug)
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(_CONSOLE_FORMATTER)
    console.addFilter(console_filter)
    application_logger.addHandler(console)

    # A spawned Whisper worker must not rotate the same file as its parent.
    is_main_process = multiprocessing.current_process().name == "MainProcess"
    if log_file is not None and is_main_process:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = ConcurrentRotatingFileHandler(
            path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(JsonLogFormatter() if file_format == "json" else _FILE_FORMATTER)
        file_handler.addFilter(ApplicationLogFilter())
        application_logger.addHandler(file_handler)

    return application_logger


_THIRD_PARTY_LOGGERS = (
    "httpx",
    "httpcore",
    "hpack",
    "pyrogram",
    "pyrogram.connection.connection",
    "pyrogram.session.session",
    "pyrogram.dispatcher",
    "discord",
    "discord.client",
    "discord.gateway",
    "discord.http",
    "whatsmeow",
    "whatsmeow.Client",
    "google_genai",
    "google_genai.models",
    "google.genai",
    "google.genai.models",
    "google.ai.generativelanguage",
    "google.api_core",
    "sentence_transformers",
    "huggingface_hub",
    "huggingface_hub.utils._http",
)

_sdk_noise_filter = ThirdPartyNoiseFilter()


def _configure_third_party_loggers(debug: bool) -> None:
    level = logging.INFO if debug else logging.WARNING
    for name in _THIRD_PARTY_LOGGERS:
        sdk_logger = logging.getLogger(name)
        sdk_logger.setLevel(logging.WARNING if name in {"httpx", "httpcore"} else level)
        if _sdk_noise_filter not in sdk_logger.filters:
            sdk_logger.addFilter(_sdk_noise_filter)


def configure_logging(settings: LoggingSettings) -> logging.Logger:
    """Apply configured logging. Called once from the composition root.

    Import-time logging is deliberately console-only at INFO: modules log while
    being imported, and reading config.yaml from disk to decide how is a
    side effect that makes the package unimportable without a valid config.
    """
    configured = setup_logger(
        log_file=settings.file,
        debug=settings.debug,
        max_bytes=settings.max_bytes,
        backup_count=settings.backup_count,
        file_format=settings.file_format,
    )
    _configure_third_party_loggers(settings.debug)
    if settings.debug:
        configured.debug("Debug logging enabled", extra={"event_name": "lifecycle.logging"})
    return configured


# Console-only defaults so importing any module is side-effect free beyond
# creating handlers; configure_logging() upgrades this once settings load.
logger = setup_logger()

_configure_third_party_loggers(False)

_root_filter = ApplicationLogFilter()
logging.getLogger().addFilter(_root_filter)
for _name in ("google_genai", "google_genai.models", "google.genai", "google.genai.models"):
    logging.getLogger(_name).addFilter(_root_filter)
