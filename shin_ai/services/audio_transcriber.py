"""Bounded audio transcription with Gemini -> Groq -> local Whisper fallback."""

from __future__ import annotations

import asyncio
import atexit
import gc
import hashlib
import multiprocessing
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from shin_ai.services.native_work import NativeWorkLimiter
from shin_ai.services.transcription_backends import (
    BackendUnavailable,
    close_transcription_backends,
    transcribe_with_gemini,
    transcribe_with_groq,
)
from shin_ai.settings import TranscriptionSettings, get_settings
from shin_ai.utils.logger_config import logger

_MIME_SUFFIXES = {
    "audio/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/mpeg": ".mp3",
    "audio/mp4": ".m4a",
    "audio/mp3": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/flac": ".flac",
    "audio/aac": ".aac",
    "audio/webm": ".webm",
    "audio/x-m4a": ".m4a",
}


class _TranscriptionCancelled(Exception):
    pass


def _file_suffix(mime_type: str) -> str:
    normalized = (mime_type or "").split(";", 1)[0].strip().lower()
    return _MIME_SUFFIXES.get(normalized, ".ogg")


def _create_model(model_name: str, cpu_threads: int):
    from faster_whisper import WhisperModel

    return WhisperModel(
        model_name,
        device="cpu",
        compute_type="int8",
        cpu_threads=cpu_threads,
    )


def _transcribe_with_model(
    model: Any,
    audio_bytes: bytes,
    mime_type: str,
    language: str,
) -> tuple[str, str, float]:
    if not audio_bytes:
        return "", "unknown", 0.0

    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=_file_suffix(mime_type), delete=False) as temp_file:
            temp_file.write(audio_bytes)
            temp_path = temp_file.name

        language_parameter = None if language.lower() == "auto" else language
        segments, info = model.transcribe(
            temp_path,
            language=language_parameter,
            task="transcribe",
            beam_size=5,
            condition_on_previous_text=False,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )
        text = " ".join(segment.text.strip() for segment in segments if segment.text.strip())
        return (
            text,
            str(getattr(info, "language", "unknown")),
            float(getattr(info, "language_probability", 0.0)),
        )
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)


def _whisper_worker(
    connection,
    model_name: str,
    cpu_threads: int,
    language: str,
    idle_timeout_seconds: float,
) -> None:
    """Child entry point. It intentionally imports/loads Whisper only here."""
    model = None
    try:
        while connection.poll(idle_timeout_seconds):
            try:
                command = connection.recv()
            except EOFError:
                break
            if not command or command[0] == "shutdown":
                break

            _, request_id, audio_bytes, mime_type = command
            try:
                if model is None:
                    model = _create_model(model_name, cpu_threads)
                text, detected_language, probability = _transcribe_with_model(
                    model,
                    audio_bytes,
                    mime_type,
                    language,
                )
                connection.send((request_id, True, text, detected_language, probability, None))
            except BaseException as error:
                connection.send((request_id, False, "", "unknown", 0.0, repr(error)))
            finally:
                del command
                del audio_bytes
    finally:
        model = None
        gc.collect()
        connection.close()


class WhisperProcessManager:
    """Owns one serial spawned worker so native memory is fully reclaimable."""

    def __init__(
        self,
        *,
        model_name: str,
        cpu_threads: int,
        language: str,
        idle_timeout_seconds: float,
        timeout_seconds: float,
        process_context=None,
    ) -> None:
        self.model_name = model_name
        self.cpu_threads = cpu_threads
        self.language = language
        self.idle_timeout_seconds = idle_timeout_seconds
        self.timeout_seconds = timeout_seconds
        self._context = process_context or multiprocessing.get_context("spawn")
        self._lock = threading.RLock()
        self._process = None
        self._connection = None

    @property
    def running(self) -> bool:
        return bool(self._process is not None and self._process.is_alive())

    def _discard_worker(self, *, terminate: bool) -> None:
        process = self._process
        connection = self._connection
        self._process = None
        self._connection = None
        if connection is not None:
            try:
                connection.close()
            except OSError:
                # Already closed, or the worker died first. Either way the pipe
                # is unusable and the worker is being replaced.
                pass
        if process is not None:
            if terminate and process.is_alive():
                process.terminate()
            process.join(timeout=5.0)
            if process.is_alive():
                process.kill()
                process.join(timeout=2.0)

    def _start_worker(self) -> None:
        if self.running:
            return
        self._discard_worker(terminate=False)
        parent_connection, child_connection = self._context.Pipe(duplex=True)
        process = self._context.Process(
            target=_whisper_worker,
            args=(
                child_connection,
                self.model_name,
                self.cpu_threads,
                self.language,
                self.idle_timeout_seconds,
            ),
            name="shinai-whisper-worker",
            daemon=True,
        )
        process.start()
        child_connection.close()
        self._connection = parent_connection
        self._process = process
        logger.info(
            "Whisper worker started — pid=%s model=%s idle_timeout=%.0fs",
            process.pid,
            self.model_name,
            self.idle_timeout_seconds,
        )

    def transcribe(
        self,
        audio_bytes: bytes,
        mime_type: str,
        cancel_event: threading.Event | None = None,
    ) -> str:
        with self._lock:
            for attempt in range(2):
                self._start_worker()
                request_id = uuid.uuid4().hex
                try:
                    self._connection.send(("transcribe", request_id, audio_bytes, mime_type))
                    deadline = time.monotonic() + self.timeout_seconds
                    while not self._connection.poll(min(0.1, max(0.0, deadline - time.monotonic()))):
                        if cancel_event is not None and cancel_event.is_set():
                            self._discard_worker(terminate=True)
                            raise _TranscriptionCancelled
                        if time.monotonic() >= deadline:
                            self._discard_worker(terminate=True)
                            raise TimeoutError(f"Whisper exceeded {self.timeout_seconds:.0f}s timeout")
                    response = self._connection.recv()
                except (BrokenPipeError, EOFError, OSError):
                    self._discard_worker(terminate=True)
                    if attempt == 0:
                        continue
                    raise

                response_id, success, text, language, probability, error = response
                if response_id != request_id:
                    self._discard_worker(terminate=True)
                    raise RuntimeError("Whisper worker returned a mismatched response")
                if not success:
                    raise RuntimeError(error or "Whisper worker failed")
                logger.debug(
                    "Whisper transcription complete — lang=%s probability=%.2f chars=%d",
                    language,
                    probability,
                    len(text),
                )
                return text
            return ""

    def close(self) -> None:
        with self._lock:
            if self._connection is not None and self.running:
                try:
                    self._connection.send(("shutdown",))
                except (BrokenPipeError, EOFError, OSError):
                    pass
            self._discard_worker(terminate=False)


@dataclass(frozen=True, slots=True)
class _CachedTranscript:
    text: str
    provider: str
    model: str


_in_process_model = None
_in_process_model_lock = threading.Lock()
_transcription_limiter: NativeWorkLimiter | None = None
_process_manager: WhisperProcessManager | None = None
_service_lock = threading.Lock()
_transcript_cache: OrderedDict[str, _CachedTranscript] = OrderedDict()
_transcript_cache_lock = threading.Lock()


_LOG_TRANSCRIPT_MAX_CHARS = 10_000


def _format_logged_transcript(text: str) -> str:
    if get_settings().logging.content_preview_chars == 0:
        return "<hidden>"
    if len(text) <= _LOG_TRANSCRIPT_MAX_CHARS:
        return text
    return f"{text[:_LOG_TRANSCRIPT_MAX_CHARS]}..."


def _transcription_model(transcription: TranscriptionSettings, provider: str) -> str:
    if provider == "gemini":
        return transcription.gemini.model
    if provider == "groq":
        return transcription.groq.model
    if provider == "local":
        return transcription.local.model or "large-v3-turbo"
    return "unknown"


def _cache_get(audio_hash: str) -> _CachedTranscript | None:
    with _transcript_cache_lock:
        cached = _transcript_cache.get(audio_hash)
        if cached is not None:
            _transcript_cache.move_to_end(audio_hash)
        return cached


def _cache_put(
    audio_hash: str,
    text: str,
    *,
    provider: str,
    model: str,
    max_entries: int,
) -> None:
    with _transcript_cache_lock:
        _transcript_cache[audio_hash] = _CachedTranscript(text=text, provider=provider, model=model)
        _transcript_cache.move_to_end(audio_hash)
        while len(_transcript_cache) > max_entries:
            _transcript_cache.popitem(last=False)


def _clear_transcript_cache() -> None:
    with _transcript_cache_lock:
        _transcript_cache.clear()


def _get_limiter() -> NativeWorkLimiter:
    global _transcription_limiter
    if _transcription_limiter is None:
        with _service_lock:
            if _transcription_limiter is None:
                local = get_settings().transcription.local
                _transcription_limiter = NativeWorkLimiter(
                    1 if local.process_isolation else local.max_concurrent_transcriptions,
                    task_name="shinai-audio-transcription",
                )
    return _transcription_limiter


def _get_process_manager() -> WhisperProcessManager:
    global _process_manager
    if _process_manager is None:
        with _service_lock:
            if _process_manager is None:
                local = get_settings().transcription.local
                _process_manager = WhisperProcessManager(
                    model_name=local.model or "large-v3-turbo",
                    cpu_threads=local.cpu_threads,
                    language=local.language,
                    idle_timeout_seconds=local.idle_timeout_seconds,
                    timeout_seconds=local.timeout_seconds,
                )
    return _process_manager


def _get_in_process_model():
    global _in_process_model
    if _in_process_model is not None:
        return _in_process_model
    with _in_process_model_lock:
        if _in_process_model is None:
            local = get_settings().transcription.local
            logger.info("Loading in-process Whisper model '%s'...", local.model)
            _in_process_model = _create_model(local.model, local.cpu_threads)
    return _in_process_model


def _transcribe_in_process(audio_bytes: bytes, mime_type: str) -> str:
    text, language, probability = _transcribe_with_model(
        _get_in_process_model(),
        audio_bytes,
        mime_type,
        get_settings().transcription.local.language,
    )
    logger.debug(
        "Whisper transcription complete — lang=%s probability=%.2f chars=%d",
        language,
        probability,
        len(text),
    )
    return text


async def _transcribe_local(
    audio_bytes: bytes,
    mime_type: str,
    cancel_event: threading.Event,
) -> str:
    local = get_settings().transcription.local
    if local.process_isolation:
        return await asyncio.to_thread(
            _get_process_manager().transcribe,
            audio_bytes,
            mime_type,
            cancel_event,
        )
    return await asyncio.to_thread(_transcribe_in_process, audio_bytes, mime_type)


async def transcribe_audio_source(
    loader: Callable[[], Awaitable[bytes]],
    mime_type: str = "audio/ogg",
    *,
    platform: str | None = None,
    chat_id: int | str | None = None,
) -> str:
    """Download and transcribe inside one slot to bound retained audio bytes."""
    cancel_event = threading.Event()

    transcription = get_settings().transcription
    max_file_bytes = transcription.max_file_bytes

    async def run(commit) -> str:
        try:
            audio_bytes = await loader()
            if not audio_bytes:
                logger.warning("Audio download returned empty data")
                return ""
            if len(audio_bytes) > max_file_bytes:
                logger.warning(
                    "Audio rejected — bytes=%d limit=%d",
                    len(audio_bytes),
                    max_file_bytes,
                )
                return ""
            commit()

            audio_hash = hashlib.sha256(audio_bytes).hexdigest()
            if transcription.cache_enabled:
                cached = _cache_get(audio_hash)
                if cached is not None:
                    logged_text = _format_logged_transcript(cached.text)
                    logger.info(
                        "Audio transcription cache hit — provider=%s model=%s chars=%d text=%r",
                        cached.provider,
                        cached.model,
                        len(cached.text),
                        logged_text,
                        extra={
                            "event_name": "transcription.cache_hit",
                            "event_fields": {
                                "provider": cached.provider,
                                "model": cached.model,
                                "chars": len(cached.text),
                                "text": logged_text,
                                "cached": True,
                            },
                        },
                    )
                    return cached.text

            attempted_any = False
            for provider in transcription.providers:
                model = _transcription_model(transcription, provider)
                started = time.monotonic()
                try:
                    if provider == "gemini":
                        text = await transcribe_with_gemini(
                            audio_bytes,
                            mime_type,
                            platform=platform,
                            chat_id=chat_id,
                        )
                    elif provider == "groq":
                        text = await transcribe_with_groq(
                            audio_bytes,
                            mime_type,
                            platform=platform,
                            chat_id=chat_id,
                        )
                    elif provider == "local":
                        text = await _transcribe_local(audio_bytes, mime_type, cancel_event)
                    else:
                        continue
                except _TranscriptionCancelled:
                    logger.debug("Audio transcription cancelled")
                    return ""
                except BackendUnavailable as reason:
                    logger.debug(
                        "Skipping transcription provider — provider=%s model=%s reason=%s",
                        provider,
                        model,
                        reason,
                    )
                    continue
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    attempted_any = True
                    duration_ms = round((time.monotonic() - started) * 1_000)
                    logger.warning(
                        "Transcription provider failed — provider=%s model=%s duration_ms=%d: %s",
                        provider,
                        model,
                        duration_ms,
                        error,
                        exc_info=provider == "local",
                        extra={
                            "event_name": "transcription.fallback",
                            "event_fields": {
                                "provider": provider,
                                "model": model,
                                "duration_ms": duration_ms,
                            },
                        },
                    )
                    continue

                duration_ms = round((time.monotonic() - started) * 1_000)
                logged_text = _format_logged_transcript(text)
                logger.info(
                    "Audio transcribed — provider=%s model=%s chars=%d duration_ms=%d text=%r",
                    provider,
                    model,
                    len(text),
                    duration_ms,
                    logged_text,
                    extra={
                        "event_name": "transcription.completed",
                        "event_fields": {
                            "provider": provider,
                            "model": model,
                            "chars": len(text),
                            "duration_ms": duration_ms,
                            "text": logged_text,
                        },
                    },
                )
                if text and transcription.cache_enabled:
                    _cache_put(
                        audio_hash,
                        text,
                        provider=provider,
                        model=model,
                        max_entries=transcription.cache_max_entries,
                    )
                return text

            if attempted_any:
                logger.error("All configured audio transcription providers failed")
            else:
                logger.warning("No audio transcription provider was available")
            return ""
        except _TranscriptionCancelled:
            logger.debug("Audio transcription cancelled")
            return ""
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.error("Audio transcription failed: %s", error, exc_info=True)
            return ""

    return await _get_limiter().run(run, on_cancel=cancel_event.set)


async def transcribe_audio(
    audio_bytes: bytes,
    mime_type: str = "audio/ogg",
    *,
    platform: str | None = None,
    chat_id: int | str | None = None,
) -> str:
    async def load_bytes() -> bytes:
        return audio_bytes

    return await transcribe_audio_source(load_bytes, mime_type, platform=platform, chat_id=chat_id)


async def close_audio_transcriber() -> None:
    global _in_process_model, _transcription_limiter, _process_manager

    limiter, _transcription_limiter = _transcription_limiter, None
    manager, _process_manager = _process_manager, None
    if limiter is not None:
        await limiter.close()
    await close_transcription_backends()
    _clear_transcript_cache()
    if manager is not None:
        await asyncio.to_thread(manager.close)
    with _in_process_model_lock:
        _in_process_model = None
    gc.collect()


def _close_process_manager_at_exit() -> None:
    manager = _process_manager
    if manager is not None:
        manager.close()


atexit.register(_close_process_manager_at_exit)
