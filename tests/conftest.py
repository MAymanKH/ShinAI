"""Hermetic test configuration bootstrap."""

import dataclasses

import pytest

from shin_ai import settings as settings_module

settings_module.DEFAULT_CONFIG_PATH = settings_module.PROJECT_ROOT / "config.yaml.example"


@pytest.fixture
def override_settings(monkeypatch):
    """Patch a module's get_settings with a modified copy of the real settings.

    Application modules read configuration through get_settings() at the point
    of use, so a test changes behaviour by swapping that function rather than
    by reaching in and rebinding module constants.

        override_settings(media, "runtime", media_max_items=2)
    """

    def _override(module, section: str | None = None, **values):
        base = module.get_settings() if hasattr(module, "get_settings") else settings_module.get_settings()
        if section is not None:
            replaced = dataclasses.replace(getattr(base, section), **values)
            base = dataclasses.replace(base, **{section: replaced})
        elif values:
            base = dataclasses.replace(base, **values)
        monkeypatch.setattr(module, "get_settings", lambda: base)
        return base

    return _override


@pytest.fixture(autouse=True)
def gemini_key_file(monkeypatch, tmp_path):
    from shin_ai.providers import gemini_keys

    path = tmp_path / "data" / "gemini_keys.json"
    monkeypatch.setattr(gemini_keys, "GEMINI_KEYS_FILE", path)
    monkeypatch.setattr(gemini_keys, "DATA_DIR", path.parent)
    monkeypatch.setattr(gemini_keys, "_api_keys", None)
    return path


@pytest.fixture(autouse=True)
def token_usage_database(monkeypatch, tmp_path):
    from shin_ai.services import token_usage

    path = tmp_path / "data" / "token_usage.sqlite3"
    base = settings_module.get_settings()
    isolated = dataclasses.replace(
        base, token_usage=dataclasses.replace(base.token_usage, database_path=path)
    )
    monkeypatch.setattr(token_usage, "get_settings", lambda: isolated)
    token_usage.close_token_usage_store_sync()
    yield path
    token_usage.close_token_usage_store_sync()


@pytest.fixture(autouse=True)
def request_tracker_database(monkeypatch, tmp_path):
    from shin_ai.services import request_tracker

    path = tmp_path / "data" / "requests.sqlite3"
    base = settings_module.get_settings()
    isolated = dataclasses.replace(
        base, request_tracker=dataclasses.replace(base.request_tracker, database_path=path)
    )
    monkeypatch.setattr(request_tracker, "get_settings", lambda: isolated)
    request_tracker.close_request_tracker_store_sync()
    yield path
    request_tracker.close_request_tracker_store_sync()


@pytest.fixture(autouse=True)
def context_store_database(monkeypatch, tmp_path):
    from shin_ai.core import request_context
    from shin_ai.services import history_store
    from shin_ai.utils import context_manager

    path = tmp_path / "data" / "chat_context.sqlite3"
    base = settings_module.get_settings()
    isolated = dataclasses.replace(
        base,
        runtime=dataclasses.replace(base.runtime, context_database_path=path),
    )
    monkeypatch.setattr(history_store, "get_settings", lambda: isolated)
    monkeypatch.setattr(context_manager, "get_settings", lambda: isolated)
    history_store.reset_context_buffer()
    request_context.reset_request_context()
    yield path
    history_store.reset_context_buffer()
    request_context.reset_request_context()


@pytest.fixture(autouse=True)
def memory_archive(tmp_path, override_settings):
    from shin_ai.utils import db

    override_settings(db, "memory", database_path=tmp_path / "memories.sqlite3")
    return db.get_archive()
