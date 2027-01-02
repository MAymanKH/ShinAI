"""Persistent account identity links for resolving platform aliases to one canonical ID."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterable
from typing import Any

from shin_ai.utils.chat_identity import normalize_chat_id
from shin_ai.utils.db import MemoryArchive, get_archive

VALID_PLATFORMS = frozenset({"telegram", "whatsapp", "discord"})
_VALID_SOURCES = frozenset({"manual", "whatsapp"})


def _normalize_platform(platform: str) -> str:
    clean = str(platform or "").strip().lower()
    if clean not in VALID_PLATFORMS:
        raise ValueError(f"Unsupported platform: {platform!r}")
    return clean


def normalize_identity(platform: str, raw_id: int | str | None) -> str:
    """Return a canonicalized raw account identifier for one platform, or '' if invalid."""
    if raw_id is None or isinstance(raw_id, bool):
        return ""
    clean_platform = str(platform or "").strip().lower()
    raw = str(raw_id).strip()
    if not clean_platform or not raw:
        return ""
    return normalize_chat_id(clean_platform, raw)


def _is_whatsapp_pn(identity: str) -> bool:
    return identity.endswith("@s.whatsapp.net")


def _is_whatsapp_lid(identity: str) -> bool:
    return identity.endswith("@lid")


def _resolve_in_db(db: sqlite3.Connection, platform: str, normalized_id: str) -> str:
    if not normalized_id:
        return ""
    row = db.execute(
        "SELECT canonical_id FROM identity_links WHERE platform=? AND alias_id=?",
        (platform, normalized_id),
    ).fetchone()
    return str(row[0]) if row is not None else normalized_id


def _aliases_for_canonical(db: sqlite3.Connection, platform: str, canonical_id: str) -> list[str]:
    rows = db.execute(
        "SELECT alias_id FROM identity_links WHERE platform=? AND canonical_id=? ORDER BY alias_id ASC",
        (platform, canonical_id),
    ).fetchall()
    return [str(row[0]) for row in rows]


def resolve_identity(
    platform: str,
    raw_id: int | str | None,
    *,
    db: sqlite3.Connection | None = None,
    archive: MemoryArchive | None = None,
) -> str:
    """Resolve one platform account ID to its persisted canonical ID (or itself if unlinked)."""
    clean_platform = str(platform or "").strip().lower()
    normalized = normalize_identity(clean_platform, raw_id)
    if not normalized:
        return ""
    if db is not None:
        return _resolve_in_db(db, clean_platform, normalized)
    with (archive or get_archive()).connect() as conn:
        return _resolve_in_db(conn, clean_platform, normalized)


def identity_group(
    platform: str,
    raw_id: int | str | None,
    *,
    db: sqlite3.Connection | None = None,
    archive: MemoryArchive | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Return ``(canonical_id, all_ids)`` for one account, with ``canonical_id`` first."""
    clean_platform = str(platform or "").strip().lower()
    normalized = normalize_identity(clean_platform, raw_id)
    if not normalized:
        return "", ()

    def _query(conn: sqlite3.Connection) -> tuple[str, tuple[str, ...]]:
        canonical = _resolve_in_db(conn, clean_platform, normalized)
        aliases = _aliases_for_canonical(conn, clean_platform, canonical)
        members = (canonical, *(alias for alias in aliases if alias != canonical))
        return canonical, members

    if db is not None:
        return _query(db)
    with (archive or get_archive()).connect() as conn:
        return _query(conn)


def _existing_link(db: sqlite3.Connection, platform: str, alias_id: str) -> tuple[str, str] | None:
    row = db.execute(
        "SELECT canonical_id, source FROM identity_links WHERE platform=? AND alias_id=?",
        (platform, alias_id),
    ).fetchone()
    return (str(row[0]), str(row[1])) if row is not None else None


def _upsert_link(
    db: sqlite3.Connection,
    platform: str,
    alias_id: str,
    canonical_id: str,
    *,
    source: str,
    updated_at: int,
) -> None:
    db.execute(
        """INSERT INTO identity_links(platform, alias_id, canonical_id, source, updated_at)
           VALUES (?, ?, ?, ?, ?)
           ON CONFLICT(platform, alias_id) DO UPDATE SET
               canonical_id = excluded.canonical_id,
               source = excluded.source,
               updated_at = excluded.updated_at""",
        (platform, alias_id, canonical_id, source, updated_at),
    )


def _reparent_children(
    db: sqlite3.Connection,
    platform: str,
    old_canonical: str,
    new_canonical: str,
    *,
    updated_at: int,
) -> int:
    if old_canonical == new_canonical:
        return 0
    return db.execute(
        """UPDATE identity_links
           SET canonical_id = ?, updated_at = ?
           WHERE platform = ? AND canonical_id = ? AND alias_id != ?""",
        (new_canonical, updated_at, platform, old_canonical, new_canonical),
    ).rowcount


def link_identity(
    platform: str,
    alias_id: int | str,
    canonical_id: int | str,
    *,
    source: str = "manual",
    archive: MemoryArchive | None = None,
) -> dict[str, Any]:
    """Explicitly link ``alias_id`` to ``canonical_id`` while preserving a flat 1-hop graph."""
    clean_platform = _normalize_platform(platform)
    if source not in _VALID_SOURCES:
        raise ValueError(f"Unsupported identity link source: {source!r}")
    norm_alias = normalize_identity(clean_platform, alias_id)
    norm_canonical = normalize_identity(clean_platform, canonical_id)
    if not norm_alias or not norm_canonical:
        raise ValueError("Both alias_id and canonical_id must be non-empty.")
    if norm_alias == norm_canonical:
        raise ValueError("alias_id and canonical_id must be different.")

    now_ns = time.time_ns()
    with (archive or get_archive()).connect() as db:
        db.execute("BEGIN IMMEDIATE")
        target_root = _resolve_in_db(db, clean_platform, norm_canonical)

        # If the caller reverses an existing link (e.g., making an alias the new canonical ID),
        # promote norm_canonical as the new root of that equivalence class.
        if target_root == norm_alias:
            new_canonical = norm_canonical
            db.execute(
                "DELETE FROM identity_links WHERE platform=? AND alias_id=?",
                (clean_platform, new_canonical),
            )
        else:
            # Prefer a WhatsApp phone JID if the target resolves to a LID while norm_canonical is a PN.
            if (
                clean_platform == "whatsapp"
                and _is_whatsapp_pn(norm_canonical)
                and _is_whatsapp_lid(target_root)
            ):
                new_canonical = norm_canonical
                db.execute(
                    "DELETE FROM identity_links WHERE platform=? AND alias_id=?",
                    (clean_platform, new_canonical),
                )
                _upsert_link(
                    db,
                    clean_platform,
                    target_root,
                    new_canonical,
                    source=source,
                    updated_at=now_ns,
                )
                _reparent_children(db, clean_platform, target_root, new_canonical, updated_at=now_ns)
            else:
                new_canonical = target_root

        # Reparent any aliases that pointed to norm_alias so the graph stays flat (1-hop).
        _reparent_children(db, clean_platform, norm_alias, new_canonical, updated_at=now_ns)
        _upsert_link(
            db,
            clean_platform,
            norm_alias,
            new_canonical,
            source=source,
            updated_at=now_ns,
        )
        aliases = _aliases_for_canonical(db, clean_platform, new_canonical)

    return {
        "platform": clean_platform,
        "alias_id": norm_alias,
        "canonical_id": new_canonical,
        "source": source,
        "aliases": aliases,
    }


def _extract_whatsapp_lid_pn(first: str | None, second: str | None) -> tuple[str, str] | None:
    a = normalize_identity("whatsapp", first)
    b = normalize_identity("whatsapp", second)
    if not a or not b or a == b:
        return None
    if _is_whatsapp_lid(a) and _is_whatsapp_pn(b):
        return a, b
    if _is_whatsapp_pn(a) and _is_whatsapp_lid(b):
        return b, a
    return None


def record_whatsapp_links(
    pairs: Iterable[tuple[str | None, str | None]],
    *,
    archive: MemoryArchive | None = None,
) -> int:
    """Persist verified WhatsApp LID <-> phone-JID pairs in one transaction.

    Never links two phone JIDs together, never links by display name, and never
    overwrites an explicit manual link to a different phone JID. If a LID was
    previously part of a manual LID-to-LID group, the entire group promotes to
    the verified phone JID.
    """
    deduped: dict[str, str] = {}
    for first, second in pairs:
        extracted = _extract_whatsapp_lid_pn(first, second)
        if extracted is not None:
            lid_id, pn_id = extracted
            deduped[lid_id] = pn_id
    if not deduped:
        return 0

    now_ns = time.time_ns()
    changed = 0
    with (archive or get_archive()).connect() as db:
        db.execute("BEGIN IMMEDIATE")
        for lid_id, pn_id in deduped.items():
            # If the phone JID itself was manually linked to another canonical ID, follow it.
            target_canonical = _resolve_in_db(db, "whatsapp", pn_id)
            existing = _existing_link(db, "whatsapp", lid_id)
            if existing is not None:
                existing_canonical, existing_source = existing
                if existing_canonical == target_canonical:
                    continue
                if existing_source == "manual" and _is_whatsapp_pn(existing_canonical):
                    # Preserve explicit operator override to a different phone JID.
                    continue
                if _is_whatsapp_lid(existing_canonical):
                    # Promote the entire manual LID-rooted group to the verified phone JID.
                    _reparent_children(
                        db,
                        "whatsapp",
                        existing_canonical,
                        target_canonical,
                        updated_at=now_ns,
                    )
                    _upsert_link(
                        db,
                        "whatsapp",
                        existing_canonical,
                        target_canonical,
                        source=existing_source,
                        updated_at=now_ns,
                    )
            # Reparent any LIDs that pointed to this lid_id before we knew its phone JID.
            _reparent_children(db, "whatsapp", lid_id, target_canonical, updated_at=now_ns)
            _upsert_link(
                db,
                "whatsapp",
                lid_id,
                target_canonical,
                source="whatsapp",
                updated_at=now_ns,
            )
            changed += 1
    return changed


def load_whatsapp_pn_links(
    *,
    limit: int = 2_048,
    archive: MemoryArchive | None = None,
) -> list[tuple[str, str]]:
    """Load persisted WhatsApp ``(lid_jid, pn_jid)`` links, newest first."""
    if limit <= 0:
        return []
    with (archive or get_archive()).connect() as db:
        rows = db.execute(
            """SELECT alias_id, canonical_id
               FROM identity_links
               WHERE platform = 'whatsapp'
                 AND alias_id LIKE '%@lid'
                 AND canonical_id LIKE '%@s.whatsapp.net'
               ORDER BY updated_at DESC, alias_id ASC
               LIMIT ?""",
            (limit,),
        ).fetchall()
    return [(str(alias_id), str(canonical_id)) for alias_id, canonical_id in rows]


def unlink_identity(
    platform: str,
    alias_id: int | str,
    *,
    archive: MemoryArchive | None = None,
) -> bool:
    """Remove one persisted alias link. Returns True when a link was deleted."""
    clean_platform = _normalize_platform(platform)
    norm_alias = normalize_identity(clean_platform, alias_id)
    if not norm_alias:
        raise ValueError("alias_id must be non-empty.")
    with (archive or get_archive()).connect() as db:
        db.execute("BEGIN IMMEDIATE")
        deleted = db.execute(
            "DELETE FROM identity_links WHERE platform=? AND alias_id=?",
            (clean_platform, norm_alias),
        ).rowcount
    return deleted > 0


def list_identity_links(
    *,
    platform: str | None = None,
    archive: MemoryArchive | None = None,
) -> list[dict[str, Any]]:
    """Return persisted identity links ordered by platform, canonical ID, and alias ID."""
    params: list[Any] = []
    where = ""
    if platform is not None:
        where = "WHERE platform = ? "
        params.append(_normalize_platform(platform))
    with (archive or get_archive()).connect() as db:
        rows = db.execute(
            f"SELECT platform, alias_id, canonical_id, source, updated_at "
            f"FROM identity_links {where}"
            f"ORDER BY platform ASC, canonical_id ASC, alias_id ASC",
            params,
        ).fetchall()
    return [
        {
            "platform": str(row_platform),
            "alias_id": str(alias_id),
            "canonical_id": str(canonical_id),
            "source": str(source),
            "updated_at": int(updated_at),
        }
        for row_platform, alias_id, canonical_id, source, updated_at in rows
    ]
