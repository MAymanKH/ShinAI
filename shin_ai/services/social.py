"""Member identity lookup against static core relationships."""

from __future__ import annotations

from shin_ai.data.loader import MEMBERS


def resolve_preferred_name(*, username: str | None, platform: str) -> str | None:
    """Only a configured handle on this platform identifies a participant."""
    handle = (username or "").strip().lstrip("@").casefold()
    if not handle or not platform:
        return None
    field = f"{platform}_username"
    for member in MEMBERS.values():
        if (member.get(field) or "").strip().lstrip("@").casefold() == handle:
            preferred = member.get("preferred_name")
            return str(preferred) if preferred else None
    return None
