"""Member identity lookup against static core relationships."""

from __future__ import annotations

from shin_ai.data.loader import MEMBERS


def resolve_member(*, username: str | None, platform: str) -> dict | None:
    """Look up a member by their configured handle on this platform."""
    handle = (username or "").strip().lstrip("@").casefold()
    if not handle or not platform:
        return None
    field = f"{platform}_username"
    for member in MEMBERS.values():
        if (member.get(field) or "").strip().lstrip("@").casefold() == handle:
            return member
    return None
