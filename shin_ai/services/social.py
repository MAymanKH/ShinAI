"""Member identity lookup against static core relationships."""

from __future__ import annotations

from shin_ai.data.loader import MEMBERS
from shin_ai.platforms.models import UnifiedUser


def _username_field_for_platform(platform: str) -> str:
    """Return the member dict key holding the username for a given platform."""
    if platform == "discord":
        return "discord_username"
    if platform == "whatsapp":
        return "whatsapp_username"
    return "telegram_username"


def resolve_username_to_key(username: str, platform: str = "") -> str | None:
    """Resolve a platform username or alias to a MEMBERS dict key."""
    clean = username.lower().strip().lstrip("@")
    if not clean:
        return None

    if platform:
        field = _username_field_for_platform(platform)
        for key, data in MEMBERS.items():
            if data.get(field, "").lower() == clean:
                return key

    for key, data in MEMBERS.items():
        if data.get("telegram_username", "").lower() == clean:
            return key
        if data.get("discord_username", "").lower() == clean:
            return key
        if data.get("whatsapp_username", "").lower() == clean:
            return key

    for key, data in MEMBERS.items():
        if clean in [name.lower().lstrip("@") for name in data.get("names", [])]:
            return key
        if key.lower() == clean:
            return key

    return None


def get_platform_username_for_member(member_key: str, platform: str) -> str | None:
    """Given a member key, return the username they use on the specified platform."""
    data = MEMBERS.get(member_key)
    if not data:
        return None
    field = _username_field_for_platform(platform)
    username = data.get(field, "")
    return username if username else None


def resolve_preferred_name(
    *,
    username: str | None = None,
    first_name: str | None = None,
    platform: str = "",
) -> str | None:
    """Return the static preferred_name for a known member by username or first name."""
    if not MEMBERS:
        return None
    key: str | None = None
    if username:
        key = resolve_username_to_key(username, platform)
    if not key and first_name:
        fname = first_name.lower().strip()
        for candidate, data in MEMBERS.items():
            if fname in [name.lower() for name in data.get("names", [])]:
                key = candidate
                break
    if not key or key not in MEMBERS:
        return None
    preferred = MEMBERS[key].get("preferred_name")
    return str(preferred) if preferred else None


def resolve_member_preferred_name(user: UnifiedUser | None, platform: str = "") -> str | None:
    """Return the static preferred_name for a known member, or None if unknown."""
    if user is None:
        return None
    return resolve_preferred_name(
        username=user.username,
        first_name=user.first_name,
        platform=platform,
    )
