from pyrogram import Client, StopPropagation, filters
from pyrogram.types import Message

from shin_ai.handlers.common import COMMAND_HANDLER_GROUP
from shin_ai.providers.gemini_stats import (
    STATS_HEADER,
    ProviderStatsSection,
    collect_gemini_stats,
    format_model_health,
)
from shin_ai.settings import get_settings
from shin_ai.utils.rate_limit import check_gstats_rate_limit

# Telegram enforces a 4,096 UTF-16 code unit limit (8,192 bytes in UTF-16-LE).
# Stay slightly below to leave room for Markdown entities and fence markers.
TELEGRAM_MAX_MESSAGE_UTF16_BYTES = 8_000


def format_telegram_stats_pages(
    sections: list[ProviderStatsSection],
    *,
    detailed: bool = False,
) -> list[str]:
    """Split Gemini health sections into Telegram-sized Markdown pages."""
    if not sections:
        return ["No Gemini providers configured."]

    pages = [STATS_HEADER]
    for section in sections:
        header = f"**{section.title}**\n```\n"
        footer = "\n```"
        block = ""
        for model_lines in format_model_health(section.snapshot, detailed=detailed):
            # Keep the model summary together. Repeat its title line if a long
            # per-key issue list continues on the next page.
            for index, line in enumerate(model_lines):
                separator = "\n" if index else "\n\n"
                candidate = block + separator + line if block else header + line
                if (
                    len((pages[-1] + "\n\n" + candidate + footer).encode("utf-16-le"))
                    > TELEGRAM_MAX_MESSAGE_UTF16_BYTES
                ):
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


async def _reply_with_stats(msg: Message, *, detailed: bool) -> None:
    sections = await collect_gemini_stats()
    for page in format_telegram_stats_pages(sections, detailed=detailed):
        await msg.reply_text(page)


def register(client) -> None:
    """Attach the Gemini health commands to the Telegram client."""

    @client.on_message(filters.command("gstats"), group=COMMAND_HANDLER_GROUP)
    async def stats_command(client: Client, msg: Message):
        """Display Gemini API key statistics."""
        if msg.from_user:
            # Rate limit check (admin is exempt)
            wait_time = check_gstats_rate_limit(msg.from_user.id)
            if wait_time > 0:
                await msg.reply_text(
                    f"⏳ Please wait {wait_time // 60}m {wait_time % 60}s before checking stats again."
                )
            else:
                await _reply_with_stats(msg, detailed=False)
        # A command is never conversation, so it stops here even when ignored.
        raise StopPropagation

    @client.on_message(filters.command("gstats_details"), group=COMMAND_HANDLER_GROUP)
    async def stats_details_command(client: Client, msg: Message):
        """Display detailed Gemini API key statistics (admin only)."""
        if msg.from_user and msg.from_user.id == get_settings().admin_user_id:
            await _reply_with_stats(msg, detailed=True)
        raise StopPropagation
