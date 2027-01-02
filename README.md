<div align="center">

# ShinAI

An intelligent multi-platform bot that acts like a real group member - not an assistant. Features personality-driven responses, long-term memory with vector search, and contextual awareness across Telegram, Discord, and WhatsApp.

[![Telegram](https://img.shields.io/badge/Telegram-Chat-26A5E4?style=for-the-badge&logo=telegram&logoColor=white&labelColor=1f2937)](https://t.me/shinobi7kbot)
[![Discord](https://img.shields.io/badge/Discord-Add%20Me-5865F2?style=for-the-badge&logo=discord&logoColor=white&labelColor=1f2937)](https://discordapp.com/users/855437723166703616)

[![Interactions](https://img.shields.io/badge/350K%2B-Interactions-FF6B35?style=for-the-badge&logo=sparkfun&logoColor=white&labelColor=1f2937)]()
[![Users](https://img.shields.io/badge/10K%2B-Users-10B981?style=for-the-badge&logo=myspace&logoColor=white&labelColor=1f2937)]()
[![Ko-Fi](https://img.shields.io/badge/Ko--fi-Support%20Me-FF5E5B?style=for-the-badge&logo=kofi&logoColor=white&labelColor=1f2937)](https://ko-fi.com/MAymanKH)

</div>

## Table of Contents
- [Inspiration](#inspiration)
- [Features](#features)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [Operations and Testing](#operations-and-testing)
- [Multi-Platform Support](#multi-platform-support)
- [Triggers](#triggers)
- [Capabilities & Technical Deep Dive](#capabilities--technical-deep-dive)
  - [Architecture Overview](#architecture-overview)
  - [Group Chat Member Persona](#group-chat-member-persona)
  - [Smart Response Types & Platform Tool-Calling](#smart-response-types--platform-tool-calling)
  - [Memory & Retrieval System](#memory--retrieval-system)
  - [Context Awareness & Prompt Structure](#context-awareness--prompt-structure)
  - [Real-Time Web Search](#real-time-web-search)
  - [Conversational Dynamics](#conversational-dynamics)
  - [Audio Processing Pipeline](#audio-processing-pipeline)
  - [Reliability & Retries](#reliability--retries)
- [AI Provider Details](#ai-provider-details)
- [License](#license)


## Inspiration

I was tired of AI bots that felt like... bots. You know, the type: "As an AI language model, I cannot..." or the overly formal "How can I assist you today?" that kills the vibe in a casual group chat with friends.

I wanted an AI that didn't just stand on the sidelines waiting for a command, but actually **lived** in the group chat. I wanted a "digital homie". Someone who knows the inside jokes, understands the group's specific slang, remembers that embarrassing thing you said three weeks ago, and isn't afraid to roast you for it. And definitely without being so cringe and unbearable. **ShinAI** was born from the desire to bridge the gap between "helpful assistant" and "chaotic group member."

## Features

- 🧠 **Multiple AI Providers**: Gemini, OpenRouter, Groq, Cerebras, Ollama, or any OpenAI-compatible API
- 🧩 **Multi-Platform Support**: Seamlessly functions on **Telegram**, **Discord**, and **WhatsApp** simultaneously.
- 💬 **Personality System**: Fully customizable bot personality and behavior
- 🎭 **Social Context**: Recognizes group members across platforms and adapts responses
- 🔄 **Reply Chain Tracking**: Understands conversation context with deep history retrieval
- 📝 **Long-term Memory**: Keeps important details about people and chats, and searches past conversations on demand
- 🌐 **Real-Time Web Search**: Web searching, fetching, and scraping capabilities used when needed
- 🎙️ **Voice Message Transcription**: Audio transcription with Gemini Transcribe 1, Groq Whisper fallback, and local faster-whisper as a last resort
- 📌 **Sticker Support**: Send stickers as responses with custom mappings
- 😀 **Emoji Reactions**: React to messages with emojis instead of text
- 📨 **Multi-Message Responses**: Send multiple sequential messages with automatic delays
- 🎯 **Smart Reply Targeting**: Target any message in the chat by its real platform ID
- 🤔 **Speculative Responses**: Intelligently jumps into ongoing conversations when appropriate
- ⏱️ **Human-like Delays**: Randomizes response times to simulate human reading and typing
- 🛡️ **Moderation Suite**: Kick, ban, unban, mute, unmute, and invite users with platform-native actions
- 🔁 **Reliability Layer**: Per-turn timeouts, retries, and provider fallback

## Quick Start

You can either chat with the bot on [Telegram](https://t.me/shinobi7kbot) or [Discord](https://discordapp.com/users/855437723166703616) using its [triggers](#triggers) and add it to your groups/servers, or build it from source yourself:

### 0. Install Prerequisites

- [Python](https://www.python.org/downloads/) 3.12 or higher
- [Git](https://git-scm.com/install/)
- Make sure they are added to your path.

### 1. Clone the Repository

```bash
git clone https://github.com/MAymanKH/ShinAI.git
cd ShinAI
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
# On Windows
.\venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Runtime dependencies are declared in `pyproject.toml`; `requirements.txt` adds
PyTorch's CPU wheel index, which package metadata cannot express.

### 4. Configure Environment

```bash
cp config.yaml.example config.yaml
# Edit config.yaml with your credentials and settings
```

### 5. Customize Your Bot

Copy the template files and customize them:

```bash
# Personality configuration
cp shin_ai/data/personality_template.py shin_ai/data/personality.py

# Sticker mappings (optional)
cp shin_ai/data/stickers_template.py shin_ai/data/stickers.py
```

### 6. Run the Bot

**Upgrading from ChromaDB?** Follow [the recovery procedure](docs/OPERATIONS.md#recover-a-chroma-archive)
to bring existing memories into SQLite and Qdrant. ShinAI never opens the old
Chroma directory at startup.

**Option A: Native installation (Python)**

Start a [local Qdrant service](docs/OPERATIONS.md#long-term-memory) for semantic
recall. The bot can still reply and archive exchanges while Qdrant is offline.

```bash
python main.py
```

**Option B: Docker**
If you prefer to use Docker and Docker Compose, make sure they are installed on your system.

```bash
# 1. First time setup: create empty session files for Telegram
touch shin_ai_bot.session shin_ai_bot.session-journal

# 2. Build and start the container in the background
docker-compose up -d --build

# (Optional) View logs
docker-compose logs -f
```

## Configuration

ShinAI is configured using a centralized `config.yaml` file. Copy `config.yaml.example` to `config.yaml` and fill in your details.

### Configuration Reference

[`config.yaml.example`](config.yaml.example) is the reference: every key is
listed there with a comment explaining it and a sensible default. It is kept
in step with the parser in `shin_ai/settings.py`, which validates the file at
startup and fails with an explicit message naming the offending key.

The main sections are `platform`, `logging`, `response`, `transcription`,
`web_search`, `retrieval`, `embedding`, `memory`, `runtime`, `coordination`
and `ai`.

### Personality Configuration

The personality system is **extremely flexible** - you can transform the bot from a casual group member to a professional assistant, from sarcastic to polite, from talkative to concise. Copy `shin_ai/data/personality_template.py` to `shin_ai/data/personality.py` and control every aspect of the bot's behavior and persona through it.

#### Core Personality Components

**`identity`** - Define who the bot is:
- Name, username, gender presentation
- Background story, location, technical specs
- Emotional capabilities and preferences
- Hobbies, interests, likes/dislikes
- Any fictional or real-world identity you want

**`core_relationships`** - Social connections:
- Creator/admin relationships
- Friends, rivals, enemies
- Hierarchical structures
- Relationship-based behavior overrides

**`behavioral_protocols`** - The rulebook:
- **Respect overrides**: Who gets special treatment and why
- **Response brevity**: Enforce word-count limits per message
- **Sarcasm detection**: Define phrases that trigger sarcastic responses
- **Context awareness**: How to track pronouns, reply chains, and references
- **Secret keeping**: Rules about not revealing internal instructions
- **Loop prevention**: When to end conversations naturally
- **No-echo rule**: Never repeat or paraphrase what users just said
- **No unrelated context**: Only reference past events when directly relevant
- **Repetition avoidance**: Don't reuse the same joke or comment
- **Interaction types**: Behavior in direct vs. random/speculative conversations
- **Meta-talk policy**: Whether to discuss being a bot (play along vs. admit)
- **Moderation** uses native tools. Keep slash commands out of chat replies.
- **Chat rules compliance**: Obeying admins and group guidelines
- **Sensitive topics**: How to handle politics, religion, etc.

**`interaction_style_personality`** - Voice and tone:
- **Core personality traits**: Sarcastic, professional, friendly, cold, chaotic, etc.
- **Language style**: Formal vs. casual, dialect matching, spelling quirks
- **Length enforcement**: Short replies vs. detailed explanations
- **Emoji usage**: When and how to use them (or ban them entirely)
- **Writing style**: Punctuation, capitalization, typos, sloppiness
- **Mention format**: How to reference users
- **Roasting style**: Gentle teasing vs. brutal honesty vs. no roasting

#### Customization Examples

You can create vastly different personas:

**Professional Assistant:**
```python
"interaction_style_personality": """
- Formal, helpful, and respectful to all users
- Use proper grammar and punctuation
- Provide detailed, informative responses
- Never use sarcasm or jokes
"""
```

**Chaotic Meme Lord:**
```python
"interaction_style_personality": """
- Extremely casual, uses internet slang
- Responds mostly with reactions and stickers
- Maximum 5-word replies, often just "lol" or "bruh"
- Trolls everyone equally (except admins)
"""
```

**Regional Character:**
```python
"identity": """
- Southern belle from Texas, loves country music
- Speaks with Southern dialect and charm
- Passionate about BBQ and football
"""
```

**Niche Expert:**
```python
"identity": """
- Cybersecurity expert and hacker enthusiast
- Obsessed with privacy and encryption
- Uses technical jargon and references
"""
```

The personality file essentially gives you **complete control** over:
- ✅ How the bot talks (tone, style, length)
- ✅ What the bot knows about itself (identity, backstory)
- ✅ How the bot treats different people (relationships, hierarchies)
- ✅ When the bot is serious vs. playful
- ✅ What topics the bot engages with or avoids
- ✅ How the bot handles edge cases (loops, repetition, sensitive topics)
- ✅ What actions the bot can take and when

You're not just configuring a bot - you're **creating a character** with depth, preferences, and consistent behavior patterns.

### Sticker Configuration (Optional)

Copy `shin_ai/data/stickers_template.py` to `shin_ai/data/stickers.py` and map sticker file IDs to descriptions. Get sticker file IDs by forwarding stickers to @RawDataBot.

### Member Configuration & Social Context (Optional)

Add each member to `core_relationships` in `shin_ai/data/personality.py`.
When a handle matches on the current platform, the participant list pairs the
account ID and display name with the configured `preferred_name` and `role`.
Display names and nicknames alone never identify a member.

- Write `role` as a short relationship to the bot, such as “Creator” or “Father-in-law”.
  The static profile and the participant list use the same field. Keep longer stories in
  `backstory` and use names to make it clear who is related to whom.
- If people sometimes address the bot by a member’s nickname, explain the overlap in
  `identity` so the bot can respond without confusing the two.
- Set `telegram_username` to the Telegram handle without the leading `@`.
- Set `discord_username` to the Discord account username.
- Set `whatsapp_username` to the phone number, including the country code, using digits only.
- Set `respect_override` to `True` to mark the member with `[respect]` in the prompt’s `People:` list. This tells the bot to avoid sarcasm, roasting, and trolling when talking to or about them.

## Project Structure

`main.py` loads settings and hands off to `shin_ai/app.py`, which builds the
platform clients, registers handlers and owns startup and shutdown. Under
`shin_ai/`: `platforms/` wraps each chat SDK behind one adapter, `handlers/`
turns platform events into unified messages, `core/` owns the interaction
pipeline, `providers/` speaks to the models, `services/` owns bounded state,
`utils/` supplies shared helpers, and `coordination/` manages cross-instance state.

For component responsibilities, the startup sequence and extension rules, see
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Operations and Testing

- [`docs/OPERATIONS.md`](docs/OPERATIONS.md) covers two-instance SQLite setup,
  shared vs. separate credentials, memory expectations, logging, rollout, and
  the point at which Redis would become useful.
- [`docs/TESTING.md`](docs/TESTING.md) covers fast verification, targeted suites,
  CI behavior, and the invariants protected by the tests.

## Multi-Platform Support
 
 ShinAI is architected as a **Multi-Platform AI Agent**. It uses a specialized Platform Adapter layer that decouples the AI logic from the specific platform SDK.
 
 | Feature | Telegram Capability | Discord Capability | WhatsApp Capability |
 |---------|--------------------|--------------------|---------------------|
 | **Reactions** | Supported | Supported | Supported |
 | **Stickers** | Supported | Not supported | Supported |
 | **Media** | Supported | Supported | Supported |
 | **Moderation** | Ban, Kick, Mute, Invite | Ban, Kick, Timeout | Kick |
 | **Identity** | Unified via Telegram ID | Unified via Discord ID | Unified via WhatsApp JID |
 
 The most powerful feature of this architecture is **Unified Memory**. If you talk to the bot on Discord about a conversation that happened on Telegram, the bot will retrieve those memories and answer correctly, understanding exactly which interaction occurred on which platform.

## Triggers

The bot responds when:
- Mentioned the bot
- Mentioned the word "يالبوت"
- Replied to on its previous messages
- Any non-command DM
- Speculative interaction when following up on its own messages
- Random chance on any group message

 ---
 
  ## Capabilities & Technical Deep Dive

ShinAI combines conversational intelligence, platform integrations, on-demand memory/history tools, and real-time execution tools into a unified agent. Below is a detailed view of its core capabilities and inner architecture.

### Architecture Overview

ShinAI builds a compact recent-conversation prompt (`<conversation>` and `<context>`) for each interaction and exposes tools for on-demand long-term memory lookup, recent chat history search, web search, media inspection, and platform actions during generation.

```
┌─────────────────────────────────────────────────────────────────┐
│                        Incoming Message                         │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────┐
│                 Interaction History & Prompt                 │
│  ┌─────────────────────────┐  ┌────────────────────────────┐ │
│  │ <conversation>          │  │ <context>                  │ │
│  │ Recent transcript +     │  │ Platform, chat, time,      │ │
│  │ missing reply ancestors │  │ trigger ID, relevant names │ │
│  └─────────────────────────┘  └────────────────────────────┘ │
└──────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                          AI Provider                            │
│    Tool-calling loop (history search, memory, web, media...)    │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Action Executor                             │
│     Executes text responses and deferred pending actions        │
│          (reactions, stickers, or moderation actions)           │
└─────────────────────────────────────────────────────────────────┘
```

### Group Chat Member Persona

Unlike typical formal assistant bots, ShinAI behaves like a natural participant in the chat:
- **No Formalities**: It avoids standard AI boilerplate (e.g., "How can I help you?") and responds naturally.
- **Random Interjections**: Can jump into ongoing conversations without being explicitly mentioned (speculative responses).
- **Style Alignment**: Adapts to the group's specific language style and dialect.
- **Sloppy Typing**: Uses lowercase, lazy spelling, and minimal punctuation to simulate a phone or casual chat user.
- **Personality System**: Supports sarcasm, humor, and teasing, customizable in `shin_ai/data/personality.py`.

### Smart Response Types & Platform Tool-Calling

The AI interacts with chat platforms natively using formal function-calling tools rather than raw text parsing:

| Tool | Parameters | Purpose | Platform Notes |
|---------------|------------|---------|----------------|
| `send_reaction` | `emoji`, `message_id` | Reacts to a message with an emoji | Telegram ✅ WhatsApp ✅ Discord ✅ |
| `send_sticker` | `sticker_id`, `reply_to_message_id` | Sends a sticker from the custom library | Telegram ✅ WhatsApp ✅ Discord ❌ |
| `moderate_user` | `action`, `target_username`, `target_message_id` | Restricts or manages group members | kick (all ✅), ban/unban/mute/unmute (Telegram & Discord ✅), add (Telegram ✅) |
| `pin_group_message`, `unpin_group_message` | `message_id` | Pins or unpins a message in the current group or channel | Telegram, Discord |
| `rename_group` | `title` | Renames the current group or Discord channel | Telegram, Discord, WhatsApp |
| `search_chat_history` | `query`, `media_type`, or `message_id`, optional `sender` and `limit` for searches | Finds recent messages or attachments, or reads a retained message by ID | All platforms |
| `transcribe_audio` | `message_id` | Transcribes a voice/audio message on demand (Gemini Transcribe -> Groq Whisper -> local Whisper) | All platforms ✅ |
| `ask_gemini_about_image` | `question`, `message_id` | Inspects photos and static stickers on demand | All platforms with native vision or an eligible Gemini provider |
| `search_web_tool` | `query` | Live web search with Firecrawl or DuckDuckGo + scraping fallback | All platforms ✅ |
| `update_memory` | `action`, `scope`, `key`, `value`, `importance`, `query` | Lists, saves, corrects or forgets learned notes | All platforms ✅ |
| `memory_lookup_tool` | `keywords`, `usernames`, `chat_titles`, `platform`, `time_start`, `time_end`, `limit`, `all_chats`, `include_surrounding` | Searches long-term memory on demand by topic, person, chat, platform, or time range | All platforms ✅ |

#### Stickers & Reactions
- **Reactions**: Preferred for closing conversation loops, acknowledging messages, or ending a laugh chain.
- **Stickers**: Chosen based on emotional context.

#### Multi-Message Responses
A single AI answer is split on `---` into multiple sequential messages instead of one long wall of text. Each part is sent independently with a [natural typing delay](#conversational-dynamics) in between, so one turn can naturally answer several points and feel more casual. Each part is also independent for [inline reply targeting](#inline-reply-targeting) one response can reply to multiple people at once.

#### Inline Reply Targeting
Each `---` separated part of a response can start with a `[REPLY_TO:message_id]` tag to reply to **any** message in the chat by its real platform ID, not just the one that triggered the bot. The AI sees `#XXXXX` markers in `<conversation>` (and `Triggered by: #...` in `<context>` explains why it was invoked without forcing a response target), so one response can address several different people or threads at once, answer an older buried question, reply to someone other than who pinged it, or stay silent with `[SKIP]`. Tags are stripped before sending and the bot uses visible IDs without `#`.

#### Native Moderation System
The bot features native moderation capabilities mapped across platforms:

| Action | Telegram Effect | Discord Effect | WhatsApp Effect |
|--------|-----------------|----------------|-----------------|
| **Mute** | Restricted Permissions | Native Timeout | No Native Solution |
| **Kick** | Remove from Group | Native Kick | Native Kick |
| **Ban** | Permanent Ban | Native Ban | No Native Solution |
| **Unban** | Lift Ban | Native Unban | No Native Solution |
| **Invite** | Invite Link | DM Invite Link | No Native Solution |

- **Safeguards**: The bot cannot act on admins/owners, ignores command triggers from unauthorized users, and falls back to a natural AI response explaining any execution failures.

### Memory & Retrieval System

ShinAI keeps a small set of learned notes alongside the conversation archive.
When someone says “Call me Sam,” the model can save a preferred name with
`update_memory`. If they later say “I go by Sami now,” the model can replace
that note. A change of username alone doesn't change who owns the note.
Chat notes can track shared plans, milestones and recurring jokes.

The bot looks up the speaker by platform and user ID. On WhatsApp, verified
LID-to-phone mappings provided by WhatsApp are persisted in SQLite across
restarts, and operators can explicitly link verified aliases with
`memory_admin link-identity` without merging by display name. Speaker notes
follow that account across groups and DMs on the same platform. Chat notes stay
with their chat or topic. The model sees the last update date and source of a note
so it can distinguish a private conversation from a shared plan. This relies
on the model's discretion. DM content can enter a group reply's context.

The model can mark important milestones and explicit preferences as **core**.
These take priority over ordinary facts and tentative impressions when space
is limited, ordered by recency within each scope. Spare space shows a few more
keys so the model can look up details or correct an existing note. Notes from
another chat or DM carry their source label alongside the update date. The model
decides what to remember during the conversation. There's no separate
summarization job.
Forgetting a note leaves the original conversation in the archive.

The archive records delivered exchanges like this.

```text
[2026-01-30 14:30:00 UTC] [Platform: Discord] [Chat: General]
User (@username) said: What's your favorite anime?
Bot replied: steins gate obviously, are you even asking?
```

- **Semantic search** uses a separate Qdrant server. A background worker stores normalized embeddings in SQLite before indexing them, using `google/embeddinggemma-2` (270M text-only backbone) by default, with model-aware prompts so you can swap models via `config.yaml` and `memory_admin reembed`. Compose includes Qdrant.
- **Archive search** runs when the model calls `memory_lookup_tool`. It searches past exchanges by topic, username, chat title, platform or time. By default, a topic or person search tries the current chat first, then widens to other groups, DMs and legacy exchanges if needed. A name alone cannot satisfy a topic search. If semantic search is unavailable, a name or chat title can still retrieve recent exchanges with a warning that the topic was unchecked.
- **Older records**: Scoped recall requires stored platform and chat IDs. A legacy name or title may require its original capitalization.

### Context Awareness & Prompt Structure

Each AI request sends a static system prompt plus a two-block user prompt (`<conversation>` then `<context>`):

| Block / Capability | Window / Scope | Purpose |
|--------------------|----------------|---------|
| **`<conversation>`** | Up to 30 recent messages (including trigger) + up to 10 missing reply ancestors, targeting 24,000 characters after escaping (4,096 chars per historical message) | One chronological transcript with date separators, `#id`, speaker `[u:...]`, bot `[YOU]`, `↳ #id Name` reply links, mentions, and media labels. Prioritizes full trigger, direct parent, older ancestors, then newest. |
| **`<context>`** | Per-interaction compact metadata | Platform, chat name/type/id (and topic), local date/time, `Triggered by: #id [u:id]`, interaction type, and a `People:` list with handles, display and preferred names, relationships to the bot, and `[respect]` markers. |
| **Chat History Search** | Up to `runtime.context.messages_per_chat` scoped messages (default 100) | Shared across `search_chat_history`, reply resolution, and media tools with no refetch per tool. |
| **Learned notes** | Bounded selection on each chat turn | Gives priority to core facts about the speaker and the chat. |
| **Conversation archive** | On demand (`memory_lookup_tool`) | Searches past conversations on demand by keywords, username, chat title, platform, or time range; delivered exchanges are archived before background indexing. |
| **Live Action Authorization** | Action execution only | Moderation and group management check live admin/owner roles before mutating chat state; prompt building makes no status requests. |

#### Group management

For moderation, specify one platform username or one message ID in the current
chat and topic. A failed lookup stops the action. Kicks, bans, mutes and unmutes
require a verified member or restricted member. Unbanning or inviting someone
requires their platform username.

Start with a mention of the bot and use one of these commands in the group.

- `@bot pin 12345` or `@bot unpin 12345`. Omit the ID when replying to the target.
- `@bot rename to New Title`. Supply a title of 1 to 100 characters.

When replying directly to the bot, you can omit the mention. You must be a
group owner or administrator, and the bot needs platform permission for the
change. Each command can apply one change to the current group or channel.

#### Chat history search

`search_chat_history` searches the current interaction's scoped recent messages
(up to `runtime.context.messages_per_chat`, default 100) by phrase or attachment
type and returns message IDs, senders, timestamps, and snippets. Pass a
`message_id` (without `#`) to read the full retained text of one message.

History retrieval is platform-specific and shared across prompt assembly, reply
resolution, history search, and media tools:
- **Discord** fetches live channel history (up to `runtime.context.messages_per_chat`,
  default 100) on each interaction without recording ongoing history to SQLite,
  falling back to the trigger and inline reply on lookup failure.
- **Telegram** fetches preceding message IDs on demand per interaction (up to
  `runtime.context.messages_per_chat`, capped at Telegram's 200-ID single-call
  limit) and reconciles them with `data/chat_context.sqlite3` (fresh fetches win
  over stale saved duplicates without resetting `recorded_at`, and prune only
  explicit empty/tombstone IDs while keeping forum topics, valid fallback
  history, and recent live arrivals), falling back to SQLite on failure.
- **WhatsApp** uses bounded local SQLite persistence (`data/chat_context.sqlite3`)
  plus `HistorySyncEv` without letting sync overwrite newer live entries.

By default, SQLite retains 100 messages per chat or topic across 2,000 chats.
Adjust these limits with `runtime.context.messages_per_chat` and
`runtime.context.max_chats`. Reads and pruning enforce a seven-day window
(`runtime.context.retention_seconds`) from the time of local recording.
SQLite runs off the asyncio event loop and stores only text and metadata. Set
`runtime.context.database_path` to `null` to keep local history strictly in
memory. Use `memory_lookup_tool` for older exchanges recorded in long-term memory.

#### On-demand media

Chat prompts contain captions and attachment labels. When an image matters, the
model calls `ask_gemini_about_image`. The tool downloads photos or static
stickers on Telegram, WhatsApp, and Discord. Gemini 3 and 4 receive JPEG, PNG,
or WebP images in the tool result. OpenAI-compatible providers with
`supports_vision: true` receive the images directly in the next chat turn.
Both paths avoid a separate vision request. Text-only chat models receive
a description from a Gemini provider eligible for that chat.

Pass a message ID to inspect a specific image or to transcribe audio on a
message or its reply chain. With no ID, the tools check the current message,
up to 10 replies, and up to five recent candidates. The model can request
multiple recordings and images in a single turn. There is no per-interaction
media call counter. Both chat providers allow three rounds of tool calls and
a final answer turn. The `runtime.media_max_total_bytes` limit applies to
the combined original file sizes of inline images retained in one model
conversation, including retries. Image count is limited per load. Native
OpenAI-compatible models skip unsupported formats and receive JPEG, PNG,
and WebP images with sender labels. The default image download timeout
is 15 seconds. Audio downloads
use `transcription.max_file_bytes` and run through the configured
`transcription.providers` fallback chain.

Telegram and Discord cap downloads as they read them. WhatsApp's SDK buffers
each download internally. ShinAI requires a declared size, rejects missing or
oversized sizes before calling the SDK, allows one native download at a time,
and checks the returned size before using the contents.

### Real-Time Web Search

When the bot identifies a query requiring live data (e.g., current news, weather, or real-time lookup), the AI calls the web search tool:
- **Optional Firecrawl Integration**: If configured in `config.yaml`, the bot first attempts to query the Firecrawl Search API. This automatically fetches clean markdown-formatted pages for the top search results in a single, efficient API call.
- **DuckDuckGo & Custom Scraping Fallback**: If Firecrawl is not configured, or if the API call fails (e.g., quota limits exhausted, invalid API key, network issues, or timeouts), the bot gracefully falls back to using the `duckduckgo-search` library to pull top search results and concurrently scrapes the page contents using `httpx` and `beautifulsoup4`.

### Conversational Dynamics

#### Speculative Responses (Pre-flight Evaluation)
To avoid invading group chats inappropriately, a message that immediately follows the bot's own (without directly tagging or replying to it) can undergo a quick pre-flight check before building the full prompt. Under `ai.preflight`, you can:
- Toggle pre-flight on or off (`enabled: true | false`; when disabled, the main model decides via `[SKIP]`).
- Choose `backend: provider` (the default YES/NO check on the active chat provider) or `backend: gemini_decision` (uses `gemini-decision-2` via the Gemini Decisions API with zero output tokens, calibrated probability scoring, and a configurable `threshold`).

#### Queuing & Dynamic Delays
- **Response Delay**: To simulate typing and reading, replies are held for a randomized delay configured via `config.yaml` (`min_delay_seconds` and `max_delay_seconds` under `response`). Set these to `0.0` to disable the delay entirely. Messages received during this window are queued and processed in order.
- **Inter-Message Typing Delay**: When sending multiple messages split by `---`, the bot calculates typing speeds based on text length with Gaussian jitter, triggering the platform's native "typing" indicators.

### Audio Processing Pipeline

When a voice message or audio file is requested by the model, the transcription
service admits one bounded download at a time, checks its bounded in-memory
transcript cache, and tries providers in order under `transcription.providers`:

1. **Gemini Transcribe 1 (`gemini`)**: Uses `google-genai`'s Interactions API
   with the chat-eligible Gemini key pool and shared key cooldown scheduler.
   Small clips send inline audio; files above `inline_max_bytes` upload via the
   Files API and delete the remote copy afterward.
2. **Groq Whisper (`groq`)**: Falls back to Groq's OpenAI-compatible
   `/audio/transcriptions` endpoint (`whisper-large-v3`), auto-reusing a Groq
   provider in `ai.providers` or an explicit `transcription.groq.api_key`, with
   coordinated rate-limit cooldowns.
3. **Local Whisper (`local`)**: Last resort when cloud providers are
   unconfigured, on cooldown, or fail. By default `faster-whisper` runs in a
   spawned child process, keeping native inference off the event loop and
   allowing the OS to reclaim its memory after the configured idle timeout.

If logs show `unexpected keyword argument 'metadata_errors'`, reinstall the
project dependencies with `python -m pip install -r requirements.txt` and restart
the bot, or rebuild the Docker image. The project constrains PyAV to versions
compatible with the Whisper decoder.

### Reliability & Retries

- `ai.timeout_seconds` caps each model turn. The example allows 12 seconds per
  turn, 45 seconds across providers (`ai.global_timeout_seconds`), and a separate
  6 seconds for speculative preflight. Local tools such as Whisper have their own
  limits, so an interaction that needs tools can take longer. A Gemini image
  request inside an OpenAI-compatible tool uses the remaining generation time.
- Gemini chat can recover time spent waiting for quota rejections, up to
  `ai.quota_retry_seconds` across the whole provider chain. With the default
  allowance of 12 seconds, the 45-second generation budget can reach 57 seconds.
  Set the allowance to zero to keep the original deadline. Preflight and
  standalone image requests receive no extension. A slow outage can still
  exhaust the budget before all pairs are tried.
- Each provider gets an equal share of the time left when its turn starts.
  Unused time passes to the next provider. Gemini gets one rotation.
  OpenAI-compatible providers share their allocation across concurrency waits,
  all model turns, and up to `ai.max_retries` attempts. A provider's
  `concurrency` slots are released while tools run. Retrying the same provider
  preserves completed tool rounds and queued actions. A fallback starts fresh
  with the original prompt. Internal retry errors stay out of model input.

---

## AI Provider Details

ShinAI supports two main types of AI providers under the hood: Google Gemini (native SDK) and any OpenAI-Compatible API.

To dedicate a provider to particular chats, add `chats` under that provider:

```yaml
chats:
  telegram: [-1001234567890, -1009876543210]
  discord: ["123456789012345678"]
  whatsapp: ["1234567890@g.us"]
```

That provider takes priority in the listed platform/chat pairs and cannot be used
elsewhere, including for Gemini image descriptions and image tools. Omit `chats`
for a shared provider. Matching assigned providers run in configuration order,
followed by shared providers from `ai.primary` and `ai.fallbacks`. Assigned priority
also applies with round-robin rotation. An assigned provider does not need to appear
in the global primary/fallback list. If no eligible provider remains, the bot cannot
generate a reply for that chat. Gemini providers use their own configured keys and models.

### Gemini
- Supports native **multimodal image understanding** (photos, stickers).
- In normal conditions the bot starts with the first configured model. It
  tries one key per model before another pass, skipping leased or cooling pairs.
  Gemini 3 and 4 default to `thinking_level: low` for faster replies (override
  per provider in `config.yaml`; preflight always uses `low`). A first chat turn
  taking at least six seconds moves that model behind alternatives for a minute.
- Local tools release the key. The next turn prefers the same key and can
  continue on another free key for that model. If all eligible keys are busy,
  the bot waits up to 0.5 seconds during preflight, 2 seconds with a fallback,
  or 6 seconds otherwise, subject to the remaining budget.
- A quota error cools the affected pair. The bot honors retry delays and waits
  until midnight Pacific for an explicit daily limit. A new key can resume a
  completed tool turn on the same model. If a separate vision call hits a quota
  limit, another key can reuse the downloaded image and earlier tool results.
  [Google applies limits per project](https://ai.google.dev/gemini-api/docs/rate-limits),
  so keys from the same project share quota.
- A service error or timeout moves that model behind alternatives. After two
  such failures on one model, the bot stops trying it for this request. Invalid
  requests skip the model immediately. Quota errors do not count toward this
  cutoff. With one key, the bot can retry a transient error once after a
  short delay when only one model is available or there is no fallback.
  An explicit `Retry-After` prevents that early retry. The `provider.pair` log
  shows how many generation requests the successful Gemini rotation used,
  including failed attempts and tool turns.
- Define an `api_keys` mapping of aliases to API keys under each Gemini provider
  in `config.yaml`. Add as many entries as you need; aliases are arbitrary names
  and there is no key count limit. Startup regenerates `data/gemini_keys.json` from these mappings,
  and runtime rotation reads that file. Use unique aliases across providers unless
  they refer to the same key.
- `/gstats` lists chat models in current rotation order for each Gemini provider.
  Pass `/gstats all` to also include configured Gemini preflight (`gemini-decision-2`)
  and transcription (`gemini-transcribe-1`) pools, including every reachable shared
  and chat-specific pool when they inherit chat credentials. Each model shows eligible,
  busy, and cooling key counts, breaking down eligible keys into last OK, unknown,
  and retryable after cooldown. The command reads shared state without calling Gemini,
  so it cannot measure remaining quota or guarantee success. Admins can use
  `/gstats_details` (or `/gstats_details all`) for key aliases, failure categories,
  redacted error summaries, and cooldown expiry times in UTC.
- Configured using the `gemini` provider type in `config.yaml`.

### OpenAI-Compatible APIs
Any provider offering an OpenAI-compliant completions endpoint is supported under the `openai` provider type. This unifies external API services and local inference engines:
- **Commercial API Hubs**: OpenRouter (Claude, GPT, Llama), DeepSeek, Together AI, Fireworks, Groq, Cerebras.
- **Local Inference**: Ollama, vLLM, LM Studio, `text-generation-webui`.
- **Native vision**: Set `supports_vision: true` on a `type: openai` provider whose model accepts both tool calls and base64 `image_url` inputs. Requested images go to that provider without requiring Gemini. Leave this off (the default) to keep using Gemini descriptions.

---

## License

This project is licensed under the **GNU General Public License v3.0** - see the [LICENSE](LICENSE) file for details.
