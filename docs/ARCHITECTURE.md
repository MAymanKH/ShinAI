# Architecture

Platform adapters translate native events into `UnifiedMessage` objects.
The core owns interaction policy, while services own media, model workers,
and persistence. The adapters hold the native handles that services need to
fetch messages, load attachments, and send responses.

## Startup

`main.py` loads settings, configures logging, then builds `shin_ai/app.py`'s
`Application`, which creates the platform clients, registers handlers and owns
startup and shutdown. Nothing below that composition root does work at import
time: modules call `get_settings()` where a value is used rather than binding it
as a module constant, so every module imports without a `config.yaml` present.
Pyrogram captures the running event loop when its `Client` is constructed, which
is why the application is built inside `asyncio.run`, not at module scope.

## Interaction flow

1. A platform handler converts the native event into `UnifiedMessage`.
2. The common trigger policy rejects unsupported, self, command, or unrelated
   events before model work.
3. Credential-scoped coordination state deduplicates the event across local instances.
4. `InteractionScheduler` admits the event into a globally bounded,
   per-chat-ordered queue. Only the first event in a chat burst receives the
   human-like delay. The request tracker records whether the scheduler queued
   or rejected the attempt.
5. The handler filters out trivial messages before downloads, transcription,
   or retrieval. A sticker addressed directly to the bot can reach the model.
6. The core handler acquires scoped recent history once per interaction and builds a
   two-block user prompt: `<conversation>` (one chronological transcript with date
   separators, stable `#id` and `[u:...]` IDs, bot `[YOU]` labels, reply links `↳ #id Name`,
   missing reply ancestors, and the triggering message) followed by `<context>` (compact
   platform/chat/time metadata, `Triggered by: #id [u:id]`, interaction type, and
   a `People:` list with handles, display and preferred names, relationships to the bot,
   and per-member `[respect]` markers). Only matching platform handles bind speakers
   to configured relationships. The latest visible identity for an account wins, and
   only the latest owner of a handle can inherit its profile. The sender, reply target
   and explicit mentions precede incidental speakers. The cached system prompt retains
   the full backstories and instructions for correcting relationship mistakes.
   Prompt building never queries admin/member statuses;
   live role checks remain strictly on action execution. The main chat prompt
   includes a bounded selection of learned notes. The model can search the
   conversation archive on demand via `memory_lookup_tool`.
7. `provider_router` checks the total time budget before retry and fallback attempts.
   Gemini delegates key and model selection to `GeminiScheduler`. Both providers
   use `core/chat_tools.py` to declare and dispatch tools. Only the image and
   transcription tools load attachments. See [media tools](../README.md#on-demand-media).
8. `response_policy` strips model control syntax and rejects action
   meta-commentary.
9. `action_executor` applies pending actions and sends text. Delivered
   exchanges are committed to SQLite off the event loop. A background worker
   embeds pending records and upserts them in Qdrant.
10. `lifecycle` drains interactions, stops platform ingress, cancels the indexer
    before closing embeddings, and releases the remaining services. Pending
    SQLite rows survive a forced restart.

## Module ownership

| Area | Owner | Important invariant |
|---|---|---|
| Admission and chat ordering | `core/interaction_scheduler.py` | Global and per-chat queue sizes never exceed config |
| Provider retries and fallback | `core/provider_router.py` | A shared time budget governs retry and fallback attempts |
| Gemini rotation | `providers/gemini_scheduler.py` | Health is per credential/model pair; a model is available while any key works |
| Platform integration | `platforms/base.py` and its adapters | SDK-specific objects and mutations stay inside adapters |
| Tool declarations and dispatch | `core/chat_tools.py` | Gemini and OpenAI-compatible providers use the same tool policy |
| Group permissions and mutations | `core/group_actions.py` | A direct request from an owner or administrator can change the active group |
| Model response parsing | `core/response_policy.py` | Control tags never leak into user-visible text |
| Media | `services/media.py` | Tools load attachments from the current chat and cap the bytes they retain |
| Embeddings | `services/embeddings.py` | One lazy model per process with bounded priority concurrency, per-interaction query dedup, and optional CPU thread cap |
| Audio | `services/audio_transcriber.py`, `services/transcription_backends.py` | Downloads are bounded and cached; Gemini -> Groq -> local Whisper fallback; local Whisper runs in a reclaimable child process |
| Short context store | `services/history_store.py` | Bounded credential-, chat-, and topic-scoped SQLite WAL (or `:memory:`) store offloaded to a single worker thread and closed by `core/lifecycle.py` (`utils/context_manager.py` owns entry helpers and scoped history search) |
| Interaction history | `core/interaction_history.py` | Single-snapshot history acquisition per interaction, fresh-over-stale merging, conditional refresh, and relevant `<context>` participant selection |
| Transcript rendering | `core/transcript.py` | Pure chronological `<conversation>` selection, budget fitting, tag/newline escaping, and `[YOU]` spoofing protection |
| Cross-instance state | `coordination/` | Atomic, namespaced, expiring state; no platform secret is stored |
| Request tracking | `services/request_tracker.py` | Bounded SQLite lifecycle records correlate with logs by request ID |
| Logging | `utils/logger_config.py` | Every admitted interaction has stable correlation fields |
| Composition | `app.py`, `main.py` | The only place that wires clients, handlers and services together |
| Configuration | `settings.py` | Parsed once, validated eagerly, read at point of use |
| Retrieval relevance | `utils/similarity.py` | Qdrant scores are cosine similarity. The minimum score is one minus the configured distance. |

## State boundaries

Process-local state includes interaction queues, HTTP clients, platform object
caches, short chat context, the embedding model, and the optional Whisper child.
It is deliberately bounded and released during shutdown.

The prompt builds one chronological `<conversation>` transcript (up to 30 recent
messages including the trigger, plus up to 10 missing reply ancestors with at most
4 extra remote lookups) and a compact `<context>` block. Historical message text
is retained and injected up to 4,096 characters, and `<conversation>` targets
24,000 characters after escaping (including date separators and headers),
prioritizing the full trigger (handling extreme inputs explicitly), direct parent,
older ancestors, and then newest messages in a pure sliding window with no 2-hour
gap cutoff and no stride/anchor state. Reserved tags, multiline text, and untrusted
speaker fields are neutralized.

Recent history retrieval is platform-specific and shared across the interaction
(transcript, reply resolution, `search_chat_history`, and media tools) without
refetching per tool:

- **Discord** fetches live channel history (up to `runtime.context.messages_per_chat`,
  default 100) on each interaction without recording ongoing history to SQLite,
  using the current mention for group commands. If the trigger falls outside
  the live window, the handler keeps its text and resolves its reply by ID.
  If the history fetch fails, the queued trigger and inline quote remain available.
- **Telegram** fetches preceding IDs on demand per interaction (up to
  `runtime.context.messages_per_chat`, capped at Telegram's 200-ID single-call
  limit) and reconciles them against the bounded SQLite WAL store in one step
  (fresh fetches overwrite stale saved duplicates without resetting `recorded_at`
  or reviving expired rows, and prune only explicit matching empty/tombstone IDs
  while preserving forum topics, valid fallback history, and newer live
  arrivals). Newly discovered messages older than `retention_seconds` stay in
  memory for this interaction. Edits to retained messages preserve their original
  local expiration time.
  Confirmed deletions stay unavailable across inline quotes, reply resolution,
  history search, and media tools. If SQLite is unwritable, fresh results still
  merge over stale local rows in memory; on fetch failure, the handler falls
  back to SQLite.
- **WhatsApp** uses the bounded local SQLite WAL store plus `HistorySyncEv`.

Persisted history reloads after initial acquisition only when intervening async
work (speculative preflight or remote reply lookups) could allow newer local
arrivals. `search_chat_history` searches the configured recent window and can
also retrieve injected extra reply ancestors outside that window by ID
within the same interaction scope. Local SQLite persistence lives at
`runtime.context.database_path` (or `:memory:` when set to `null`), retains up
to `runtime.context.messages_per_chat` (default 100) messages across `max_chats`
(2,000) chats, enforces seven-day expiry on both reads and prunes by local
recording time (`recorded_at`), and runs asynchronous reads and writes on a
single worker. WhatsApp history sync runs on the SDK callback thread. Store
replacement drains queued work before closing the connection. The store migrates
legacy `chat_context_*` tables to `chat_history_*` without leaving orphan plaintext.
All history, reply, search,
and media paths enforce credential, platform, canonical chat, and topic/thread
isolation (including Telegram forum topics via `message_thread_id`).

Speculative preflight uses a compact `<conversation>` + `<context>` prompt and
has no tools. The `provider.usage` log event records input, cached input, output,
and any cached output tokens when the provider reports usage, and persists daily
totals by provider, model, and stage (`chat`, `preflight`, `image`,
`transcription`) in a dedicated SQLite file for `/shinai_analytics`.

Shared SQLite state includes event claims, rate counters, reply markers,
Gemini leases, rotation cursors, and pair health. Platform state is scoped by a
fingerprint of the bot credential. Gemini state is scoped by a fingerprint of
the actual API key, so different key labels do not change coordination behavior.
The key material itself is never written to SQLite.

Request tracking uses a separate SQLite file. Each row contains the latest
status for one attempt, and the file retains a fixed number of attempts.
See [how to inspect local requests](OPERATIONS.md#inspect-local-requests).

Long-term memory uses a dedicated SQLite archive in `utils/db.py`. Text, metadata
and vectors stay recoverable independently of Qdrant. New archive passages embed
the exchange plus any bounded reply summary without shared timestamp or chat
headers. `services/memory_index.py`
sends only vectors, IDs and searchable fields to Qdrant over HTTP. Search results
are checked against local filters and hydrated from the archive for reranking.
Metadata-only lookup and analytics read SQLite directly. The dispatcher supplies
the current platform and chat ID independently of model arguments. Topic searches
reuse one embedding across the local and wider searches. Each search requests
five candidates per result from Qdrant, up to 40 candidates for eight results.
After the similarity cutoff, recent exchanges get a small advantage during diversity ranking
(up to 0.02 cosine units, halving every 30 days). This changes selection
without expiring or rewriting older exchanges. Wider searches can
return other groups, DMs and exchanges of unknown chat type. Discretion about
repeating private details is delegated to the model. Only an unavailable
semantic index permits a labeled name or title fallback on a topic search.

Learned notes share the archive database and bypass the embedding queue.
The model uses `update_memory` during normal generation. The dispatcher
derives identity from the triggering message. Verified account links live in
`identity_links` inside the same SQLite archive (`utils/identity_links.py`).
WhatsApp automatically persists platform-supplied LID-to-phone mappings from
history sync, group metadata and message headers, and hydrates them across
restarts without ever merging by display name; operators can also link or
unlink verified aliases explicitly via `memory_admin`. Learned notes read,
deduplicate, guard downgrades and verify chat-note ownership across linked
aliases while writing new edits to the canonical ID. User notes follow the
platform account across groups and DMs. Chat notes stay in their original chat or
forum topic. Both prompt and list include the last update date without source IDs. The prompt
shows a relative source label only when a note came from another chat or topic,
while `list` always includes the source field (`here` for the current chat).
SQLite adds a nullable source chat type on first open. Older notes from
elsewhere keep a generic label until updated. Only the author can edit or forget
a note. Core notes outrank facts, which outrank tentative impressions, ordered
by recency within each scope. The prompt shares a 2,200-character budget
across up to ten speaker notes, ten chat notes and ten additional key
previews for on-demand lookup.

Pending edits belong to the provider response that proposed them. The handler
applies them after successful delivery and discards them on skips, failure or
partial delivery. A delivered reaction counts as a reply. Changing or forgetting
a note leaves the historical exchange intact. Learned content has no role in
authorization or configured relationships.

## Design patterns

- **Adapter.** Handlers call `PlatformAdapter` through the core. Adapters expose
  capabilities so tool declarations match what the current platform implements.
- **Provider and tool separation.** `gemini.py` and `tool_loop.py` translate tool
  calls and results to their wire formats. `chat_tools.py` owns validation and
  dispatch, giving the two providers the same behavior for the same call.
- **Deferred actions.** A tool call can queue a mutation. The action executor
  applies mutations after successful generation, so a failed provider attempt
  cannot pin a message or rename a group. Group tools check the requester's
  live role before issuing the mutation.
- **Bounded state.** Queues, context, tracker rows, and retained media have
  independent limits. Correlation IDs connect tracker records with operational
  logs without storing prompt or response bodies in the tracker.

## Adding functionality

- Put new platform-specific behavior behind `PlatformAdapter`, including
  capability questions. Never branch on `platform_name` outside an adapter.
- Never read configuration at import time: call `get_settings()` inside the
  function that uses the value. Default arguments count as import time.
- Put provider selection/retry behavior in `provider_router`, and provider wire
  formats in `providers/`.
- Put reusable stateful work in `services/` with a bounded constructor and a
  close function registered by `core/lifecycle.py`.
- Add chat tool schemas and dispatch to `core/chat_tools.py`. For an action that
  changes platform state, queue it and route it through `action_executor`.
  Validate authorization before calling an adapter.
- Keep response decisions pure when possible and unit-test them without SDKs.
- Any collection keyed by chats, users, messages, requests, or clients must have
  an explicit size limit or TTL.
- Any created task, subprocess, HTTP client, or database connection must have one
  clear owner and shutdown path.
