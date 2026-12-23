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
6. The core handler builds the prompt from text, attachment labels, context,
   memory, style examples, social details, and the reply chain.
7. `provider_router` checks the total time budget before retry and fallback attempts.
   Gemini delegates key and model selection to `GeminiScheduler`. Both providers
   use `core/chat_tools.py` to declare and dispatch tools. Only the image and
   transcription tools load attachments. See [media tools](../README.md#on-demand-media).
8. `response_policy` strips model control syntax and rejects action
   meta-commentary.
9. `action_executor` applies pending actions and sends text. Delivered
   exchanges are queued onto a bounded background memory save worker so
   embedding and vector writes do not stall subsequent replies, while
   interactive embedding queries preempt queued saves. The request tracker
   records the outcome separately, including skips and delivery failures.
10. `lifecycle` drains interactions, stops platform ingress, drains pending
    background memory saves before closing embeddings and Chroma, flushes
    caches, and closes model workers, HTTP clients, and SQLite handles.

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
| Short context | `utils/context_manager.py`, `services/context_store.py` | Credential-, chat-, and topic-scoped RAM buffer + SQLite WAL persistence with platform recovery modes and age/gap bounds |
| Cross-instance state | `coordination/` | Atomic, namespaced, expiring state; no platform secret is stored |
| Request tracking | `services/request_tracker.py` | Bounded SQLite lifecycle records correlate with logs by request ID |
| Logging | `utils/logger_config.py` | Every admitted interaction has stable correlation fields |
| Composition | `app.py`, `main.py` | The only place that wires clients, handlers and services together |
| Configuration | `settings.py` | Parsed once, validated eagerly, read at point of use |
| Retrieval relevance | `utils/similarity.py` | Chroma reports squared L2; gates are expressed in cosine distance |

## State boundaries

Process-local state includes interaction queues, HTTP clients, platform object
caches, short chat context, the embedding model, and the optional Whisper child.
It is deliberately bounded and released during shutdown.

The prompt sends up to 12,000 characters of recent chat activity and includes
stable speaker and reply IDs. It budgets excerpts for older turns before
expanding newer ones, refreshes the buffer after parallel retrieval so messages
arriving during retrieval reach the prompt (while keeping the original trigger
labeled in `<target_options>` and treating transcripts as untrusted data), and
saves recent text and metadata (never raw platform
objects or media bytes) to `runtime.context.database_path` in SQLite WAL mode
unless disabled with `null`. All ingest, recovery, prompt rendering, reply
tracking, and `search_chat_history` calls enforce credential, platform,
canonical chat, and topic/thread isolation (including Telegram forum topics via
`message_thread_id`).

On a cold start, requests for the same chat or topic share a single recovery.
Backfill is capped at 30 messages or `runtime.context.messages_per_chat`,
whichever is smaller. Warm chats reuse the in-memory buffer.

- Discord uses live channel history first. A successful page replaces the
  covered range in RAM and SQLite, including when the page is empty. A failed
  lookup falls back to SQLite and leaves the chat eligible for a retry.
- Telegram reads local and live history concurrently and merges messages from
  the same chat and topic. A message already received live wins over a duplicate.
- WhatsApp restores saved turns and fills gaps from local history sync.
  Messages missed while offline can only be recovered if the client syncs them.

The automatic transcript stops at a silent gap longer than `ttl_seconds`.
Explicit replies and history searches can still reach earlier retained turns.
The prompt marks history as untrusted and escapes reserved section tags.
Unrelated conversations can still overlap in an active group.

Speculative preflight uses a shorter transcript and has no tools. The
`provider.usage` log event records input, cached input, output, and any cached
output tokens when the provider reports usage, and persists daily totals by
provider, model, and stage (`chat`, `preflight`, `image`, `transcription`) in a
dedicated SQLite file for `/shinai_analytics`.

Shared SQLite state includes event claims, rate counters, reply markers,
Gemini leases, rotation cursors, and pair health. Platform state is scoped by a
fingerprint of the bot credential. Gemini state is scoped by a fingerprint of
the actual API key, so different key labels do not change coordination behavior.
The key material itself is never written to SQLite.

Request tracking uses a separate SQLite file. Each row contains the latest
status for one attempt, and the file retains a fixed number of attempts.
See [how to inspect local requests](OPERATIONS.md#inspect-local-requests).

Chroma long-term memory is separate from the coordination database. Embedded
mode uses a process-local `PersistentClient`; never point two processes at the
same embedded directory. Server mode uses `HttpClient`, allowing any number of
bot processes to share one memory corpus safely. SQLite continues to coordinate
events, rate limits, replies, and Gemini health in either Chroma mode.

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
