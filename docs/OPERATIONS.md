# Production operations

## Two local instances

SQLite is the coordination layer for the current deployment shape: two Python
processes on one server. Give both instances the same absolute database path and
namespace when they should coordinate:

```yaml
coordination:
  backend: sqlite
  namespace: shinai-production
  database_path: /srv/shinai/shared/coordination.sqlite3
  lease_seconds: 240
  event_dedup_ttl_seconds: 86400
  reply_state_ttl_seconds: 86400
  cleanup_interval_seconds: 300
```

The directory must be writable by both service users. SQLite creates `-wal` and
`-shm` files next to the database, so sharing only the main file is insufficient.
Keep it on the server's local filesystem rather than a network filesystem.

For isolated memory, give each embedded vector store a different path:

```yaml
# Instance A
chroma:
  path: /srv/shinai/instance-a/chroma_db

# Instance B uses /srv/shinai/instance-b/chroma_db instead.
```

These embedded stores are independent. Do not point them at one shared directory.
When instances should share one long-term memory corpus, run one Chroma server
and configure every bot process with the same connection and database:

```yaml
chroma:
  mode: server
  host: 127.0.0.1
  port: 8000
  ssl: false
  tenant: default_tenant
  database: default_database
```

This is independent of SQLite: Chroma owns vector memory, while SQLite owns
short atomic coordination records. Instances with different platform credentials
are also compatible with server mode; use different Chroma databases only when
their long-term memories must remain isolated.

Credential handling is automatic:

- Same Telegram/Discord/WhatsApp credential: events, reply triggers, and rate
  limits coordinate across both processes.
- Different platform credentials: state stays isolated even with the same SQLite
  file and namespace.
- Same Gemini key under different JSON labels: it shares one lease and health
  record, preventing simultaneous overuse.
- Different Gemini keys under the same label: they remain independent.
- Partially overlapping Gemini pools: only the shared credentials coordinate.

Use a different namespace for staging, destructive experiments, or instances
that must be completely isolated.

## Why SQLite instead of Redis

For two processes on one machine, Redis does not materially improve the bot's
current coordination workload. SQLite already provides atomic claims, counters,
leases, TTL cleanup, and WAL concurrency without another daemon, port, password,
backup policy, or network failure mode. It also does not consume a separate
service's memory.

Redis becomes worthwhile when instances move to different machines, the worker
count grows substantially, SQLite write contention becomes measurable, or the
design needs distributed queues, pub/sub, or centralized live metrics. Redis
would not reduce the largest RAM costs here: every Python process still owns its
embedding model, platform SDK state, HTTP pools, and optional Whisper worker.

## Memory expectations and tuning

The embedding model is intentionally retained after first use, so resident memory
will not return to the pre-model baseline. Each bot process loads its own copy;
two instances can therefore approach twice the embedding baseline.

Whisper is different. With `process_isolation: true`, it loads in a child process,
handles one bounded audio download at a time, and exits after
`idle_timeout_seconds`, allowing the OS to reclaim its native allocations. A
busy server may temporarily have one Whisper worker per bot instance.

If memory still grows continuously after traffic stops, check these first:

1. Confirm `transcription.local.process_isolation` is `true` and observe the worker exit log.
2. Lower `runtime.max_pending_interactions` if queued messages retain too much
   platform metadata during extreme bursts.
3. Lower `runtime.context.max_chats`, `messages_per_chat`, or
   `platform_message_cache_size` when the active-chat population is smaller.
   Recent context persistence (`runtime.context.database_path`, bounded by
   `retention_seconds`) can be disabled by setting `database_path: null`.
4. Embedding inference defaults to two PyTorch CPU threads per process.
   Adjust `embedding.cpu_threads` to fit the available cores or set it to
   `null` for PyTorch's default. This does not require reindexing Chroma.
5. Give each process a different `chroma.path`; embedded Chroma is not safe for
   concurrent writers sharing one directory.
6. Compare each process separately; SQLite coordination does not combine their
   RSS values or model allocations.

## Recent chat history and queued memory saves

Telegram and WhatsApp persist recent chat history in `runtime.context.database_path`
(`data/chat_context.sqlite3` by default), while Discord fetches live channel
history on demand without ongoing SQLite recording. The SQLite context database
stores message text in plain text, including messages that never triggered a
reply. Restrict access to the database and its WAL files.

The bot filters expired records on read and prunes them on writes. Retention
starts when a message is first recorded locally (`recorded_at`). Repeated
Telegram fetches preserve existing `recorded_at` timestamps on unedited and
edited rows and do not re-insert messages older than `retention_seconds`.
Setting `database_path: null` switches local history to an in-memory SQLite
database and leaves any existing files on disk untouched.

`runtime.context_lookup_timeout_seconds` (five seconds by default) bounds
on-demand platform history fetches, remote reply-chain lookups, and WhatsApp
group-info fetches. A slow fetch logs `context.history_fetch_timeout`,
`reply_chain.timeout`, or `whatsapp.group_info_timeout` and falls back cleanly
to local history or marks missing parents unavailable. Long-term memory runs on
demand through `memory_lookup_tool` rather than automatically on every prompt.

Long-term memory saves run after delivery. Each save gets up to three attempts
across embedding, collection setup and writing. For temporary connection errors,
timeouts, rate limits, retryable HTTP responses or database locks, the worker
waits 250 ms before the second attempt and 1 second before the third. Retries
reuse the original record ID and any completed embedding. The delays hold up
later saves in the queue. Individual database calls can take longer.

Look for `memory.save_retry` to see the error type, failed attempt and delay.
A permanent error or a failed final attempt logs `memory.save_failed` and the
worker continues with the next save. If the queue fills, the bot logs
`memory.save_dropped` and skips the new save. Shutdown drains the in-memory
queue for up to `runtime.shutdown_grace_seconds`. A forced exit can lose
pending saves.

Prompt building never queries admin or member roles; moderation and group action
handlers always fetch live roles before checking permissions.

## Inspect local requests

Run the tracker from the repository with the same configuration as the bot.

```bash
python -m shin_ai.services.request_tracker --limit 20
python -m shin_ai.services.request_tracker --id 7f4ab229d1
```

The tracker prints one JSON record per attempt. Each row contains the request ID,
platform, chat and message IDs, process ID, start and last update times in Unix
seconds, and the latest status. Use the request ID from `rid=` in the logs to
look up a specific interaction. Failed, skipped, rejected, and dropped requests
include a reason. A process killed before cleanup can leave a request in
`queued` or `running`.

The default database is `data/requests.sqlite3` and retains the latest 10,000
attempts by start time. The CLI returns up to 1,000 records per invocation.
Configure `request_tracker.max_records` to change the cap or set
`request_tracker.database_path: null` to disable tracking. Pass `--database`
to inspect a copy or a database from a different instance. The tracker stores
request metadata and outcomes. Message text, attachments, prompts, and provider
responses are excluded.

## Logs

With `logging.debug: false`, logs retain the main operational trail: lifecycle,
trigger, queue, provider success/fallback, tool use, sent response/action, rate
limit, and errors. With debug enabled, the log includes filter decisions,
delivery details, and selected SDK activity.

Each admitted interaction carries a request ID. A text file log includes the following fields.

```text
rid=7f4ab229d1 platform=telegram chat=-100123 msg=456 user=789
```

At INFO level the console shows only the request ID and platform to keep lines
readable. Rotating file logs retain the full chat, message, and user identifiers.
DEBUG console output also includes the full context. SDK download progress and
repeated advisory warnings are suppressed; model loading remains visible as one
start event and one ready event.

Use that request ID to reconstruct one interaction across modules:

```bash
rg 'rid=7f4ab229d1' shinai_bot.log*
rg 'ERROR|WARNING' shinai_bot.log*
rg 'tool.requested|provider.fallback|response.sent' shinai_bot.log*
```

The rotating file includes the source as `module:function:line`. Console warnings
and errors include a source location too.

Set `logging.file_format: json` for one JSON object per file line. Each record
includes a UTC timestamp, level, event name, process ID, source, and message.
Request records add `request_id`, platform, and available chat, message, and
user IDs. Tool events include `fields.tool`, provider events include
`fields.provider`, `interaction.started` and `interaction.finished` record
scheduler `queue_wait_ms`, `context.retrieved` breaks down retrieval stage
latencies, `embedding.completed` reports `wait_ms` and `infer_ms`, and
`memory.saved` / `memory.save_completed` report persistence timings without
logging message text. Filter JSON logs by request ID with this command.

```bash
jq -c 'select(.request_id == "7f4ab229d1")' shinai_bot.log
```

The console remains text in either file format. Use a new log path when changing
formats if a log reader expects every line to use the same format.

Set `logging.file: null` when systemd, Docker, or another process manager
already rotates stdout. Set `content_preview_chars: 0` to hide trigger,
decision, and reply text previews. File rotation uses an inter-process lock.
Local instances can share a log file when they use the same format and
rotation settings.

## Safe rollout

1. Copy the production config and credentials into the new environment; do not
   copy them into Git.
2. Back up application data before upgrading Chroma or its pinned version.
3. Stop one old instance, start one refactored instance, and verify
   `lifecycle.ready`, trigger, provider, tool, and response events.
4. Confirm the configured SQLite path is absolute and both service users can
   create files in its directory.
5. Confirm the instances either use different embedded `chroma.path` values or
   the same healthy server-mode Chroma database.
6. Start the second instance and verify shared-key `/gstats` health and that one
   incoming platform event produces one response.
7. Watch each process's RSS through at least one Whisper load/idle-exit cycle.
8. Keep the old environment available for rollback until the observation window
   is complete.
