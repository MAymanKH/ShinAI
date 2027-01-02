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

To share long-term memory, use the same local SQLite archive, embedding
model, Qdrant endpoint and collection on both instances. Give isolated instances
distinct archive files and collection names. Repeated writes use deterministic
point IDs, so concurrent indexers can safely retry the same batch.

Credential handling for coordination is automatic.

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
   `null` for PyTorch's default. This does not require reindexing.
5. Measure the Qdrant process separately from the bot.
6. Compare each process separately; SQLite coordination does not combine their
   RSS values or model allocations.

## Recent chat history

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
to local history or marks missing parents unavailable. The main chat prompt
includes selected learned notes from SQLite. The model searches older exchanges
on demand through `memory_lookup_tool`.

Prompt building never queries admin or member roles. Moderation and group action
handlers always fetch live roles before checking permissions.

## Long-term memory

SQLite holds learned notes, delivered exchanges, metadata and cached float32
vectors. The bot creates the notes table on first use. Existing exchanges stay
searchable without a profile backfill. Notes work during a Qdrant outage and
are included in archive backups. Forgetting a note leaves the original messages
in chat history, the archive and any existing backups.

The archive grows independently of short-term history retention. Protect it like
chat logs. Use SQLite's online backup API for a consistent backup, keep copies
off-host, and monitor available space.

For native installs start Qdrant as a separate service. For example, with
Docker on the bot host, run the following once.

```bash
docker run -d --name shinai-qdrant --restart unless-stopped \
  -p 127.0.0.1:6333:6333 -v shinai-qdrant:/qdrant/storage qdrant/qdrant:v1.21.0
```

For a native Ubuntu ARM64 installation managed by PM2, the following example
uses the [Qdrant 1.21.0 Linux release](https://github.com/qdrant/qdrant/releases/tag/v1.21.0).
Run it as the bot service user, outside the project checkout. Use a fresh
directory for the initial installation and keep it for subsequent restarts.

```bash
(
  set -e
  test "$(uname -m)" = aarch64
  mkdir -m 700 "$HOME/shinai-qdrant"
  cd "$HOME/shinai-qdrant"
  curl -fL https://github.com/qdrant/qdrant/releases/download/v1.21.0/qdrant-aarch64-unknown-linux-musl.tar.gz -o qdrant.tar.gz
  echo 'dbd156b5242d99c132e29bf51d23fa54e2aa6dc6cb8efdb3d203703a201a1556  qdrant.tar.gz' | sha256sum --check
  tar -xzf qdrant.tar.gz
  QDRANT__SERVICE__HOST=127.0.0.1 pm2 start ./qdrant --name ShinAI-Qdrant --interpreter none --cwd "$PWD" -- --disable-telemetry
)
curl -fsS http://127.0.0.1:6333/readyz
```

After both services are healthy, persist the PM2 process list according to
your deployment policy. Compose provides its own service and volume with no
published ports. It overrides `memory.qdrant_url` through `SHINAI_QDRANT_URL`.
Use a dedicated collection per archive. Keep Qdrant private since the payload
contains searchable names and chat identifiers.

ShinAI retries a busy or locked SQLite save twice with the same exchange ID.
Each successful save logs `memory.saved`. A background worker resumes
pending rows on startup, caches embeddings and marks rows indexed only after
Qdrant confirms the write. Failed batches remain pending and retry after 30
seconds. Look for `memory.index_deferred` and `memory.indexed`. A failed SQLite
write logs `memory.save_failed` and cannot be retried from the archive. During a
Qdrant outage metadata queries and analytics remain available. Semantic search
backs off after a failed request. An old `chroma` config block is ignored.

### Recover a Chroma archive

Run these commands in the updated project with the virtual environment active.
Stop every writer to the old Chroma directory first. Leave the directory
intact for rollback. A damaged `link_lists.bin` can be a very large sparse
file. If making another copy, use a filesystem snapshot or GNU
`cp -a --sparse=always` and check free space first.

1. Keep `embedding.model: intfloat/multilingual-e5-large` with default
   prompts and `truncate_dim: null` when reusing 1024-dimensional legacy E5
   vectors without re-embedding. Chroma does not record model provenance, so
   importing old vectors under any other model (including the default
   `google/embeddinggemma-2`) fails fast and requires `--reembed-all`, or an
   explicit `--source-model MODEL` matching the active `embedding.model` when
   you know Chroma was built with another model and default prompts. Set
   `memory.database_path` to a new file outside the source directory and
   `memory.collection` to a fresh Qdrant collection name. Start Qdrant as above.
2. Inspect the source before importing. The dry run does not create the
   destination archive or contact Qdrant.

   ```bash
   python -m shin_ai.services.memory_admin import-chroma chroma_db --dry-run
   ```

   Check the document, recovered vector and missing vector counts. The source
   must be a trusted local Chroma 1.5.x directory with one `chat_memories`
   collection. Before Chroma's first vector checkpoint, the importer recovers
   vectors from the SQLite queue alone. For larger collections it also reads
   the label maps, header and level-zero vectors. It skips graph links and
   unrelated collections. It replays retained
   log operations beyond each segment's checkpoint, so the total can differ
   from a raw metadata table count. Invalid or missing vectors are queued for
   re-embedding. Vector validation checks layout, mapping, finiteness and unit
   length. It cannot prove that an otherwise valid vector matches its text.
   If the binary files are unusable or the model changed, add `--reembed-all`
   to both import commands to recover from documents alone. This can take
   significant CPU time during sync.
3. Import and index. Repeat the import with the same source and options if
   interrupted. Committed batches retain their original IDs. A conflicting
   document or metadata for an existing ID stops the import. Rerun `sync`
   after any interruption or connection failure.

   ```bash
   python -m shin_ai.services.memory_admin import-chroma chroma_db
   python -m shin_ai.services.memory_admin status
   python -m shin_ai.services.memory_admin sync
   python -m shin_ai.services.memory_admin verify
   ```

4. Verify checks SQLite integrity, zero pending rows, local vector coverage
   and every archive ID in Qdrant. Start the updated bot after verification.
   If uptime takes priority, start it after import and let its background
   worker complete the sync. Pause writes before running a final verification.
   Test a known older exchange by name and topic before retiring the source.

### Backup and rebuild

Make a consistent snapshot even while the bot is running. The destination
must be a new file in an existing private directory.

```bash
python -m shin_ai.services.memory_admin backup /srv/backups/memories-$(date +%F).sqlite3
```

### Linking verified account aliases

WhatsApp persists platform-provided LID-to-phone mappings automatically in
`identity_links` inside the memory archive so identity resolution survives
restarts. Display names are never merged automatically. To link two verified
historical accounts (for example two WhatsApp `@lid` IDs or a `@lid` and a
phone number) without rewriting existing notes or restarting the bot:

```bash
python -m shin_ai.services.memory_admin link-identity whatsapp <alias_id> <canonical_id>
python -m shin_ai.services.memory_admin identities --platform whatsapp
python -m shin_ai.services.memory_admin unlink-identity whatsapp <alias_id>
```

Linked accounts share learned notes immediately (with newer updates and forgets
winning per key) and keep chat-note ownership intact across aliases. Unlinking
an alias restores its original rows without losing data. Live moderation
permissions always check the platform directly rather than `identity_links`.

Schedule that command daily using the service account and the virtual
environment's Python. Keep a rotating off-host copy. To restore, stop the bot
and point `memory.database_path` at a writable copy of the backup in a fresh
location. Avoid stale SQLite journal files from another database.

If Qdrant data is lost, or if an existing Qdrant collection was created before
ShinAI persisted `embedding_spec` in Qdrant collection metadata, keep the
archive, choose a new `memory.collection`, and run the following with bot
writers stopped. ShinAI validates `config.metadata.embedding_spec` on first
index write, on first semantic search, and on `verify`, and refuses to guess a
populated collection's missing metadata. When SQLite already stores a verified
full `embedding_spec`, `rebuild` marks all archive rows pending, reuses cached
vectors without re-embedding, creates the fresh Qdrant collection with
`embedding_spec` metadata, and never deletes existing Qdrant data. After an
interruption resume with `sync`.

Use the same procedure if an earlier release already indexed legacy
timestamps as strings in Qdrant. SQLite can order those records locally,
but Qdrant needs numeric timestamps for time-filtered searches. A fresh
Chroma import with this release already writes numeric timestamps.

Older Qdrant collections may also lack `chat_type`. SQLite checks visibility
before returning results. If older private matches crowd out group results
even after the wider search, rebuilding lets Qdrant filter them earlier.
Rows missing a chat type in SQLite remain confined to their original chat.

```bash
python -m shin_ai.services.memory_admin rebuild
python -m shin_ai.services.memory_admin verify
```

### Switching embedding models

To switch `embedding.model` (for example from `intfloat/multilingual-e5-large` to
`google/embeddinggemma-2` or `Qwen/Qwen3-Embedding-0.6B`), change
`embedding.truncate_dim` (including removing truncation by setting it back to
`null`), or change any `query_prefix`, `document_prefix`, `query_prompt_name`,
or `document_prompt_name` override:

1. Stop the bot and back up `data/memories.sqlite3`.
2. Update the `embedding` settings and point `memory.collection` to a fresh
   Qdrant collection name in `config.yaml`. Leave `retrieval.lookup_max_distance`
   as `null` to use the model-aware defaults (`0.34` for `embeddinggemma-2`,
   `0.16` for E5, and `0.55` for other models), or set a calibrated value.
3. Run `reembed` and `verify`. All archived conversations and learned notes stay
   intact; only cached vectors are cleared and recomputed. Starting a fresh
   `reembed` refuses a non-empty Qdrant collection before clearing SQLite
   vectors. If interrupted after the first batch completes, rerunning `reembed`
   or `sync` resumes without discarding completed batches. Pass `--force` only
   when recomputing vectors that already match the active embedding spec.

Legacy SQLite archives that recorded only `(model, dimension)` without the full
`spec` column (including pre-spec or `d72ed11` E5 and Gemma archives) lack
verified truncation and prompt provenance. They still support `backup`,
`status`, offline metadata lookups, and `reembed`, and require `reembed` into a
fresh Qdrant collection before `sync`, `rebuild`, `verify`, or semantic recall.
Initial migration directly from a legacy Chroma 1.5.x `chat_memories` directory
with default `intfloat/multilingual-e5-large` (1024d) settings still reuses
vectors and records the full `embedding_spec` in the new archive.

```bash
python -m shin_ai.services.memory_admin reembed
python -m shin_ai.services.memory_admin verify
```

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

For a live incident, ask the operator for the affected request from the bot
host. To share its status without chat or message IDs, select only these fields
before copying the output. Replace the example request ID with the affected one.

```bash
python -m shin_ai.services.request_tracker --id 7f4ab229d1 |
  jq -c '{request_id, platform, started_at, updated_at, status}'
```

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
`memory.saved` reports archive timing without
logging message text. Filter JSON logs by request ID with this command.

```bash
jq -c 'select(.request_id == "7f4ab229d1")' shinai_bot.log
```

For a shareable event timeline, omit the message, exception, and raw identifiers.
Selecting fields also avoids exposing names and conversation text that a numeric
ID replacement would miss.

```bash
jq -c 'select(.request_id == "7f4ab229d1") |
  {timestamp, request_id, platform, event, provider: .fields.provider, model: .fields.model, tool: .fields.tool}' shinai_bot.log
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
2. Back up application data before upgrading the bot or Qdrant.
3. Stop one old instance, start one refactored instance, and verify
   `lifecycle.ready`, trigger, provider, tool, and response events.
4. Confirm the configured SQLite path is absolute and both service users can
   create files in its directory.
5. Confirm the intended archive and Qdrant collection are paired on each instance.
6. Start the second instance and verify shared-key `/gstats` health and that one
   incoming platform event produces one response.
7. Watch each process's RSS through at least one Whisper load/idle-exit cycle.
8. Keep the old environment available for rollback until the observation window
   is complete.
