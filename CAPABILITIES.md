# Capabilities

What a user can do, extracted from the OpenDocuments source rather than summarized. This is the capability floor manicule should meet or deliberately decline.

Tick when built. Strike through when dropped, with a reason. These are user-visible capabilities — *how* they are implemented is open, and in several cases should differ.

Regenerate:

```bash
uv run tools/extract_surface.py ../OpenDocuments > CAPABILITIES.md
```

| Area | Items | Ticket |
|---|---:|---|
| CLI capability items | 48 | #8 — **built** |
| MCP capability items | 47 | #8 — **built** |
| HTTP endpoints | 68 | #11 — **built** |
| File types | 21 | #4 |
| Settings | 40 | #1 |
| **Total** | **224** | |

## CLI — 48

Ticket: #8 — **built.** The 48 rows below are upstream capability items, not the current command
count. Manicule exposes 32 top-level commands; `manicule --help` and the asserted inventory in
[`docs/surfaces.md`](docs/surfaces.md) are authoritative. Several bare verbs below are subcommands,
so the mapping is noted where it is not obvious. The output shape is also a contract there.

- [x] `add <name>` → `plugin add`
- [ ] `add <type>` — adding a connector. Sources are declared in configuration, where the
  whole set is reviewable in one place; `connector sync` runs one. A command that wrote a
  source into the config file would be a second way to edit it
- [x] `auth <name>` → the `auth` group
- [x] `create <name>` → `collection create`
- [x] `create-key` → `auth create-key`
- [x] `delete <id>` → `document delete`
- [x] `delete <name>` → `collection delete`
- [ ] ~~`dev`~~ — a development server. There is one way to start manicule and it is `start`
- [ ] ~~`edit`~~ — opening the config file in `$EDITOR`. `config set` validates the whole tree
  before writing, and an editor that saves an invalid file has already saved it
- [x] `get <id>` → `document get`
- [ ] ~~`install`~~ — installing a plugin. A plugin runs with this process's full authority,
  so manicule reports the command that would install one and runs nothing. `docs/surfaces.md` §8
- [x] `list-keys` → `auth list-keys`
- [x] `list` → `document list`, `connector list`, `workspace list`, `plugin list`
- [ ] ~~`login`~~ — a command-line sign-in. The command line runs as the operator at this
  machine and needs no credential; people sign in from a browser, through Google or GitHub, at
  `/ui/login`. `docs/surfaces.md` §9.2.1
- [ ] ~~`publish`~~ — publishing a plugin. That is a package index's job
- [x] `remove <name>` → `plugin remove`
- [x] `reset` → `reset-index`
- [ ] `restore <id>` — restoring a document from the trash. #10
- [x] `revoke-key <nameOrId>` → `auth revoke-key`
- [x] `search <query>`
- [x] `show` → `config show`
- [x] `status` → `index` with no path, and `doctor`
- [x] `switch <name>` → `workspace switch`
- [x] `sync [name]` → `connector sync`
- [ ] `test` — dialing a connector without ingesting. #9
- [ ] `trash` — listing the trash. #10
- [ ] `update [name]` — editing a connector. See `add <type>`
- [x] ask — option `--json` — a **global** option, so every command has it
- [x] ask — option `--profile <profile>`
- [ ] ~~ask — option `--stdin`~~ — no flag needed. An argument that was not given and a pipe
  that is attached are unambiguous, so `echo "…" | manicule ask` just works
- [x] auth — option `--role <role>`
- [x] backup — option `--force`
- [x] backup — option `-o, --output <path>`
- [x] completion — option `--shell <shell>`
- [x] export-cmd — option `--output <path>`
- [x] import-cmd — option `--force`
- [x] index-cmd — option `--reindex`
- [x] index-cmd — option `--watch`
- [ ] plugin — option `--type <type>` — filtering the registry by component kind. The registry
  itself lands with the fetcher; filtering an empty list is not a feature
- [x] reset-index — option `--yes`
- [x] search — option `--top <n>`
- [x] search — option `--type <type>`
- [x] start — option `--mcp-only`
- [x] start — option `--no-web`
- [x] start — option `-p, --port <port>`
- [x] upgrade — option `--skip-backup`
- [x] upgrade — option `--version <version>`
- [x] workspace — option `--mode <mode>` → `workspace switch NAME --mode personal|team`, written
  beside the workspace in one edit. A team installation refuses to serve without authentication,
  `--no-authentication` included

### Added, because the commands above could not do their job without them

- `research` — one question, several searches, one report with citations that resolve. `ask`
  retrieves once, and a question with several facets cannot be answered from one ranking's top
  five passages. Bounded before it starts: `research.max_cycles` rounds of at most
  `research.max_sub_questions` searches, inside `research.timeout_s`.
- `--workspace/-w` — run one command in another workspace, without editing configuration.
- `search --workspaces a,b` — an administrator's search spanning named workspaces: one scoped
  search per workspace, merged into one ranking by cosine similarity, every hit naming the
  workspace it came from. Not `-w`, which runs a command *in* one other workspace; this searches
  several *from* this one, and includes this one only if it is named. Bounded by
  `rag.cross_workspace_limit`, and refused whole — never narrowed — for a workspace that is
  unknown, unindexed or embedded by a different model.
- `index --stats` — counts grouped by source, media type and status.
- `index --source` — the source name documents are recorded under. It is part of their
  identity, so it is a decision rather than a constant.
- `document reindex` — re-parse from retained bytes, with no network and no re-crawl. With
  `--stale` instead of an id, every document an installed parser has moved past. With
  `--stale-glossary`, every document whose definitions came out of a detector this build has
  since changed — read back from the chunks already stored, so it runs no parser, fetches
  nothing and produces no vector.
- `plugin list --registry` — browse the community listing, when configuration allows it.
- `start --transport`, `start --host`, `start --allow-public-bind` and
  `start --no-authentication` — the last two are the only way to bind a non-loopback address
  without authentication, both are needed together, and no configuration file can supply either.
  `--no-authentication` serves the whole surface, `document_create` included: an anonymous caller
  on an unauthenticated bind is an administrator, so anything that can route to it may *call* the
  write. Whether that write lands is a separate question — authoring has to be configured, and an
  installation that configured none refuses every call naming the settings it needs.
- `ask --repl` — the interactive prompt, which is also what `ask` with no question does at a
  terminal.
- `reset-derived`, `cleanup-derived-generations`, `release-source-history`, and
  `snapshot-delete` — distinct lifecycle boundaries; the last requires a token from its
  aggregate dry run before it releases authoritative snapshot ownership.
- `connector sync --acquire-only`, `connector snapshot`, `connector verify`, and `rebuild
  plan/execute/resume/status` — a durable retained-source hand-off, aggregate verification, and
  connector-free derived publication with no separate settlement command.
- `connector reconcile NAME [--dry-run | --confirm | --discard]` — deletion detection for a
  configured source: ask it which documents still exist and soft-delete the rest, preview with
  `--dry-run`, and answer a proposal the deletion ceiling refused with `--confirm` or `--discard`.
  A served manicule also runs it on `ingest.reconcile_interval_s` (or the source's own
  `reconcile_interval_s`) and after every full sync. `docs/ingest.md` §11.
- `auth create-key --allow-ip <cidr>` (repeatable) and `auth create-key --rate-limit <n>` — a
  key's own address scope and its own requests-per-minute ceiling, validated at mint time.
  `docs/surfaces.md` §9.2.
- `auth alerts [--all]` and `auth ack-alert <id>` — list and clear recorded security alerts.
  `--all` includes acknowledged ones; without it, only the open ones a person still has to
  look at. `docs/surfaces.md` §9.11.
- `auth add-user HANDLE [--role] [--password]` and `auth create-key NAME --user HANDLE` — create a
  local person (provider `local`) with either a password, prompted for and never an argument, or a
  first key named `<handle>-key`, shown once, and mint further keys for a member. A person's
  password or key can sign a browser in. `docs/surfaces.md` §9.2.1.
- `auth set-password USER` — set a local person's password, prompted for and never an argument.
  It ends their sessions and leaves their keys alone; it is how a forgotten password is
  recovered, since manicule sends no mail. `docs/surfaces.md` §9.2.1.
- `auth users`, `auth set-role <user> <role>`, `auth disable-user <user>`,
  `auth enable-user <user>` and `auth sign-out <user>` — the people-admin surface: list members
  with role, standing and live session count; change a role (the last enabled administrator
  cannot be demoted); disable or re-enable a membership (disabling revokes every session and key
  the member holds and clears their password, in one transaction); end every session a member holds without disabling
  them. `docs/surfaces.md` §9.2.1.

## MCP tools — 52

Ticket: #8 — **built.** Forty-seven implemented tools over the same application service the command
line calls, registered with FastMCP decorators. Names are unprefixed: an MCP client namespaces by
server, so a prefix would be the server's name written twice.

The checklist below has fifty capability items because it also records the deliberately
declined catch-all `run-command` surface; that item is not a registered MCP tool.

**All forty-nine over stdio; over a socket the twenty-six read-only ones plus
`document_create`, `document_remove` and `document_move`.** MCP is also served at `/mcp/` on the HTTP port, and every *other* mutating
tool is *absent* from that surface rather than refused on it — see
[`docs/surfaces.md`](docs/surfaces.md) §6.1. Over stdio the write tools are unreachable from a
network by construction, and a socket has to replace that property rather than assume it;
authoring is the one exception, bounded by configuration and gated by a **member floor** rather
than by authentication itself. A viewer key does not clear that floor. An anonymous caller on an
installation with `security.auth.mode = none` does, because that mode resolves them to an
administrator — which is what `--no-authentication` on a network bind hands out. `search` takes
`workspaces` for an administrator's search spanning several workspaces, and over a socket that one
argument raises its floor to **admin**, the floor `GET /api/v1/search?workspaces=…` asks for too.

- [x] `ask`
- [x] `collection_add`
- [x] `collection_counts`
- [x] `collection_create`
- [x] `collection_delete`
- [x] `collection_documents`
- [x] `collection_list`
- [x] `collection_remove`
- [x] `collection_rename`
- [x] `collection_update`
- [x] `collection_rule_show`
- [x] `collection_rule_set`
- [x] `collection_rule_clear`
- [x] `config_get`
- [x] `config_set`
- [x] `connector_list`
- [x] `connector_reconcile`
- [x] `connector_reconcile_resolve`
- [x] `connector_sync`
- [x] `doctor`
- [x] `authoring_admission`
- [x] `document_create`
- [x] `document_authoring_status`
- [x] `document_remove`
- [x] `document_move`
- [x] `document_delete`
- [x] `document_get`
- [x] `document_resolve`
- [x] `document_list`
- [x] `document_reindex`
- [x] `index_path`
- [x] `index_status`
- [x] `lifecycle_cleanup_generations`
- [x] `lifecycle_delete_snapshot`
- [x] `lifecycle_release_history`
- [x] `lifecycle_reset_derived`
- [x] `reembed_status`
- [x] `rebuild_plan`
- [x] `rebuild_status`
- [x] `plugin_add`
- [x] `plugin_list`
- [x] `plugin_remove`
- [x] `research`
- [x] `search`
- [x] `snapshot_status`
- [x] `snapshot_verify`
- [x] `stats`
- [x] `vector_checksum`
- [x] `vector_index_build`
- [x] `workspace_list`
- [x] `workspace_switch`
- [ ] ~~a catch-all tool~~ — not built. A tool whose arguments decide which operation runs is
  a tool no client can describe, and the description is how an assistant knows when to call it.

**Deliberately not tools.** `reset-index`, `backup`, `restore`, `import`, `upgrade`, `start`,
`stop`, `collection orphans`, `sweep-vectors`, rebuild execution/resume and the `auth` verbs are
command-line only. Each destroys data, mints a credential, changes what the installation is or
starts wide derived publication work, and a surface called unattended should not be able to do
any of that. `sweep-vectors` purges soft-deleted documents whose grace period has expired and
releases the raw bytes they retained, after which restoring one costs a re-sync rather than being
free — and it needs no assistant, because a served installation already runs it on a schedule.
`collection orphans` moves every document outside every collection into the trash, which in a
corpus where collections are optional is most of it. Asking how many there *are* needs none of
that: `doctor`'s `collection-membership` check counts them on every surface, and a sync reports
the figure for its own source.

## HTTP endpoints — 68

Ticket: #11 — **built.** Twelve route groups over the same application service the CLI and the
MCP server use: health · documents · chat · conversations · collections · tags · admin ·
plugins · auth · workbench · websocket chat · mcp, plus an embeddable widget. Every response is
the envelope `--json` prints; the reference is [`docs/surfaces.md`](docs/surfaces.md) §9. The
twelfth is the mounted MCP endpoint, which speaks its own protocol rather than returning
envelopes over routes.

Struck-through entries are **deliberately absent**, each for a stated reason. This surface is
the one an unattended caller reaches, so an operation that destroys data, opens an ingest path
or executes code stays on the command line. `tests/api/test_routes.py` asserts each absence by
name — an absence with no test is an absence that comes back.

- [x] `DELETE /api/v1/collections/:id/documents/:docId`
- [x] `DELETE /api/v1/collections/:id`
- [x] `DELETE /api/v1/conversations/:id`
- [x] `DELETE /api/v1/documents/:docId/tags/:tagId`
- [x] `DELETE /api/v1/documents/:id`
- [x] `DELETE /api/v1/plugins/:name`
- [x] `DELETE /api/v1/tags/:id`
- [x] `GET    /api/v1/admin/audit-logs`
- [ ] ~~`GET    /api/v1/admin/benchmark`~~ — a benchmark run on request, from a surface an unattended caller reaches, is one HTTP call away from an unusable installation
- [x] `GET    /api/v1/admin/connectors`
- [x] `GET    /api/v1/admin/lifecycle/derived-generations` — aggregate dry run only
- [x] `GET    /api/v1/admin/lifecycle/reset-derived` — aggregate dry run only
- [x] `GET    /api/v1/admin/lifecycle/snapshots/:runId` — aggregate impact and token; no delete
- [x] `GET    /api/v1/admin/lifecycle/source-history` — aggregate dry run only
- [x] `GET    /api/v1/admin/plugins`
- [x] `GET    /api/v1/admin/query-logs`
- [x] `GET    /api/v1/admin/search-quality`
- [x] `GET    /api/v1/admin/stats`
- [x] `GET    /api/v1/admin/vector-checksum` — aggregate vector numerical-integrity coverage
- [x] `GET    /api/v1/admin/vector-index` — aggregate ANN index dry run only
- [x] `GET    /api/v1/collections/:id/counts`
- [x] `GET    /api/v1/collections/:id/documents`
- [x] `GET    /api/v1/collections`
- [x] `GET    /api/v1/conversations/:id/messages`
- [x] `GET    /api/v1/conversations`
- [x] `GET    /api/v1/documents/:id`
- [x] `GET    /api/v1/documents/trash`
- [x] `GET    /api/v1/documents`
- [x] `GET    /api/v1/health`
- [x] `GET    /api/v1/healthz` — served at `/healthz`, outside the versioned prefix. A liveness
  probe answers a process supervisor rather than a person, and it must not move when the API
  version does
- [x] `GET    /api/v1/plugins/search`
- [x] `GET    /api/v1/plugins`
- [x] `GET    /api/v1/readyz` — served at `/readyz`, for the same reason. It asks the store
  whether the index is usable, which `/healthz` deliberately does not
- [x] `GET    /api/v1/stats`
- [x] `GET    /api/v1/tags`
- [x] `GET    /api/v1/workbench`
- [x] `GET    /api/v1/workspaces`
- [x] `GET    /auth/callback/:provider` — Google and GitHub, with PKCE; answers with a page
- [x] `GET    /auth/login/:provider`
- [x] `GET    /auth/providers`
- [x] `PATCH  /api/v1/collections/:id` — the description. Renaming is its own route: it can
  fail with a 409 and describing cannot, and one route returning either status depending on
  which field was present is a route a caller cannot reason about
- [x] `PATCH  /api/v1/conversations/:id`
- [x] `POST   /api/v1/admin/connectors/:name/reconcile`
- [x] `POST   /api/v1/admin/connectors/:name/reconcile/resolve`
- [x] `POST   /api/v1/admin/connectors/:name/sync`
- [ ] ~~`POST   /api/v1/admin/connectors/:type`~~ — a connector holds credentials and reaches a remote system. Sources are declared in configuration, where the whole set is reviewable in one place; `POST /admin/connectors/:name/sync` runs one that is already declared
- [ ] ~~`POST   /api/v1/admin/connectors/github/sync`~~ — there is no per-connector route. `POST /admin/connectors/:name/sync` runs whichever connector configuration names
- [ ] ~~`POST   /api/v1/admin/connectors/github`~~ — see `POST /api/v1/admin/connectors/:type`
- [x] `POST   /api/v1/auth/password` — changes the caller's own password, given the current one;
  refused for a presented key and for a session a key started. `docs/surfaces.md` §9.2.1.
- [x] `POST   /api/v1/chat/feedback`
- [x] `POST   /api/v1/chat/stream`
- [x] `POST   /api/v1/chat`
- [x] `POST   /api/v1/collections/:id/documents/:docId`
- [x] `POST   /api/v1/collections/:id/name` — rename. No document moves and nothing is
  re-embedded
- [x] `POST   /api/v1/collections`
- [ ] ~~`POST   /api/v1/collections/orphans`~~ — deleting every document outside every
  collection. It destroys data, so it stays on the command line as `collection orphans
  --confirm`, where a person is present. `tests/api/test_routes.py` asserts the absence
- [x] `POST   /api/v1/conversations/:id/share`
- [x] `POST   /api/v1/conversations`
- [x] `POST   /api/v1/documents/:docId/tags/:tagId`
- [x] `POST   /api/v1/documents/:id/restore`
- [ ] ~~`POST   /api/v1/documents/upload`~~ — accepting bytes over HTTP is an ingest path with no filesystem permission check and no path the operator chose. `manicule index <path>` is the ingest this build offers
- [ ] ~~`POST   /api/v1/plugins/install`~~ — installing a plugin fetches and executes code with this process's full authority. `POST /api/v1/plugins/:name` enables one that is already installed
- [x] `POST   /api/v1/tags`
- [x] `POST   /auth/key` — exchanges a key a person owns for a browser session (`api_key` mode with
  a `session_secret`); the session is bound to that key. `docs/surfaces.md` §9.2.1.
- [x] `POST   /auth/logout` — revokes the browser's session on the server, not only its cookie
- [x] `POST   /auth/password` — signs a browser in with a handle and password (`api_key` mode with
  a `session_secret`); the session is bound to no key. An address that has failed too often is
  refused before the password is checked. `docs/surfaces.md` §9.2.1.
- [x] `POST   /auth/session` — as `GET /auth/session`, which *reports* an identity rather than
  creating one. A browser session is created only by signing in, through a provider or with a
  person's key at `POST /auth/key`, and a program presents a key on every request instead; `docs/surfaces.md` §9.2.1
- [x] `PUT    /api/v1/auth/users/:user/password` — an administrator sets a local person's password and
  ends their sessions; recovery, since manicule sends no mail. `docs/surfaces.md` §9.2.1.

### Added, because the endpoints above could not do their job without them

- `GET /api/v1/admin/alerts` and `POST /api/v1/admin/alerts/:id/acknowledge` — the security
  alerts of `security.alerts`. Admin-only; not exposed over MCP. `docs/surfaces.md` §9.11.
- Every request over this surface, over the MCP mount, and the websocket handshake, is now
  metered by `security.rate_limit` — a 429 with a `Retry-After` header, not a new route.
  `docs/surfaces.md` §9.10.
- `GET /api/v1/auth/keys`, `POST /api/v1/auth/keys` and `DELETE /api/v1/auth/keys/:nameOrId` —
  minting, listing and revoking API keys, which the endpoints above assume exist and never
  create. Viewer-floor routes, because who may see, mint and revoke which key is the service's
  ownership rule rather than a role: an administrator manages every key, anyone else only the
  keys they minted, at no more than their own role. `docs/surfaces.md` §9.2.
- `GET /api/v1/auth/users`, `PATCH /api/v1/auth/users/:user` and
  `POST /api/v1/auth/users/:user/sign-out` — the people-admin surface `mode = "team"` needs and
  a single-operator build has no one to apply it to: list members with role, standing and live
  session count; change a role or disable/enable a membership; end every session a member holds.
  Admin-only. `docs/surfaces.md` §9.2.1.
- `POST /api/v1/auth/users` — create a local person with a password, or with a first key, secret
  shown once; and `user` on `POST /api/v1/auth/keys` mints a key for a member. Admin-only.
  `docs/surfaces.md` §9.2.1.

## File types — 21

Ticket: #4

- [ ] `.csv` (parser-xlsx)
- [ ] `.docx` (parser-docx)
- [ ] `.eml` (parser-email)
- [ ] `.htm` (parser-html)
- [ ] `.gz` (core/compressed)
- [ ] `.html` (parser-html)
- [ ] `.ics` (core/calendar)
- [ ] `.ipynb` (parser-jupyter)
- [ ] `.json` (core/structured)
- [ ] `.md` (core/markdown)
- [ ] `.mdx` (core/markdown)
- [ ] `.msg` (parser-email)
- [ ] `.pdf` (parser-pdf)
- [ ] `.pptx` (parser-pptx)
- [ ] `.tar` (core/compressed)
- [ ] `.toml` (core/structured)
- [ ] `.txt` (core/plaintext)
- [ ] `.xlsx` (parser-xlsx)
- [ ] `.yaml` (core/structured)
- [ ] `.yml` (core/structured)
- [ ] `.zip` (core/archive)

## Settings — 40

Ticket: #1 — **built.** `manicule.config.settings`, Pydantic v2 + pydantic-settings.

Every setting below has a home in the tree, with validation and a default. The flat names
the extractor produced are ambiguous in three places — `provider`, `model` and `storage`
each name two different things — so the column on the right is where each one actually
lives. Names are `snake_case`, being Python.

Sources layer rather than compete, highest priority first: values passed in code,
environment variables (`MANICULE_` prefix, `__` for nesting), `.env` files, the config file
(`manicule.toml` or `$XDG_CONFIG_HOME/manicule/config.toml`), then defaults. Setting one
field in the environment overrides that field and leaves the rest of the file in force.

Provider credentials additionally follow the conventional `<PROVIDER>_API_KEY` names, so
`LLM_PROVIDER` plus `OPENAI_API_KEY` is a complete setup with no config file at all.

- [x] `allowedEndpoints` → `security.transport.allowed_endpoints`
- [x] `allowedOrigins` → `security.transport.allowed_origins`
- [x] `audit` → `security.audit`
- [x] `auth` → `security.auth`
- [x] `autoRedact` → `security.data_policy.auto_redact`
- [x] `cloudAllowed` → `security.data_policy.source_restrictions.cloud_allowed`
- [x] `connectors` → `connectors` — by instance name, each declaring a `type`
- [x] `dataDir` → `data_dir` — top level; XDG by default, `MANICULE_DATA_DIR` overrides
- [x] `dataPolicy` → `security.data_policy`
- [x] `db` → `storage.db`
- [x] `destination` → `security.audit.destination`
- [x] `embedding` → `embedding` — its own section; embeddings and generation are separate runtimes
- [x] `events` → `events`, and `security.audit.events`
- [x] `llm` → `llm`
- [x] `localOnly` → `security.data_policy.source_restrictions.local_only`
- [x] `locale` → `ui.locale`, and top-level `locale`
- [x] `method` → `security.data_policy.auto_redact.method`
- [x] `mode` → `mode` — `personal` or `team`
- [x] `model` → `embedding.model` and `llm.model`
- [x] `parserFallbacks` → `parser_fallbacks` — keyed by media type, `*` supplies a global tail
- [x] `patterns` → `security.data_policy.auto_redact.patterns`
- [x] `plugins` → `plugins` — an allow/deny filter over what discovery found, plus per-component config
- [x] `profile` → `rag.profile` — `fast` / `balanced` / `precise`
- [x] `provider` → `embedding.provider` and `llm.provider`
- [x] `providers` → `providers` (credentials, by provider), and `security.auth.providers` (OAuth)
- [x] `rag` → `rag`
- [x] `replacement` → `security.data_policy.auto_redact.replacement`
- [x] `security` → `security`
- [x] `sourceRestrictions` → `security.data_policy.source_restrictions`
- [x] `storage` → `storage` (database, vector store choice, and the Qdrant connection), and
  `security.storage` (at rest)
- [x] `telemetry` → `telemetry` — off unless switched on
- [x] `theme` → `ui.theme`
- [x] `transport` → `security.transport` — binds loopback by default
- [x] `ui` → `ui`
- [x] `vectorDb` → `storage.vector_db` — `lancedb` (default) or `qdrant`
- [x] `webhooks` → `events.webhooks`
- [x] `widgetAllowedDomains` → `security.transport.widget_allowed_domains`
- [x] `workspaceOverrides` → `security.data_policy.workspace_overrides`
- [x] `workspace` → `workspace`
- [x] ~~`5`~~ — not a setting. An extraction artifact: the regex matched `5:` inside the
  model name `qwen2.5:14b`.

### Deliberately absent

**No embedding dimension setting.** The dimension is a property of the model, read from the
embedder's fingerprint at run time. A configurable dimension is a value that can disagree
with the model, and when it does, the index is silently wrong.

**No alternative relational database in the enum.** `storage.db` is `sqlite`, and that is the
only accepted value: the 35 modeled tables that own the corpus, durable acquisition,
re-embedding, collections, versions and audit records have one implementation, and naming an
alternative in configuration would advertise support that does not exist. `storage.vector_db`
is not closed the same way — `lancedb` (embedded, the default) and `qdrant` (a server, dialed
through `storage.vector_db_url` and configured under `storage.qdrant`) are both real, because
the two differ in where the index lives rather than in what it holds. That is also what makes
the setting changeable after the fact: `manicule migrate-vectors` carries an existing index
across without loading an embedder, because the row on either side is the same row.

**No encryption-at-rest switch.** A setting that raises "not implemented" when you turn it on
is a feature list entry, not a feature.

### Added, because the settings above could not do their job without them

- `security.transport.bind_host` / `port` / `trusted_proxies` — loopback by default, and
  binding wider requires authentication to be enabled, or `--no-authentication` on the command
  line where no setting can supply it. Enforced at startup, not documented and hoped for.
- `storage.retain_source_bytes` — keeps fetched bytes so re-parsing never means re-fetching,
  and so an anchor can be verified against the document it was made from.
- `storage.checksum_backfill_batch` — rows one pass of the vector-checksum backfill rewrites.
  It is the bound on both the memory the pass holds and the work a crash can lose, and it
  exists as a setting because the right value depends on corpus size rather than on manicule.
- `rag.chunker`, `rag.pipeline`, `rag.reranker` — a retrieval pipeline is a declared list of
  stages, so two pipelines can be compared by configuration rather than by editing code.
  `rag.reranker` ships unset, so nothing reranks until it names `cross_encoder` and the
  `rerank` extra is installed.
- `rag.cross_workspace_limit` — the most workspaces one administrator's search may span (8 by
  default, 2 to 64). Each is its own scoped search, so this bounds the work one request can ask
  for.
- `rag.glossary.*` — glossary-aware acronym retrieval: whether ingest reads definitions out of
  documents, whether a query naming one is expanded, how confident an entry has to be before a
  query acts on it, and which extra words to treat as ordinary English. There is deliberately no
  setting that resolves a conflict between two definitions; conflicts are always reported.
- `plugins.config` — per-component settings, validated against each component's own model.
- `embedding.cache_entries` — keyed by model identity, so a model change can never serve
  vectors made by the previous one.
- `embedding.prefix_scheme` — the asymmetric query/document prefixes a model was trained with
  (`none`, `nomic`, `qwen3`). One setting rather than two, because the two sides have to move
  together, and in core rather than in a backend because a backend cannot tell a document from
  a query. It is part of the embedding fingerprint, so changing it costs a re-embed rather than
  quietly mixing two vector spaces.
- `llm.generator` — which registered generator **component** to build, separate from
  `llm.provider`, which names the **vendor**. The two answer different questions and
  conflating them made the default configuration unrunnable: one implementation reaches every
  vendor through a `base_url`, so the component is not a function of the vendor.
- `security.rate_limit.*` — the in-process token bucket in front of every network surface: one
  bucket per caller (`enabled`, `per_minute`, `burst`), a separate one per address for failed
  authentication (`failed_auth_per_minute`), and `max_tracked` bounding how many distinct
  callers are remembered at once, least-recently-touched evicted first. A caller-side dial has
  no home in a settings extraction that only ever saw a single-operator installation.
  `docs/surfaces.md` §9.10.
- `security.alerts.*` — sliding-window detection of brute force, key sharing and export-volume
  patterns (`enabled`, `window_s`, `failed_auth_threshold`, `key_address_threshold`,
  `export_document_threshold`). `docs/surfaces.md` §9.11.
- `api_keys.allowed_ips` / `api_keys.rate_limit` — per-key CIDR scoping and a per-key override
  of `security.rate_limit.per_minute`, set at mint time rather than in the config file: a key is
  an identity issued to one caller, and its own bounds belong beside it. `docs/surfaces.md` §9.2.
- `connectors.<name>` with `type = "gmail"` — one Google Workspace mailbox, indexed read-only
  (`gmail.readonly`) through Gmail's own change log, one document per message, attachments through
  the parser chain. Scope is label ids: SPAM, TRASH and DRAFT are always out and `exclude_labels`
  names the rest; there is deliberately no query setting. A message that is deleted, trashed,
  marked spam or given an excluded label leaves the index at the next reconciliation. `account`
  pins the mailbox, and a token for any other is refused. Listed by `connector list` like any
  other source, which reports counts only. An installation that holds a mailbox
  refuses to serve with authentication off (#462). `connector login` mints the
  refresh token (#461). `docs/connectors/gmail.md`.
- `connectors.<name>` with `type = "outlook"` — one Microsoft 365 mailbox and its calendar, read-only
  through Microsoft Graph (`Mail.Read`, `Calendars.Read`, delegated, as a public client: there is no
  client secret). Graph's message delta is per folder, so the watermark is one delta link per
  folder and a sync costs what changed; a message is fetched once as its whole MIME and indexed
  through the existing `message/rfc822` parser. Scope is folders: Junk Email, Deleted Items, Drafts,
  Outbox and Sync Issues (and their subfolders) are always out and `exclude_folders` names the rest
  by path. The calendar is a rolling window (`calendar_days_back`, `calendar_days_forward`) listed
  afresh each sync, an event is rendered as iCalendar for the existing calendar parser, and its
  `changeKey` is its version. A deletion, a move into an excluded folder or an event leaving the
  window leaves the index at the next reconciliation. `account` pins the mailbox (matched against
  the sign-in name or the primary address) and a token for any other is refused. Microsoft rotates
  refresh tokens; `refresh_token_file` keeps the rotated one current. Registered as sensitive like
  `gmail`. `connector login` mints the token; `doctor` has an `outlook-credential` check.
  **Built against a synthetic Graph and never run against a live tenant**; the design says which of
  Microsoft's behaviors that leaves unverified. `docs/connectors/outlook.md`.
- `connectors.<name>` with `type = "mbox"` — old mail archives: every message in the unix mbox
  files under a root (Thunderbird folders, Mutt and Pine archives, Apple Mail exports; the file
  is recognized by its first bytes, not its name) as one `message/rfc822` document, so the mail
  parser and attachment routing apply unchanged. Read as a stream, so a multi-gigabyte file
  never has to fit the 256 MB fetch limit. A message is identified by a digest of its bytes
  rather than its `Message-ID`, so reordering a file or filing a message in several leaves one
  document. An unchanged file costs a `stat`; a message that left every file leaves the index at
  the next reconciliation. `skip_known_message_ids` (default on) skips a message another `gmail`,
  `outlook` or `mbox` source already holds. Registered as sensitive like `gmail`, and any source holding a
  `message/rfc822` or `application/vnd.ms-outlook` document refuses an unauthenticated server
  too, whichever connector indexed it. Outlook PST has no reader: the documented recipe
  converts with `readpst` outside manicule. `docs/connectors/mbox.md`.
- `connectors.<name>` with `type = "git-site"` indexes one pinned local or HTTPS Git revision.
  Committed pages default to directory routes. A v1 manifest can preserve an exact file route
  per page. An optional operator-configured build supplies a validated inventory of rendered
  HTML with stable IDs, exact routes and published anchors. [Connector guide](docs/connectors/web-crawler.md).
- `connectors.<name>` with `type = "git-docs"` — the Markdown and text in a Git repository, and
  nothing else: only paths `include` admits and `exclude` does not are listed or read, so a large
  source tree costs one directory listing. An `https` repository is mirrored (bare, tip only) into the
  cache directory and fetched before every sync, with `token_env` naming the variable that holds a
  token, which travels only in the fetch's environment, scoped to the origin; a local path is read as
  it stands. Everything is read from one pinned commit and identity is the path. The last indexed
  commit is stored: a run that finds it unchanged lists and fetches nothing (a periodic check of a
  quiet repository is one `rev-parse`), and a new commit lists the tree with the blob id as the
  change token, so a commit that touched no document fetches nothing. A document over `max_bytes` or
  with no usable suffix is skipped and counted. `layout = "auto"` recognizes BMAD's v6 and v7 output
  folders and records what each document is (a PRD, a story, an epic's retrospective, with its
  initiative and epic); it never changes what is admitted. Periodic change detection is the
  scheduler's `schedule_s` and `reconcile_interval_s`. `docs/connectors/git-docs.md`.
- `connectors.<name>` with `type = "trilium"` — a Trilium Notes server (the TriliumNext line),
  read-only over ETAPI with a token: one document per `text`, `code` or `mermaid` note, identified
  by its note id so a rename, move or clone leaves one document. ETAPI has no change feed, so every
  run sweeps every note's metadata in one request and reads the content only of notes whose
  version token changed; a response that may have been cut off (`max_notes`) is refused rather
  than trusted. Scope is `root_note_ids` and `exclude_labels` (default `manicule_skip`), judged on
  every path to a note, with `#archived` left out unless `include_archived`. Protected notes are
  never read. A note deleted, archived, excluded or protected leaves the index at the next
  reconciliation. Registered as sensitive like `gmail` and `mbox`. `docs/connectors/trilium.md`.
- Mail attachments are routed by what they are rather than what the sender's client called
  them: a generic or legacy declaration (`application/octet-stream`, `application/msword` on a
  `.docx`) yields to the filename extension, confirmed by the bytes, then to the bytes; declared
  character sets are honored; a base64 `message/rfc822` and every block of a
  `message/delivery-status` are read; and image, video and audio attachments are refused before
  their bytes are retained. `docs/parsing.md` §6.1, §10.1-10.3 (#499, #500).
