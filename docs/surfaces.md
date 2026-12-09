# Surfaces: the CLI, the MCP server, the HTTP API, the browser, and the shape of what they return

Four surfaces, one service, one output contract. This document says what that contract is,
because `--json` is something scripts and assistants parse, and a shape nobody wrote down is
whatever the code happened to do last.

- **The application service** (`manicule.app.service.ApplicationService`) has all the
  behavior.
- **The command line** (`manicule.cli`), **the MCP server** (`manicule.mcp`), **the HTTP API**
  (`manicule.api`) and **the browser surface** (`manicule.web`) are adapters over it. None of
  them decides anything.

The browser surface renders the same envelope as HTML rather than serializing it, and has its
own document: [`web.md`](web.md). Everything below applies to it too.

---

## 1. Why the layer exists

A rule implemented in the command line is a rule the MCP tool does not have — and the MCP tool
is the one an assistant calls unattended. The HTTP API is worse again: it is reachable by a
script, a widget in somebody else's page, or anything holding a key. Workspace scoping,
credential masking, refusing to install a plugin, refusing a wide bind: every one of those is a
rule that has to hold on all three surfaces or it does not hold.

So the surfaces are thin by construction and the property is checked rather than intended.
`tests/app/test_surface_parity.py` runs the same operation through all of them and compares the
results. It fails the moment they stop being the same call. The browser column cannot be a byte
comparison — a page is HTML — so it asserts the same claim in the form HTML can carry: a value
the tool reported is on the page, and a failure the tool reports is the failure the page shows,
with the same type, message and hint.

### What each layer may contain

| Layer | May | May not |
|---|---|---|
| `manicule.cli` | Parse arguments, read stdin, render, set the exit status | Query a store, compute a filter, decide a policy |
| `manicule.mcp` | Declare tools, describe them, pass arguments through | Anything the CLI may not |
| `manicule.api` | Route, authenticate, decide a status code, frame a stream | Anything the CLI may not |
| `manicule.web` | Render an envelope as HTML, escape it, choose a template | Anything the CLI may not — and it adds no operation of its own |
| `manicule.app.service` | Everything else | Import a database, a model runtime or a web framework |
| `manicule.app.runtime` | Build components, own the lifecycle | Decide anything a surface could ask about, or import a backend it was not configured to build |

The service is written against the protocols in `manicule.app.ports`, so the suites drive it
against components that break their half of the bargain — a store that ignores its workspace,
a retriever that returns another tenant's chunk. That is the only way the guards can be
watched firing.

The runtime's second "may not" is newer than the first, and it is there because building
components looks like a license to import them. It is not: the runtime may import the backend
the configuration selected, and no other. Deciding between two backends by importing both and
asking `isinstance` made a Qdrant installation load LanceDB's native extension on every start,
which on a host without AVX2 is `SIGILL` rather than a slow import — see
[`storage.md`](storage.md) §6.7. A capability is asked of the object through a protocol in
`manicule.core.protocols`; `tests/test_import_boundary.py` fails the build otherwise.

---

## 2. The envelope

Every `--json` emission, every MCP tool result and every HTTP response body is **one JSON
object** in this shape:

```json
{
  "version": "0.1.0",
  "op": "search",
  "ok": true,
  "workspace": "default",
  "data": { "...": "operation-specific" },
  "error": null
}
```

| Field | Always present | Meaning |
|---|---|---|
| `version` | yes | The contract version, which is manicule's own. Something to branch on that is not a guess about which fields exist |
| `op` | yes | The operation's name. **Identical to the MCP tool's name**, so a log line, a shell pipeline and a tool call all name one operation the same way |
| `ok` | yes | Whether this succeeded. Read it first |
| `workspace` | yes | The tenant the operation ran in — **including on failures**, because identity here is workspace-scoped and an answer whose scope is invisible cannot be audited |
| `data` | yes; usually `null` when `ok` is false | The payload, including partial ingest counters on an incomplete run |
| `error` | yes, `null` when `ok` is true | What went wrong |

Both keys are always present. Ordinarily one is `null`; an incomplete ingest is the one
deliberate exception and carries both a typed `error` and its partial `IngestReport` in `data`.
That lets automation branch on `ok` without losing the durable counters it needs for diagnosis.
`exclude_none` is deliberately off: absent and null are the same thing to a shell pipeline and
different things to a typed client.

### Failures

```json
{
  "version": "0.1.0",
  "op": "document_get",
  "ok": false,
  "workspace": "default",
  "data": null,
  "error": {
    "type": "UnknownEntityError",
    "message": "no live document 'abc' in workspace 'default'. …",
    "hint": "Run the matching `list` command to see what this workspace holds."
  }
}
```

`type` is the exception class name. `hint` is what to do about it, and is empty when there is
nothing specific to say.

**A failure is a result, not an exception.** The MCP tool returns this rather than raising, so
an assistant gets something it can act on instead of a transport error with no shape. The CLI
prints it and exits **1**. The HTTP API sends it as the body, with a status code derived from
`error.type` — **the body is the envelope even when the status is not 200**, so a client that
reads `ok` first never has two shapes to parse:

| `error.type` | Status |
|---|---|
| `UnauthenticatedError` | 401 |
| `ForbiddenError`, `PolicyError` | 403 |
| `UnknownEntityError`, `UnknownComponentError`, `UnknownConversationError` | 404 |
| `NameInUseError`, `FingerprintMismatchError` | 409 |
| `RequestValidationError` | 422 |
| an incomplete ingest carrying partial `data` | 503 |
| `CrossWorkspaceError`, `OSError` | 500 |
| anything else | 400 |

`CrossWorkspaceError` is **5xx** deliberately. Nothing the caller sent could have produced it:
a store returned another tenant's row and the surface refused it. Reporting that as a client
error would file a defect against the caller.

A request FastAPI rejects before a handler runs — a missing parameter, an unknown body field —
is re-dressed as the same envelope rather than left in FastAPI's own `{"detail": [...]}` shape.
That is the most common failure a client meets, and it is the one place a second response shape
would otherwise appear.

**Defects still propagate.** Anything that is not a `ManiculeError`, a `ValueError` or an
`OSError` is a bug in manicule, and dressing one up as a well-formed envelope is how a broken
installation reports success at being broken.

### Streams

`--json` is not on the command line's exit status alone:

- **stdout carries the envelope and nothing else.** No banner, no progress, no prose, and no
  ANSI escape sequence even when the terminal has asked for color.
- **Everything human goes to stderr.** `manicule --json search x | jq` on a failed run reads
  an empty stream rather than an error message `jq` cannot parse.
- **`--json` goes on either side of the command name.** `manicule --json doctor` and
  `manicule doctor --json` are the same invocation, and naming it in both positions at once is
  not an error. It was once accepted only *before* the command name, and after it Typer
  rejected it as an unknown option with exit status 2 — which is worth stating because the
  restriction was written up twice as though somebody had chosen it.
- **So does `--workspace`/`-w`**, and it is the same option in both places rather than a
  general one and a specific one. That distinction decides what happens when the two positions
  disagree — see below.
- **Exit status is 0 on success, 1 on a failed operation, 2 on a usage error** that Typer
  rejected before the service was reached.

### Color, and the three variables that decide it

Color applies to the **human** output only. Under `--json` the envelope is written straight to
stdout rather than through Rich, so no color variable can put a byte in it — that is a
property of how it is written, not a setting, and it holds in every environment below.

manicule imposes no color policy of its own: `manicule.cli.render.console` passes no color
arguments, so both conventions are honored by Rich and the behavior is Rich's. What that
delegation means, as of Rich 14:

| Environment | Human output |
|---|---|
| `FORCE_COLOR` set | colored |
| `FORCE_COLOR` and `NO_COLOR` set | **not** colored |
| `FORCE_COLOR` set, `TERM=dumb` | **not** colored |
| `NO_COLOR` alone | not colored |
| nothing set | colored only when stdout is a terminal |

**`NO_COLOR` wins over `FORCE_COLOR`, but not by overriding it** — and the distinction is worth
stating because it is what makes the pair predictable. They are separate mechanisms:
`FORCE_COLOR` declares that the stream *is a terminal*, and `NO_COLOR` strips the color back
out of what gets written to it. With both set the stream is treated as a terminal and the
output has no color in it. Escape sequences that are not color — bold, dim — still appear,
which is what [no-color.org](https://no-color.org/) asks for: it governs color, not styling.

**`TERM=dumb` is not a color switch and is the one that surprises.** It declares what the
terminal can *render*, and Rich believes a capability over a request: `TERM=dumb` with
`FORCE_COLOR` set produces no escape sequences at all. Any environment whose terminal cannot
render ANSI reports it, so the same command is colored in one shell and plain in another with
nothing about manicule having changed.

`TTY_COMPATIBLE` is the same shape and is checked **before** `FORCE_COLOR`: `TTY_COMPATIBLE=0`
means "not a terminal" whatever else is set.

The table is pinned by `tests/app/test_cli.py`, which asserts each row against captured stdout
rather than trusting this document — so a Rich upgrade that changed what an operator's
`NO_COLOR` does would fail the suite rather than the operator. The suite sets these variables
explicitly for the same reason: color is decided entirely by the environment, so a test that
inherited the caller's shell would report on that shell rather than on manicule.

### Options `manicule` and its commands share

Two options are declared on `manicule` itself and accepted by every command as well:
`--json` and `--workspace`/`-w`. `--version` is deliberately **not** among them: it replaces
the invocation rather than modifying it — eager, prints one line, exits — so
`manicule doctor --version` would be asking for the version *of doctor*, which does not exist.

That list is not maintained by hand. `tests/app/test_cli.py` reads the root callback's real
parameters out of the built command tree and requires each one to be either shared with the
commands or carrying a written reason for not being, so an option added later fails until
somebody classifies it rather than quietly becoming the next thing that cannot be typed where
people type it.

**Naming a shared option in both positions at once is not an error — except when the two
disagree.** `--json` is a flag, so saying it twice says the same thing twice and the positions
cannot contradict each other. `--workspace` carries a value, and that value is a tenancy
boundary:

```
$ manicule --workspace a doctor --workspace a     # fine: one workspace, said twice
$ manicule --workspace a doctor --workspace b     # refused, exit 2, naming both
```

The refusal is deliberate and last-wins was rejected. Last-wins is defensible when two
positions mean "general" then "specific", but by construction this is the *same* option in two
places, so there is no specificity to appeal to. Choosing silently would run the operation in a
workspace the operator also named, and the envelope would report the winner as though it were
the whole request — a wrong-tenant run that reads exactly like a correct one, in a system where
scope is an auditability property (§7) and cross-workspace access is a 5xx. Two contradictory
instructions in one invocation is a typo, not a plan, and it is refused for the same reason
`manicule backup --output X --restore Y` is.

`start` is the one exception, and it is not a hedge: under the default stdio transport
**stdout is the MCP protocol channel**, so an envelope written there would be a corrupt
message rather than a result. Its address envelope goes to stderr under `--json` as well as
without it.

Without `--json`, `manicule ask` streams tokens to the terminal as they arrive — but only when
stdout is a terminal. Into a pipe it does not, because interleaving tokens with whatever the
consumer is doing helps nobody. Streaming is a *view*: the payload is identical either way,
and `tests/app/test_service.py` asserts it.

---

## 3. Stability

**Adding a field is not a breaking change.** Payloads are closed models, so a field appears
here before it appears in output; a consumer that ignores unknown keys keeps working.

**Removing or renaming one is**, and moves `version`.

**`op` values are stable.** They are the MCP tool names, which are the ticket's names.

Three fields are identities and are never reformatted for display: `embed_fingerprint`,
`chunk_fingerprint` and every `anchor`. A prettied identity is one nobody can compare, which
is the only thing it is for. `IndexStatus` carries `embedding` and `chunking` alongside them
for reading.

---

## 4. The operations

Some CLI commands group several operations, and some operations have no MCP tool.
`tests/app/test_surface_parity.py` checks both inventories against the built server and
command tree.

| Operation (`op`) | MCP tool | Command | Payload |
|---|---|---|---|
| `ask` | ✓ | `ask` | answer, citations, confidence |
| `research` | ✓ | `research` | report, citations, the searches it ran |
| `search` | ✓ | `search` | ranked passages — across several workspaces, for an administrator, with `workspaces` |
| `index_path` | ✓ | `index <path>` | run counters |
| `index_changes` | — | `index --watch` | run counters |
| `index_status` | ✓ | `index` | counts, fingerprints, and whether vector search is still exhaustive |
| `stats` | ✓ | `index --stats` | counts, grouped three ways |
| `document_create` | ✓ | `document create <collection> <slug>` | the file written, whether the index has it, and whether its collection was created |
| `document_remove` | ✓ | `document remove <collection> <slug>` | which of the file and the index entry were removed |
| `document_move` | ✓ | `document move <slug> <from> <to>` | the destination write, and the original's removal |
| `document_authoring_status` | ✓ | — | current file and index state for a slug, including incomplete work after a timeout |
| `authoring_admission` | ✓ | — | aggregate authoring stage timings and blocker categories in the serving process |
| `document_list` | ✓ | `document list` | a page of documents |
| `document_get` | ✓ | `document get` | one document, optionally its chunks |
| `document_resolve` | ✓ | `document resolve` | one document by page id, URI or document id, with its retained bytes |
| `document_delete` | ✓ | `document delete` | what was removed, and how |
| `document_delete_source` | — | `document delete-source <source> --yes` | how many documents were removed from the source |
| `document_reindex` | ✓ | `document reindex <id>` | what was repaired |
| `document_reindex_stale` | — | `document reindex --stale` | counts for a corpus-wide re-parse |
| `document_reembed` | — | `document reindex --re-embed` | counts for a corpus-wide re-embed that reuses no vector |
| `reembed_plan` | — | `reembed plan` | aggregate cost and capacity estimates |
| `reembed_start` | — | `reembed start <run-id>` | ownerless durable run under an id chosen before the call |
| `reembed_resume` | — | `reembed execute` / `reembed resume` | aggregate durable progress/publication result |
| `reembed_status` | ✓ | `reembed status` / `reembed inspect` | private-safe aggregate durable progress |
| `reembed_abandon` | — | `reembed abandon` | terminal state without a live-pointer change |
| `reembed_cleanup` | — | `reembed cleanup` | whether terminal non-live storage was removed |
| `rebuild_plan` | ✓ | `rebuild plan` | connector-free snapshot cost and capacity estimate |
| `rebuild_run` | — | `rebuild execute` / `rebuild resume` | durable derived generation publication |
| `rebuild_status` | ✓ | `rebuild status` | private-safe aggregate rebuild checkpoint |
| `vector_index_build` | ✓ dry-run only | `build-vector-index [--yes] [--force]` | ANN index state before and after; whether a build ran |
| `vector_checksum` | ✓ verify only | `vector-checksum [--verify] [--yes]` | aggregate numerical-integrity coverage and typed failure counts; no checksum value or chunk id |
| `vector_migrate` | — | `migrate-vectors [--yes]` | counts, the destination's own name for where they landed, and the source generation; no chunk or document id |
| `vector_sweep` | — | `sweep-vectors` | vectors removed, documents purged and blobs collected in one bounded pass |
| `lifecycle_reset_derived` | ✓ dry-run only | `reset-derived --dry-run/--yes` | aggregate derived rows removed; source roots retained |
| `lifecycle_cleanup_generations` | ✓ dry-run only | `cleanup-derived-generations [--yes]` | eligible/protected generations and temporary bytes |
| `lifecycle_release_history` | ✓ dry-run only | `release-source-history BEFORE [--yes]` | policy-eligible history and uniquely released bytes |
| `lifecycle_delete_snapshot` | ✓ dry-run only | `snapshot-delete RUN_ID [--confirm TOKEN]` | aggregate unrecoverable item/byte impact and confirmation token |
| `doctor` | ✓ | `doctor` | diagnostics |
| `connector_list` | ✓ | `connector list` | configured sources |
| `snapshot_status` | ✓ | `connector snapshot` | aggregate durable snapshot status |
| `snapshot_verify` | ✓ | `connector verify` | aggregate manifest integrity result |
| `connector_sync` | ✓ | `connector sync [--acquire-only]` | run counters and shared lifecycle status, and the `reconciliation` pass that followed a full sync |
| `connector_reconcile` | ✓ | `connector reconcile NAME [--dry-run]` | counts only: ids seen, live documents compared, missing, deleted |
| `connector_reconcile_resolve` | ✓ | `connector reconcile NAME --confirm` / `--discard` | the same counts, for the proposal the deletion ceiling refused |
| `connector_login` | — | `connector login` | who a captured browser session belongs to |
| `connector_login_gmail` | — | `connector login` (a Gmail source) | where a refresh token was written, never the token |
| `connector_login_outlook` | — | `connector login` (an Outlook source) | where a refresh token was written, never the token |
| `config_get` | ✓ | `config get` / `config show` | configuration, redacted |
| `config_set` | ✓ | `config set` | the key, before and after |
| `workspace_list` | ✓ | `workspace list` | workspaces, active marked |
| `workspace_switch` | ✓ | `workspace switch [--mode personal\|team]` | previous and current, and the mode recorded beside it |
| `plugin_list` | ✓ | `plugin list` | installed plugins and components |
| `plugin_add` | ✓ | `plugin add` | what was enabled |
| `plugin_remove` | ✓ | `plugin remove` | what was disabled |
| `collection_create` | ✓ | `collection create` | the collection that was made |
| `collection_list` | ✓ | `collection list` | every collection, and the rule each carries |
| `collection_rename` | ✓ | `collection rename` | the collection, renamed |
| `collection_update` | ✓ | `collection update` | the collection, described |
| `collection_rule_show` | ✓ | `collection rule show` | the collection and its stored rule |
| `collection_rule_set` | ✓ | `collection rule set` | the collection with its replacement rule |
| `collection_rule_clear` | ✓ | `collection rule clear` | the collection with manual membership preserved |
| `collection_delete` | ✓ | `collection delete` | what was deleted; the documents survive |
| `collection_add` | ✓ | `collection add` | how many memberships changed |
| `collection_remove` | ✓ | `collection remove` | the same, the other way |
| `collection_documents` | ✓ | `collection documents` | a page of a collection's documents |
| `collection_counts` | ✓ | `collection counts` | documents and chunks, counted now |
| `collection_orphans` | — | `collection orphans` | documents in no collection, and what was done |
| `connector_sidecar` | — | `connector sidecar` | a manifest written beside each mirrored page |
| `backup` / `restore` | — | `backup` | where it went, what it holds |
| `export` | — | `export` | a portable archive |
| `import` | — | `import` | run counters |
| `reset_index` | — | `reset-index --yes` | workspace-scoped document/chunk/membership/vector/publication/generation counts, physical/fingerprint/cache cleanup, and durable snapshot items retained |
| `init` | — | `init` | what was written and decided |
| `upgrade` | — | `upgrade` | current, target, and the command to run |
| `start` / `stop` | — | `start` / `stop` | the address, and whether it is loopback |
| `completion` | — | `completion` | a shell script |
| `auth_create_key` / `auth_list_keys` / `auth_revoke_key` | — | `auth …` (`create-key --user HANDLE` mints for a member) | API keys |
| `auth_add_user` | — | `auth add-user HANDLE [--role] [--password]` | the person, and either the password they sign in with (`--password` prompts for it, never an argument) or their first key, secret shown once (HTTP: `POST /api/v1/auth/users`, op `user_create`; a browser signs in at `POST /auth/password`, op `sign_in_with_password`, or `POST /auth/key`, op `sign_in_with_key`) |
| `auth_set_password` | — | `auth set-password USER` | the person, with every browser session they held ended; prompts for the password, never an argument (HTTP: `PUT /api/v1/auth/users/{user}/password`, op `user_set_password`; a person changes their own at `POST /api/v1/auth/password`, op `password_change`) |
| `auth_users` / `auth_set_role` / `auth_disable_user` / `auth_enable_user` / `auth_sign_out` | — | `auth users`, `auth set-role`, `auth disable-user`, `auth enable-user`, `auth sign-out` | members of this workspace, and what a change took with it |
| `readers_create` / `readers_list` / `readers_delete` / `readers_add` / `readers_remove` | — | `readers create NAME`, `readers list`, `readers delete GROUP`, `readers add GROUP USER…`, `readers remove GROUP USER…` | reader groups, their members, and the sources granted to each; administrators only, and deleting a group still granted a source is refused |
| `readers_grant` / `readers_revoke` | — | `readers grant SOURCE GROUP…`, `readers revoke SOURCE GROUP…` | which groups a source is now granted to, and whether it is restricted at all ([`deployment.md` §1.2](deployment.md#12-who-can-read-what-is-indexed)) |

### 4.0.1 Shared lifecycle status

Snapshot acquisition and derived-generation work carry one closed `lifecycle` object through the
same envelope on CLI JSON, authenticated admin HTTP, stdio/control MCP, connector metadata and
scheduler records. Human CLI renders the enclosing operation while JSON consumers receive the
same object unchanged. It contains aggregate counts, snapshot completeness and promotion facts,
watermark presence, backlog and offline-continuation facts, phase/outcome/rate/remaining work,
producer identities where they are safe, inventory recovery state and reconciled deletion count,
and a typed aggregate capacity or missing-input refusal.

An unavailable fact is null or empty, never an invented zero. The object cannot contain source
ids, paths, URIs, titles, content or exception context. Re-embedding exposes fingerprints and a
one-way identity of the live generation, not its private corpus-snapshot handle. Read-only MCP
registration is unchanged: adding status fields does not add a write tool to the network surface.

`outcome` says whether anybody is working on it, and for an acquisition run and a derived
rebuild generation alike it is read from the lease rather than from the absence of a recorded
failure — a worker that loses its work cannot write a diagnostic on its way out, so "no bad
news" and "a live worker" are not the same fact.
`running` therefore means a lease is held and unexpired; `incomplete` means unfinished and
unowned, which is resumable rather than broken; `complete` and `failed` are terminal. A
supervisor may act on `incomplete` immediately — `ingest.md` §13.4 states what it may assume and
what it must not do.

**This is not the `outcome` on `IngestReport`**, which describes one run that a caller just made
rather than the durable state of a snapshot, and whose `incomplete` the scheduler counts as a
failure to retry on its next interval (§5, `IngestReport`). The two share three value names and answer
different questions; a consumer branching on the wrong one gets a plausible answer.

`inventory_recovery` has four public-safe values: empty means ordinary same-manifest work;
`reenumeration_required` means a completed inventory was invalidated and cannot promote;
`reenumerating` means its fenced replacement is discovering from the committed position; and
`reconciled` means that replacement reached authoritative exhaustion. `reused_items` counts
validated retained bodies, and `reconciled_deleted_items` counts predecessor identities absent
from that complete replacement. Neither count identifies a member. Incomplete enumeration keeps
the recovery active and the deletion count at zero.

Six more fields describe a live enumeration that adapts its requests to source latency:
`enumeration_offset` (a count of rows already admitted in the current stream, never a source
identity), `enumeration_page_size`, `enumeration_timeout_retries`,
`enumeration_page_size_reduced`, `enumeration_reached_empty_page`, and
`enumeration_failure_code` — the closed set `source_timeout`, `cursor_expired`, `authentication`
or empty. They separate active progress from retryable source latency from an exhausted timeout:
a walk shrinking its pages is making progress, and without these it reads identically to a hung
one. `enumeration_reached_empty_page` is tri-state — absent means the enumeration does not prove
its end with an explicit empty page, which is the ordinary case for a search-backed or
incremental walk, and is not the same claim as `false`. Absent `enumeration_offset` and
`enumeration_page_size` likewise mean the connector made no adaptive claim rather than zero.

### Operations with no MCP tool, and why

`reset_index`, `backup`, `restore`, `import`, `upgrade`, `start`, `stop`, `connector_login`,
`connector_login_gmail`, `connector_login_outlook`, `connector_sidecar`, `collection_orphans`, `document_reindex_stale`, `document_reembed`, the
five mutating or corpus-scanning `reembed` operations, `rebuild_run`, and the `auth` verbs — keys
and people alike — have no tool; the `auth` verbs are on the HTTP surface for an administrator
too (§9.2). Each of them either destroys data, mints a credential, writes into the
operator's own corpus directory, or changes what the installation *is* — and a tool an
assistant can call unattended should not be able to do any of that. The MCP tools read
the corpus, write documents into it, group them, and adjust configuration. That is the whole
surface. Five of these absences are asserted by name in `tests/app/test_surface_parity.py` —
`collection_orphans`, `connector_sidecar`, `connector_login`, `document_reindex_stale` and
`document_reembed`, each of which was argued about rather than obvious. The rest are held by the tool count and by
this list.

`document_reindex_stale` is there for a fourth reason, and it is the one that also keeps it off
the HTTP surface (`tests/api/test_routes.py`). It re-parses, re-chunks and re-embeds every
document a parser bump touched, and it takes as long as the corpus is long — so an unattended
caller able to start one has the machine's accelerator for an hour, which is the argument
already made for refusing a benchmark endpoint. `document_reembed` is off both for the same
reason, more so: it sends every indexed chunk to the model and reuses none. `document_reindex`
stays on every surface, because one document is a bound.

MCP retains only `reembed_status`: an assistant cannot spend corpus-sized accelerator, disk and
time unattended. Authenticated admin HTTP has plan/start/resume/abandon/cleanup parity. The Web
page is deliberately read-only: it displays a workspace-safe plan and accepts an opaque id for
status, but has no mutation controls or JavaScript action handlers and never lists or discovers
runs. Workspace ownership is checked before a supplied id resolves, so another tenant's id is the
same sanitized not-found as an unknown id.

`connector_login` is in that list for the credential reason and for one more: it reads a secret
from a terminal without echoing it. A surface that cannot do that would have to accept the
secret as a parameter, and a session cookie in a tool call is a session cookie in a transcript.

### 4.1 What each tool says it does, and why that is not permission

Every tool publishes the four hints MCP defines — `readOnlyHint`, `destructiveHint`,
`idempotentHint`, `openWorldHint` — in `tools/list`.

**They are a description, and nothing in manicule reads them back.** No tool is gated on its own
annotation, there is no server-wide `approve` or `trusted` default, and a client that ignores the
whole block reaches exactly what it reached before. That is the specification's own position and
it is also the only honest one here: the same operations are on the HTTP surface and the command
line, neither of which has annotations at all, so a server enforcing its own hints would be
enforcing them on one caller in three.

**What they buy is an operator being able to approve one tool.** Before this, a non-interactive
client had two options for `search`: prompt a person on every call, or auto-approve the server —
and the same server deletes documents, rewrites configuration, enables plugins, synchronizes
connectors and re-indexes. "Trust the whole server" is not a narrower permission than "trust
`document_delete`", it is the same permission. One pass over `tools/list` now separates them, so
the right operator policy is to approve the read-only tools by name and leave the rest asking.

The four questions are asked in English at each registration and translated in
`manicule.mcp.server.hints`, once. None of them has a default, so a tool added later answers all
four or does not build:

| Question | Hint | True when |
|---|---|---|
| does it read? | `readOnlyHint` | the index, the configuration and the installation are as it found them |
| does it remove? | `destructiveHint` | it can remove or overwrite something the call cannot put back from its own arguments |
| is it repeatable? | `idempotentHint` | calling it again with the same arguments changes nothing further |
| does it reach out? | `openWorldHint` | it can reach a remote system, or a part of this machine manicule does not own |

Four of the answers are worth stating because a name would have got them wrong:

- **`ask` is not read-only.** It reads the corpus exactly as `search` does, and with a
  `conversation_id` it persists the turn — and the model it calls may be a provider on somebody
  else's machine. Two independent reasons, either one sufficient.
- **`plugin_list` is read-only *and* open-world.** `registry=True` fetches the community
  listing over the network. It still writes nothing, so both hints are true at once.
- **`plugin_add` reaches out too**, which reads oddly for a tool that installs nothing: a name
  that is not installed sends it to the registry to find out whether it exists, so the refusal
  can name the command that would install it.
- **`collection_remove` is not destructive.** It names the documents it removes, so
  `collection_add` with the same ones restores the membership. `collection_delete` is the one
  that cannot be undone from its own arguments.

**`search` carries `readOnlyHint: true` and does perform one write**, and it is stated here
rather than hidden: retrieval appends a row to the local query log. That is the exception this
project already makes for it — `manicule.app.dispatch.READ_ONLY_OPS` has carried it since before
the annotations existed, and §9.8 says why a failed write there does not fail the query. It
records that a read happened; it changes nothing any search, answer or listing reports, and it is
readable only through the admin query-log surface. Nothing else on the read-only side writes at
all, which is asserted rather than claimed: `tests/mcp/test_annotations.py` calls every tool that
says it reads and compares the whole backend across the call.

**`READ_ONLY_OPS` is not this list and must not be wired to it.** It answers a different
question — does this operation need the data directory's exclusive writer lock — and it answers
"read-only" for `ask`, `backup`, `export` and `init`, none of which is read-only in the sense a
client cares about. Two questions, two answers, and the overlap is a coincidence of the English.

### 4.2 Qualifying a question against a collection, without spending the context on it

The server's `instructions` tell a fresh client to do four things in order, and
`tests/mcp/qualification.py` is that procedure written as something that runs, over the protocol,
against a synthetic corpus. The order is not interchangeable.

1. **`collection_list`** — resolve the name. Keep both identities: `id` is stable and is what
   `collection_counts` takes, `name` is what `search` and `ask` take as a scope.
2. **`collection_counts(collection_id)`** — the document and chunk totals.
3. **`search(query, collections=[name], limit=5)`** — three of these at most, each aimed at a
   different part of the question, and a fourth only to close a gap that can be named.
4. **One more search, scoped the same way, for the thing you expect to be absent.** A control.

**Why counts are a separate operation.** They are computed from membership when asked. Nothing in
`collection_list` carries a total, and copying one there to save a round trip would make every
number it reports as old as the last write — while a rule-driven collection has no materialized
membership to have remembered in the first place. `manicule.app.service.collection_counts` pages
the same clause `collection_documents` pages, rather than issuing a second counting query, for
the same reason: a number that disagrees with the list it claims to count is worse than a slower
number.

**Why every query repeats its scope.** There is no session, and scope is read from the call's
own `collections` argument and nowhere else — so a `search` that omits it searches the **whole
workspace**, no matter how the previous call was scoped. The scope therefore travels on each
call, and comes back in `data.collections`, which is what lets a caller check that the argument
arrived rather than assuming it. A name that is not a collection here is refused with
`UnknownEntityError` and **no search runs**: a restriction that silently vanished would return the
whole workspace, ranked and plausible, which is the one failure mode worse than an error.

**Why top-`limit` absence is not corpus absence.** `search` returns the top passages of one
ranking. Finding nothing means the top of that ranking held nothing — not that the corpus does
not hold it — so the refusal a client writes has to carry the scope, the size of the collection
and the sample it took. "Nothing in *Engineering Architecture* supports this; the collection holds
3 documents and 15 chunks and the search returned 1 passage, none of which mentions the topic" is
a true sentence. "There is no such thing" is not, and nothing about the result distinguishes them.

**The recipe is bounded, and the bound is measured rather than assumed.** Each run records the
number of searches, the passages asked for, the passages returned, the passages left after
deduplication by document and heading, the serialized bytes of every MCP result, and an estimated
generator-token contribution where this machine has a BPE vocabulary — `None` where it does not,
because an unmeasured run reported as zero is an unmeasured run inside every budget. The ceilings
are declared before the run, not read off it.

**There is no summarizer between the search and the client.** The recipe assembles evidence and
hands it on; deciding what the evidence means happens outside it, where it can be seen. A
compaction step would be a component choosing what the client is allowed to read, and it would
have to be proposed explicitly, keep provenance, be replaceable, and be evaluated on its own.

Nothing in that suite depends on a hosted model, and that is deliberate: the transcript, the
accounting, the evidence and the refusal's inputs are all deterministic. Running a real model
over a `Qualification` is a useful thing to do by hand, and the record of one belongs with the
provider, the model, the reasoning setting, the date and the exact prompt — not in a test that
would go red when somebody else's sampler changed.

### 4.3 Interpreting retrieval as a client

The MCP initialization and the `search` and `ask` tool descriptions carry the following rules
because MCP is the primary unattended surface. The fields are already part of the shared payload;
the guidance adds no MCP-only result shape, and `tests/app/test_surface_parity.py` continues to
hold search envelopes byte-identical across MCP, HTTP and `--json`.

**Choose the cheapest operation that preserves the evidence.** `search` is the default when a
client needs passages, needs to test whether the corpus supports a claim, or can do its own
synthesis. `ask` spends a model call to synthesize prose and bind citations. Omitting `profile`
uses the configured profile. `fast` fetches fewer candidates and never reranks; `balanced`
fetches a larger set; `precise` searches the widest set and costs the most. The latter two ask
for reranking, which happens only when `rag.reranker` names one (it is unset by default), and
without a reranker no profile's confidence ceiling reaches `high`. A profile or
installation-configuration change means a different pipeline identity, and confidence from
different pipeline identities is not compared as if it were one measurement.

**Confidence is evidence strength, not answer correctness.** `confidence` and
`confidence_band` describe how strongly the retrieved passages support the query. They are not a
calibrated probability that a generated answer is correct. `none` and `low` are insufficient
support even when `hits[]` contains fluent-looking text; `medium` and `high` still require reading
the passages. `confidence_reason` is the human explanation and may be reworded, so clients branch
on the band and the fields below rather than parsing it.

For `search`, a client verifies `collections[]` — and `workspaces[]`, when it asked for
several — before using the result and treats `truncated: true` as a partial result: ranked
candidates were dropped to fit the context budget.
For `ask`, four fields distinguish states that an empty citation list cannot:

- `corpus_consulted: false` — retrieval did not run, which is not evidence of absence.
- `ungrounded: true` — passages were found but no citation survived verification.
- `context_truncated: true` — the answer saw only the passages that fit the context budget.
- `dropped > 0` — the named number of model-emitted citations failed verification and were
  removed.

**Recovery preserves scope.** For `none` or `low`, verify the echoed scope and
`collection_counts`, then ask a more specific or meaningfully different query under that same
scope. One `precise` retry is reasonable when missing evidence matters; cycling profiles until a
number rises is not. For truncation, narrow the question or scope, or use `precise` when its cost
is acceptable. An unknown collection is resolved again with `collection_list`; it is never
retried unscoped. An `ok: false` envelope is handled from `error.hint` when present rather than by
blind query changes.

---

## 5. Payloads

Defined in `manicule.app.results` — that module is the definition, this section is the tour.

### `ask` → `AnswerResultPayload`

`expansions[]`, `conflicts[]`, `explicit_definition`, `question`, `text`, `citations[]`,
`dropped`, `confidence`, `confidence_band`, `confidence_reason`, `corpus_consulted`,
`ungrounded`, `context_truncated`, `redacted`, `finish_reason`, `error`, `conversation_id`,
`message_id`, `model`, `elapsed_ms`.

Three of those are separate claims and are never combined:

- `confidence` is **absent** — not `0.0` — when the corpus was not consulted. "We did not
  look" and "we looked and there is nothing" are different answers.
- `ungrounded` means the context was non-empty and **nothing survived verification**. An
  answer with no citations because the corpus was not consulted is not ungrounded.
- `dropped` counts citations the model emitted that could not be verified. They were deleted
  rather than shown.

Each citation carries `slot`, `document_id`, `chunk_id`, `uri`, `title`, `heading_path`,
`kind`, `anchor`, `quote` and `verification`.

### `research` → `ResearchReportPayload`

Everything `ask` reports about the *answer*, plus the record of how the evidence was gathered:
`sub_questions[]`, `planned`, `model_planned`, `cycles_run`, `cycles_allowed`, `stopped_early`,
`passages_found`, `passages_cited`, `policy_withheld`, `corroborated`, `model_calls`,
`redactions`.

**It is deliberately not `Glossed`.** A run makes several retrievals, so it has several glossary
stories rather than one, and `explicit_definition` is a claim about *the* query that cannot be
made about a set of them. Publishing the three fields and populating none would be worse than
omitting them: an empty `expansions` is a positive assertion that no term fired.

The citation fields mean exactly what they mean on `ask`, because the report is produced by the
same answer path over a wider context — `dropped` still counts markers that failed verification
and were deleted, `ungrounded` still means the context was non-empty and nothing survived.

Four of the run fields are separate claims and are never combined:

- `passages_found` is what the searches turned up; `passages_cited` is how many of those the
  report was actually given, counted **after** the egress filter; `policy_withheld` is how many
  the data policy would not let leave the machine. Three numbers because "we did not find it",
  "it did not fit" and "we found it and did not send it" are three different facts, and the last
  one is the operator's own configuration working.
- `corroborated` counts cited passages that **more than one** sub-question retrieved. It is
  agreement between searches, and it is deliberately not folded into `confidence`, which
  describes one retrieval's ranking and is reported per sub-question. There is no run-level
  confidence: a mean across several retrievals describes none of them.
- `model_planned` is `false` when planning returned nothing usable and the run searched the
  question as asked. A run that degraded to one search is otherwise indistinguishable from a
  question that only had one facet.
- `stopped_early` says why the loop stopped before its cycle budget, or is empty. Reaching a
  bound and running out of things to ask are different facts about a run.

`research` is **not** read-only, for the two reasons `ask` is not and one of its own: it makes
several model calls and several retrievals for one invocation. What makes it reachable from an
unattended surface at all is that all of it is bounded before the run starts —
`research.max_cycles` rounds of at most `research.max_sub_questions` searches, inside
`research.timeout_s`. That is the same argument `document_reindex` makes against
`document_reindex_stale`: one document is a bound.

### `search` → `SearchResult`

`expansions[]`, `conflicts[]`, `explicit_definition`, `query`, `profile`, `count`, `hits[]`,
`confidence`, `confidence_band`, `confidence_reason`, `expanded_query`, `route`, `cached`,
`truncated`, `elapsed_ms`, `collections[]`, `workspaces[]`.

Each hit carries the passage, its document, its anchor, the `workspace` it came from, its
effective `score` **and** `scores` — the score every pipeline stage gave it. The per-stage
history is kept because "reranking helped" is only checkable while the pre-rerank score survives.

**`workspaces` is the one argument that reaches past this workspace**, and it is an
administrator's. Every surface takes it — `GET /api/v1/search?workspaces=a&workspaces=b`, the
`search` tool's `workspaces` list, `manicule search QUERY --workspaces a,b`, and the search page's
workspace picker — and every surface hands it to the one service method that owns the rule
(§7). Naming none, or only the serving workspace, is the ordinary search on the ordinary path;
naming others merges one scoped search per named workspace into one ranking by cosine
([`retrieval.md`](retrieval.md) §3.2), with every hit's `workspace` saying where it came from
and `workspaces[]` echoing what ran. The serving workspace is searched only when it is named.
A spanning search consults no glossary, so `expansions[]` and `conflicts[]` are empty and
`expanded_query` is blank, and its route is always `retrieve`. `ask` and `research` take no
such argument: spanning tenants in an answer is a disclosure decision nobody has made.

`--workspaces` is not `--workspace`/`-w`: the global option runs a whole command *in* one other
workspace, and this one searches several *from* this one. The help text says so where both are
listed.

### `document_resolve` → `DocumentResolved`

`document`, `resolved_by`, `content`, `encoding`, `byte_count`, `unavailable_reason`,
`indexed_at`, `version_token`, `age_seconds`, `stale`.

The operation another local program calls when it holds a source's own identifier rather than
manicule's — a Confluence page id, or a URL somebody pasted — and wants the document behind it
without holding that source's credentials. Three things about it are contract rather than
implementation.

**`content` is the retained source bytes, not the chunks.** Exactly what the connector
delivered: storage-format XHTML or Atlassian Document Format for a Confluence page. It is not
the chunks concatenated, and a consumer must not build it that way — chunks carry 64 tokens of
overlap on prose and lists, so concatenating them duplicates text. `encoding` is `utf-8` or
`base64`, decided by whether the bytes actually decode rather than by what `media_type`
declares, so an attachment mislabeled upstream arrives intact rather than as mojibake.

**`resolved_by` says which handle answered, because the three are not equally strong.**
`document_id` and `source_id` are identity — the latter resolves by *deriving* the document id
from `(workspace, source, source_id)` rather than by searching, so it cannot match two
documents. `uri` is display data a source may change; nothing constrains it to be unique, a
match is exact, and a URI naming more than one document is `AmbiguousHandleError` listing every
candidate rather than a silent pick. A page renamed since it was last synced is stored under
its former URI and is a miss.

**`stale` is never a claim that the source has changed.** Nothing on this path reaches a
network. It answers only whether the copy is older than the `max_age_s` the caller named, and
is `null` when no `max_age_s` was given or when the copy has no `indexed_at` to measure — "not
asked" and "nothing to measure", neither of which is `false`. `max_age_s` is reported against
and never enforced: the document comes back either way. `connector_sync` is what refreshes it.

`content` is `null` in two cases that are deliberately distinguishable in
`unavailable_reason`: retention was off when the document was last ingested, or the bytes were
retained and have since been reclaimed by the sweep. The first is a setting to change; the
second is the retention policy working. `content=false` suppresses the body without either
reason being set, since not asking is not a failure to hold.

### `explicit_definition` → the `Glossed` contract

The first three fields of both payloads above are one contract, declared once on `Glossed` and
inherited by both — which is why they lead. `expansions[]` and `conflicts[]` are what the
glossary had to say about the query; `explicit_definition` is whether the result *answers* it
by showing a definition.

Three things about it are contract rather than implementation detail:

- **It is a classification, never a quantity.** It is copied from
  `Confidence.explicit_definition` ([`retrieval.md`](retrieval.md) §14.6.1) and enters no
  arithmetic, so `confidence`, `confidence_band` and the components behind them are exactly
  what they were before this field existed. `true` beside `0.00 (none)` is a normal result and
  not a contradiction: the similarity really is at the corpus's noise level, and somebody
  really did write down what the term means. Presenting the number as improved because this is
  set is the one misreading it exists to prevent.
- **It defaults to `false`, and `false` means "no claim".** A payload stored before the field
  existed parses and reports `false`; a client written before it existed parses one that
  carries it. `false` covers an ordinary use of a defined token, a term two documents disagree
  about, a defining passage that did not reach the delivered context, a directly-routed query,
  and a corpus that was never consulted — all of which are "we are not showing you a
  definition" rather than "there is none".
- **`true` always resolves to a passage.** The model refuses `explicit_definition: true`
  alongside an empty `expansions[]`, so a client can read the first expansion's `document_id`,
  `chunk_id`, `title` and `uri` without a presence check. Each expansion also carries its own
  `provenance` — the same `SourceReference` a hit or a citation carries, `null` for a document
  with no authoritative record — so the source identity of a definition is on the expansion
  rather than joined from a hit that may not be there.

`confidence_reason` says the same thing in English and remains the reader-facing explanation.
It is prose written for a person: parse the boolean, not the sentence.

### `provenance` → `SourceReference`

On every search hit, every answer citation, every glossary expansion and every document
summary — and `null` on all four unless the document carries authoritative source metadata
([`storage.md`](storage.md) §4.2.1): a locally mirrored page with a sidecar manifest, or any
connector supplying the same record.

`title`, `canonical_uri`, `source_id`, `version`, `content_type`, `modified_at` and
`section_path` describe the **publication**. `snapshot_path`, `snapshot_checksum` and
`retrieved_at` describe **this installation's copy**. `indexed_at` is neither: it is when
manicule indexed that copy.

`content_type` is the media type the **source** published, which is not always the one this
installation stored — a page served as one thing and mirrored to a file whose suffix says
another has two answers, and `DocumentSummary.media_type` is the local one. A reader
being pointed at the document needs the first group; an audit of what was actually read needs the
second; reproducing a result months later needs both — so the citation carries both rather than
choosing. `unavailable_reason` is present when a record was attempted and refused, because a
silently ignored manifest presents as a citation naming a filename, which is indistinguishable from
having written no manifest at all.

Three things about it are contract rather than implementation detail:

- **`null`, not an empty object**, for a document with no record. "There is no canonical address"
  and "the canonical address is the empty string" are different claims, and a consumer branching on
  presence should have one thing to look at.
- **The field is `provenance`, not `source`.** `source` is already on `DocumentSummary` and means
  the name of the connector that owns the document. Two senses of one word on one model is a field
  somebody reads wrong once and then builds on.
- **`title` and `uri` on the citation itself are already canonical** wherever a record exists,
  because the pipeline writes them into the columns every surface reads. This block is the
  structured form, for a consumer that needs the version it cited or the snapshot it was read from
  rather than a line to display.

`conversation_messages` replays stored citations and reports `provenance: null` on them. A stored
citation records **what was shown**, its title and URI frozen as they were at answer time; this
block reports **what is true now**. Attaching a live one to a historical record would let a
replayed conversation claim it had cited a version that did not exist yet.

### `knowledge` → `KnowledgeReference`

On every search hit, every answer citation and every document summary — and `null` on all three
unless the document is a **structured memory**: Markdown whose front matter declares a
`knowledge_type` ([`memory-authoring.md`](memory-authoring.md) §6). It is a different thing from
`provenance`, and the two are independent: `provenance` says a document is a *copy of* something
published elsewhere, and `knowledge` says it is a *claim* that cites where it was said.

`knowledge_type`, `evidence_status`, `evidence`, `oldest_said_at`, `newest_said_at`,
`relationships` and `unavailable_reason`. Each `evidence` entry is `kind`, `locator`, `said_at`,
`quote` and `author`.

Four things about it are contract rather than implementation detail:

- **Attested, never verified.** Every field is what the memory's author recorded; manicule cannot
  open a permalink and nothing here says it did. `evidence_status` is a statement about the
  *sources* (`single_source`, `corroborated`, `disputed`, `superseded`), and the word "verified"
  is deliberately absent from the vocabulary, because an answer citation's `verification` already
  means a quotation that resolved against the text it cites. Two meanings of one word on one
  payload is how a reader comes to treat a chat message as checked.
- **`said_at` is when the *source* said it**, and `newest_said_at` is the age to weigh the memory
  by. It is never when the memory was written or indexed: a memory written last week from a
  message sent three years ago is three years old, and `indexed_at` would say last week.
- **`null`, not an empty object**, for a document that is not a memory, for the reason
  `provenance` gives. A memory whose record was declared and **refused** is *not* `null`: it
  reports `unavailable_reason` with every other field empty, because a memory whose evidence was
  malformed otherwise reads as one nobody cited.
- **Relationships are reported as declared.** The target is a slug and is not looked up, so a
  `superseded_by` pointing at a memory that does not exist reads the same as one that does.

`conversation_messages` replays stored citations with `knowledge: null`, for the reason
`provenance` does: a stored citation records what was shown, and this block reports what is true
now.

### `index_path` / `connector_sync` / `import` → `IngestReport`

`connector`, `discovered`, `ingested`, `skipped`, `failed`, `expanded`, `collected`,
`uncollected`, `by_status`, `error`, `outcome`, `enumeration_completed`, `watermark_advanced`,
`retry_required`, `intentionally_bounded`, `unrecorded`, `incomplete_reason`, `elapsed_ms`, and, on
a full `connector_sync` only, `reconciliation`.

`reconciliation` is the `ConnectorReconciled` payload below, for the deletion-detection pass that
follows a completed full sync (`ingest.md` §11), and `null` when no pass followed: the run was
bounded, acquire-only, incremental, incomplete, the connector holds no documents, or a proposal
was already waiting. A pass that failed or was refused is reported there and does not change the
sync's own `outcome`, because the sync succeeded.

`by_status` is the run's own counter table rather than a summary of it. A document that ended
`no_extractable_text` is neither an ingest nor a failure, and collapsing the two would hide
exactly the outcome that needs looking at.

`collected` and `uncollected` are the one pair here that is **not** a counter the run kept. They
are measured once when it finishes, over this source's live documents, and they answer a
question none of the others can: a run that indexed five hundred documents into a workspace
whose collections are gone reports five hundred ingested, zero failed and `outcome: complete`,
and every collection-scoped search over the result then refuses. The numbers are about the
**source** rather than about the run, because membership is evaluated rather than stored
([`storage.md`](storage.md) §11.2) — a document this run skipped as unchanged is in exactly the
collections one it indexed is, and a figure counting only the touched half would be a smaller
number meaning nothing in particular. For the same reason they are a point-in-time evaluation
and not a durable fact: a rule changed five minutes later moves them, exactly as it moves
`collection_counts` (§4.2).

`null` for both means *not measured* — kept distinct from `0`, because zero documents in no
collection is the healthy answer and a path that never asked must not be able to report it.
`import` always reports `null`, and is the case that makes the distinction earn its keep:
`connector` on an import is the literal string `import`, a label for the run, while every entry
is filed under the source the archive recorded for it and one archive may carry several — so
counting that label would match no document and report a confident zero. `doctor`'s
`collection-membership` check (§5) asks the same question of the whole workspace, which is the
granularity a restored archive actually raises.

`outcome` is the automation contract:

| Outcome | Envelope / CLI | Meaning |
|---|---|---|
| `complete` | `ok: true`, exit 0 | Enumeration finished and every accepted item has a durable outcome. `failed > 0` may still be present when those failures are recorded and repairable. |
| `bounded` | `ok: true`, exit 0 | `--limit` intentionally stopped a prefix. `intentionally_bounded` is true and no watermark advances. |
| `incomplete` | `ok: false`, exit 1; HTTP 503 | An unexpected enumeration or pipeline failure occurred, or an accepted document left no durable record. Retry is required. |

An incomplete envelope retains this payload in `data` and puts the same typed reason in
`error` and `data.incomplete_reason`; counters therefore survive the failure signal. The old
free-form `data.error` remains for compatibility, but new callers should branch on `ok` and
`data.outcome`, never parse it. `enumeration_completed` answers only whether the source walk
finished: it can be true while `outcome` is `incomplete` when `unrecorded > 0`.

The control socket proxies the same envelope unchanged. MCP returns it as a tool result. The
scheduler counts `incomplete` as a failure and retries on its next interval. `connector_list`
exposes `last_outcome`, `retry_required`, `last_error_type`,
`last_enumeration_completed`, and `last_watermark_advanced` from the connector's last-run
metadata, so an operator need not infer failure from a missing `last_synced_at`. It also exposes
where deletion detection stands: `reconcile_interval_s` (the connector's own or the installation
default; `null` for a disabled connector), `last_reconciled_at` (the last clean pass),
`reconcile_overdue`, `reconcile_proposal_pending`, and the waiting proposal's
`reconcile_proposal_missing` and `reconcile_proposal_live`.

Before this contract, a cursor expiry could return `ok: true` with `data.error` populated. It
now retains the counters while failing explicitly:

```json
{
  "op": "connector_sync",
  "ok": false,
  "data": {
    "outcome": "incomplete",
    "enumeration_completed": false,
    "watermark_advanced": false,
    "retry_required": true,
    "discovered": 200,
    "ingested": 180
  },
  "error": {
    "type": "CursorExpiredError",
    "message": "the search cursor expired"
  }
}
```

The other shape worth writing down is the one that is not a failure anywhere and is still worth
looking at — a run that did everything right into a workspace with nothing to file it under:

```json
{
  "op": "connector_sync",
  "ok": true,
  "data": {
    "outcome": "complete",
    "discovered": 503,
    "ingested": 503,
    "failed": 0,
    "collected": 0,
    "uncollected": 503
  }
}
```

Nothing here is an error and `ok` is correctly `true`: every document was fetched, parsed,
chunked, embedded and stored, and all of it is searchable. What the last two numbers say is that
a collection-scoped search over this corpus reaches none of it. The command line prints the pair
as `in collections` and `in no collection`, and says the sentence out loud when the first is
zero.

### `connector_reconcile` / `connector_reconcile_resolve` → `ConnectorReconciled`

`connector`, `action` (`reconcile`, `dry_run`, `confirm`, `discard`), `outcome`, `seen`, `live`,
`missing`, `deleted`, `proposal_pending` and `error_type`. **Counts and a class name, and nothing
else:** never a source id, title or URI, because this payload is returned over every surface and a
list of what was deleted from a mailbox is itself what a deletion exists to get rid of.
`error_type` is the failure's class, never its message, since a source client's message can carry
the URL it was asking for.

| Outcome | Envelope | Meaning |
|---|---|---|
| `applied` | `ok: true` | The diff was applied; `deleted` may be zero. |
| `previewed` | `ok: true` | A dry run: `missing` is what would be deleted. It consumed its inventory and cannot be applied later, so applying enumerates again. |
| `confirmed` | `ok: true` | The proposal's reviewed set was soft-deleted, without enumerating again; documents republished or seen since are skipped, so `deleted` can be below `missing`. |
| `discarded` | `ok: true` | Nothing was deleted, the proposal was cleared and the interval restarted. |
| `proposed` | `ok: false`, HTTP 409, `ReconciliationRefusedError` | The diff exceeded `ingest.reconcile_max_delete_fraction`. Nothing was deleted; `proposal_pending` is true. |
| `blocked` | `ok: false`, HTTP 503, `ReconciliationBlockedError` | A backup held the data when the pass reached the step that deletes (or when a confirmation would have applied). Nothing was deleted; a completed inventory is kept, so the next attempt applies it without asking the source again. |
| `failed` | `ok: false`, HTTP 503 | The source could not be enumerated completely, so nothing was deleted. `error_type` names the class. |
| `none_pending` | `ok: false`, HTTP 404, `UnknownEntityError` | `--confirm` or `--discard` found no proposal for the connector's current scope. |

An unsuccessful outcome retains its counts in `data` beside the error, the way an incomplete
ingest retains its counters. Both operations are writers: the command line proxies them to a
running server. An unknown connector is `UnknownEntityError`, and a disabled one is refused with
`PolicyError` for a pass but not for answering a proposal that was already waiting. Neither tool
is on the socket or HTTP-mounted MCP surface (§6.1), because both write; that surface keeps its
twenty-seven.

### `doctor` → `Diagnosis`

`state`, `schema_version`, `manicule_version`, `checked_at` and `checks[]`, each
`{name, state, detail, facts, remedy}`. States are `ok`, `degraded`, `failing` and `unknown` —
the last is a check that could not run, which is deliberately not `ok`.

`state` is the **worst** state among the checks. `checked_at` is ISO 8601 in UTC: a health
record with no time on it cannot be told from a stale one somebody pasted. `schema_version` is
the shape of this payload and moves only when the shape does, which is what a consumer pinning
behavior actually wants — `manicule_version` and the envelope's `version` both move with every
release whether or not anything changed.

Checks, in the order `doctor` emits them: `configuration`, `transport`, `sign_in`, `plugins`,
`storage`, `permissions`, `index`, `vector_integrity`, `vector_backend`,
`legacy-snapshot-migration`, `glossary`, `connectors`, `reconciliation-overdue`,
`reconciliation-proposals`, `authoring`,
`collection-membership`, `sessions`, `gmail-credential`, `outlook-credential`, `security_alerts`,
`document-identity`,
`document-content`, `extractable-text`, `wiki-provenance`, `grammars`, `vocabularies`, `models`,
and
`component:<kind>:<name>` for anything already constructed.

`legacy-snapshot-migration` reports the background pass that gives retained originals from
before snapshots existed an owner (`docs/storage.md` §11.8). It is `ok` when no connector is
waiting, and `ok` while a live lease shows a pass in progress, with the documents recorded so
far in the sentence: that is the expected state after an upgrade on a large old corpus, and it
does not affect serving or reads. It is `degraded` only when connectors are still waiting and no
pass holds a live lease, which means no serving writer is running it; the remedy is `manicule
serve`, which runs the pass in the background and resumes where it stopped. A store that is not
the SQLite document store reports `ok`, not applicable. `facts` are `pending_connectors` (capped
at one page, so "at least" when it reaches 100), `running` and `journaled`: counts and a boolean,
never a connector name, source id or path. It is `unknown` if the state could not be read. It
reads durable rows, so a `doctor` typed in a separate process sees the serving writer's progress.
Migration state is not part of readiness: `/readyz` does not wait for the pass.

`extractable-text` is `degraded` when more than 5% of a source's documents ended
`no_extractable_text`. It is the trigger [#23](https://github.com/mgd43b/manicule/issues/23)
names: a handful of unreadable documents is ordinary, a share of them usually means the source
is scanned, and OCR is the capability manicule does not have. Nothing is damaged — the documents
are stored with the right status and are selectable for re-parse — which is why it is amber
rather than red.

`authoring` is `ok` when the feature is off. Configured, it asks whether each name in
`authoring.collections` is a collection this workspace has — `failing` if not, because
`document_create` into a collection that does not exist refuses rather than writing — and then
whether that collection's rule selects its own directory beneath the source's root. A
collection with no such prefix is `degraded`: authoring still works, but it is the only thing
that works, because `document_create` writes membership one document at a time. A file that
reached the same directory by a sync joins nothing, and the only symptom is a collection-scoped
search quietly returning less. The remedy names the `collection rule set` command that ends it.

Under `authoring.collections_from_directories` the same check reads the source root's top-level
directories instead of a list (`facts.mode` is `directories`; `list` otherwise) and nothing in it
is `failing`: a directory with no collection yet is `degraded`, because the next
`document_create` into it creates one and until then its synced documents join nothing; so is a
directory whose collection does not select it, and a directory whose name cannot be a
collection (one the workspace would spell differently, or one differing from another only by
case). Hidden, excluded and non-directory entries are not collections and are not reported.
`facts.excluded` is always empty in that mode.

`connectors` is `ok` with no sources configured, and `ok` when every configured source is named
after its own type. Otherwise it counts the documents filed under a connector *type* name while
an instance of that type is configured under a different one — the identity change in
[#94](https://github.com/mgd43b/manicule/issues/94), which moved `documents.source` from the
component name to the instance name. Those documents keep working; the next sync indexes the
same pages again under new ids and leaves the existing rows behind, so the corpus appears to
have doubled with nothing reporting an error. `degraded` rather than `failing`, because the
damage is prospective: it names the affected type names in `facts.affected`, the count in
`facts.documents`, and a `document list --source` command to inspect them with. `connector
reconcile` does not reach them: it only compares documents filed under an instance's own name,
and these are filed under the type's, so the wording deliberately offers no reconciliation for
them.

`reconciliation-overdue` is `degraded` when an enabled connector that holds documents and has no
deletion proposal waiting has gone more than twice its reconcile interval since a pass last
concluded, by a clean pass or an operator's discard (a connector that has never reconciled counts
as overdue). `facts` carry `overdue`, the connector names, and `count`. The remedy is
`manicule connector reconcile NAME`, because a served manicule would have run the pass itself.
`reconciliation-proposals` is `degraded` while a pass refused by the deletion ceiling waits for
`--confirm` or `--discard`; `facts` carry `waiting`, the connector names, and `missing`, the total
documents those proposals would delete. Both name connectors and counts, never a source id, and
both are `unknown` if the corpus could not be examined. Both are `ok` when no source is configured.

`collection-membership` asks the same question of every collection rather than only the ones
authoring names, and it asks it of the corpus rather than of the configuration. `facts` carry
three numbers — `documents`, `collections` and `uncollected` — and the last is the complement of
membership: live documents that no collection holds, by hand or by rule.

**A workspace holding documents and no collections at all is `degraded`.** There, a
collection-scoped `search` refuses the scope, `collection_counts` refuses the name and
`document_create` refuses the write, so a whole surface of the product answers refusals while
every other signal reports health — an unscoped search answers, `index --stats` counts the
corpus, and the sync that wrote it said `outcome: complete`. It is also what a corpus nobody
organizes by collection looks like. The two are indistinguishable from here, and the answer to
an ambiguous state that is expensive to be wrong about is to report it rather than guess; a
deployment that has chosen it excludes the check by `name`. The remedy is `collection list`,
because what to recreate is a thing only the operator knows.

**Documents outside collections that do exist is `ok`, with the count in the sentence.**
Collections are optional and a corpus can be partly organized on purpose, so amber here would
put a permanent warning on every corpus anybody has indexed without filing all of it — which is
how a reader learns to skim `doctor`. `collection orphans` — command line only, and in §4's operation
table — names the documents; it reports rather than removes unless asked to.

It is never `failing`. Nothing stored is damaged and nothing is lost, which is the same reading
`connectors` applies to prospective rather than present harm.

`transport` reports the bind: `ok` for loopback, `degraded` for a non-loopback bind with
authentication on, and `failing` for one without it — including when `--no-authentication` made
that deliberate, where the wording says so and the remedy becomes "configure authentication"
rather than "bind loopback". In team mode with no authentication it is `failing` on any address,
loopback included, because every server start will be refused (§6); `facts.installation_mode`
says which mode was read. It is likewise `failing` on loopback when authentication is off and the
installation holds a sensitive source (§6, "Sensitive sources take the way out away"), without
serving, and `--no-authentication` does not change that. In that case `facts.sensitive_sources`
lists the source names (connector instances); with authentication on, the key is absent.

`sign_in` is `ok` when `security.auth.mode` is not `oauth` — there is no browser sign-in to get
wrong — and otherwise lists every condition `build_app` would refuse to serve with (§9.2.1): a
signing key, a provider that applies to this workspace, a `redirect_uri` that is this
installation's callback, and an allowlist that admits somebody.

**It judges the address this process actually took**, not the one configuration holds. `--host`
is a command-line option, so a server started with `--host 0.0.0.0` leaves
`security.transport.bind_host` at its configured default — and a check reading configuration
would report "reachable only from this machine" about a process answering the network. `facts`
carry both: `bind_host` and `loopback` describe what was bound, `configured_bind_host` what the
file says. A process that bound nothing — `manicule doctor` at a terminal, or a stdio server —
has no address to prefer, so it is diagnosed from configuration, which is then the only honest
answer.

The address is recorded by the two functions that *decide* one, `manicule.api.serve.address_for`
and `manicule.mcp.serve.address_for`, rather than by whichever code goes on to listen. Every
serving path reaches a bind through one of them — the command line, an embedder calling
`manicule.api.serve.serve`, a production ASGI server building the application — so a path added
later records its address without anybody remembering to, and the API health route and the MCP
`doctor` tool describe the same address the process answers on. A refused bind records nothing,
because it decided none.

`serving_unauthenticated` is read the same way, from how *this process* was started, so it is
`true` only in a diagnosis produced inside a serving process and `false` from a fresh `manicule
doctor`. `unauthenticated_authoring_configured` is that and `authoring.configured` together —
the bind an operator most wants to find, because it accepts writes into a corpus rather than only
reads out of one.

That last one reports **configuration, not write-readiness**, and its name says so.
`document_create` needs more than `authoring.configured`: the named collection has to exist in
the store, which is a lookup this synchronous check cannot make. It would also be the wrong
question — a collection nobody has created yet is one `collection_create` away, and a check that
reported "no exposure" until somebody made it would go quiet exactly while an operator was
setting the thing up.

`outlook-credential` is the same question of Microsoft for each enabled `outlook` source: it resolves
the refresh token (from the configuration, `refresh_token_file` or the environment), refreshes an
access token and calls `GET /me` once, and compares the mailbox that answered with the configured
`account` by the rule (`identity_mismatch`) the connector applies at setup and at the start of every
run ([`connectors/outlook.md`](connectors/outlook.md) §1.4, §10). It is `ok` when no enabled source
is of that type, `failing` for a missing token, a revoked grant, a refused app registration or a
token for another mailbox, and `degraded` when Microsoft did not answer or when a rotated token
would not be kept (`token_not_persisted`, `token_file_unwritable`). **It never writes a
rotated token**: `doctor` is a read. Like `gmail-credential` it reports source names and a fixed word
per outcome, never an address.

`gmail-credential` asks Google whether each enabled `gmail` source's credential works for the
mailbox it names. It is `ok` when no enabled source is of that type, so a corpus without Gmail
never sees it fail. For each enabled source it resolves the client secret and refresh token,
refreshes an access token and calls `users.getProfile` once, then compares the mailbox that
answered with the configured `account` — by the rule (`mailbox_mismatch`) the Gmail connector applies
at setup and at the start of every run, before it reads anything
([`connectors/gmail.md`](connectors/gmail.md) §1.2, §1.4). It is
`failing` when a sync would stop on the source's settings or credential: options that do not
validate (nothing else reports those), an installation without the HTTP client (`pip install 'manicule[connectors]'`), a missing client secret or refresh token, a
grant Google no longer honors, an OAuth client Google refuses (or a project with the Gmail API off), or a token for a different
mailbox. It is `degraded` when the only trouble is that Google did not answer, which says
nothing about the credential (a source whose probe takes longer than 15 seconds is counted
that way, and sources are probed concurrently, so the check holds `doctor` for 15 seconds at most). This check is a network call, one refresh and one `getProfile`
per enabled Gmail source, and it is the only check besides `component:*` that contacts another
machine. Every surface that runs `doctor` runs it — the command line, the MCP tool, `GET /api/v1/health` and the web
dashboard — so a running server reuses a source's result for 30 seconds rather than
spending that call each time one of them is opened, and says so the way `component:*` does:
`facts.observed_seconds_ago` and `facts.freshly_measured`, with `(observed Ns ago)` in `detail`
when it was not measured just now. Only results that needed Google are reused; a problem found
without asking it (options, a missing secret or client library) is re-checked every time. A
`manicule doctor` from the command line is a new process with nothing reused, so it always
measures. (`/healthz` and `/readyz` run no check.) `facts.sources` maps each source's name to one of a fixed set of words —
`ok`, `invalid_options`, `dependency_missing`, `missing_secret`, `different_mailbox`, `grant_revoked`, `credential_rejected` or
`unreachable` — and neither it nor `detail` ever carries an address, a token or a secret:
`doctor` output is read by more people than the mailbox is. The remedy for a
revoked grant, a refused client or a token for the wrong mailbox is to run `manicule connector login
<name>` as the configured account and supply the token it writes as the source's
`refresh_token`. For a missing secret it names the two settings, and for an unreachable Google it says to check the
network and run `doctor` again. A passing check means the credential is ready, not that mail is
being indexed: whether a sync completed is `connector list`'s question.

**`name` is the stable identifier.** It is what a monitor selects on, so it is chosen once and
does not move with the wording. `detail` is the sentence a person reads and is free to be
reworded; `facts` is the same finding as data, so that nobody has to recover a number by
parsing English; `remedy` is what to do about it — a command where there is one, otherwise the
shortest actionable instruction. `remedy` is empty on a healthy check, and on one whose repair
depends on how the state was reached rather than on a step that can be named: an empty `remedy`
means manicule has nothing specific to suggest, never that the check is fine.

**`component:*` checks, and `gmail-credential` and `outlook-credential` for a configured mail source, are the only parts
of a diagnosis that leave the machine**, and `component:*` is bounded twice because of it. Components are asked concurrently rather than in turn, so a
diagnosis costs the slowest remote check instead of the sum of all of them; one that does not
answer within its own timeout is `degraded` with a detail saying so, and the whole sweep has a
deadline past which outstanding checks are named as outstanding rather than dropped. "It did
not answer" is never rendered as `ok`.

A sweep also answers for a short while rather than being repeated per page load, because
ordinary navigation asks the same fleet-wide question several times in a few seconds. Reuse is
declared where it happens: every component check carries `observed_seconds_ago` and
`freshly_measured` in its `facts`, and a check that was not measured just now says so in its
`detail` too. A cached green is never presented as a new one, and a component constructed since
the last sweep is measured rather than answered for.

**These four states are the only status vocabulary manicule has**, and `--json` reports exactly
the words the terminal prints. A contract spelling its statuses differently from the human
output is a trap: somebody reads the screen, writes `error`, and matches nothing forever. A
consumer that needs the conventional triple maps `ok`→`ok`, `degraded`→`warning`,
`failing`→`error`, and `unknown`→`warning` — `unknown` has no equivalent in that triple, which
is the reason the triple is not what is emitted: "could not be measured" and "measured, fine"
are different facts and collapsing them loses the one worth acting on.

**Nothing here carries a secret, a credential, a token or an environment variable's value.**
Paths through `$HOME` are reported as `~/…`: the home directory's name is the account name and
was never the part anybody needed, while everything below it is kept so the reader can still
`cd` to what it names and paste the `chmod` back. A path outside the home directory —
`/srv/manicule` — is reported whole, because it names no account. Where a check is caused by an
environment variable, it names the **variable** and that it is set, never its contents.

### `doctor`'s exit status

`manicule doctor` exits **0 whenever it produced a diagnosis, whatever the diagnosis says**,
and this is deliberate rather than an omission. The exit status tracks the envelope's `ok`
across every operation uniformly — 0 for a result, 1 for an operation that failed, 2 for a
usage error Typer rejected. Producing a diagnosis of a broken machine *is* the operation
succeeding. Making this one command exit non-zero on a `failing` check would leave `"ok": true`
and a non-zero status disagreeing, so a script reading the envelope and a script reading `$?`
would reach opposite conclusions about the same run.

So a health gate reads the payload rather than the status, and `docs/deployment.md` §2 carries
the recipe. `doctor` still exits **1** when it could not produce a diagnosis at all — a
configuration that will not load — and **2** on a usage error.

**`doctor` builds nothing expensive.** No model runtime is loaded and no document is read, so
it is safe on an installation that is not working — which is the only time anybody runs it.

**`manicule doctor --fix` is the one exception, and it is a flag for that reason.** It performs
the repairs `doctor` knows how to perform — today two, and they are one repair against two
libraries with the same gap: seeding the declared tree-sitter grammars
([`parsing.md`](parsing.md#81-grammar-packaging-is-the-real-problem) §8.1) and the BPE
vocabularies every search measures a context with
([`retrieval.md`](retrieval.md#72-two-token-counters-and-using-the-wrong-one-is-a-category-error) §7.2), each from an offline
bundle if one is installed and from its upstream otherwise — and then reports the state that
resulted. They are the only parts of this command that write to the machine, and with
`component:*`, `gmail-credential` and `outlook-credential` the only ones that use the network. The flag is passed by **the command line alone**: the MCP tool and `GET /api/v1/health`
call the report, because a diagnostic an assistant can reach should not be able to start a
download. `manicule init` runs the same repairs, which is how a fresh install ends up able to
parse code and answer a question rather than discovering at first index, or at first search,
that it cannot.

The two absences are reported at different severities on purpose. **Missing grammars are
`degraded`**: a corpus of Markdown and PDFs works perfectly without one, and a red check on a
healthy machine teaches an operator to ignore `doctor`. **A missing vocabulary is `failing`**:
every context is measured with it whatever the corpus holds, so a machine without one cannot
answer a question at all.

`stats`, `index_status` and `doctor` are deliberately thin. Trends, history and alerting
belong to Operations ([#14](https://github.com/mgd43b/manicule/issues/14)); a surface that
invented them here would be a second, weaker copy of that subsystem.

---

## 6. Where a server listens

`manicule start` serves MCP over **stdio** by default, which opens no socket at all. There is
no address to get wrong on the path everybody uses, and stdio carries the **whole** tool
surface — stdin and stdout are a pipe between one client and one process, so a write tool on it
is unreachable from a network by construction.

`--transport http` serves the **HTTP API, the browser surface and MCP together**, on one port.
`--mcp-only` serves MCP alone over that socket. Either way the address goes through
`manicule.app.bind.resolve_bind`, and a non-loopback bind needs **all three** of:

1. a host that is not loopback — and the configured default is `127.0.0.1`, so this is always
   something a person wrote down;
2. `--allow-public-bind`, which no configuration file can set and no default supplies;
3. `security.auth.mode` set to something other than `none`, **or** `--no-authentication`, which
   no configuration file can set either.

Any one missing is a refusal naming which. None of the three can be reached by omission: the
absent value in each case is the safe one. Two further refusals hold on every address, loopback
included, and no argument waives them: team mode without authentication, and a sensitive source
without authentication (both below).

`tests/app/test_bind.py` asserts each condition separately, asserts the positive case so the
policy is not merely "refuse everything", and reads the source tree to check that **no module
but the bind policy names an all-interfaces address**. That last one is what survives a future
server that binds a literal instead of asking.

#### `--no-authentication`, and why it is an argument

The third condition is the only one with a way out, and it is there for the installation
manicule is actually for: one operator, one corpus, a private network they own, where an API key
between a person and their own index is ceremony. Without it that deployment either edits no
configuration and cannot serve, or turns on authentication it has no use for.

**It is a command-line argument rather than a setting, for the same reason `--allow-public-bind`
is.** A configuration key granting this would put an unauthenticated listener one file edit
away — in a file that is copied between machines, templated by a deployment tool and committed
to a repository — and the whole point is that it takes a person at a terminal. There is no
`security.auth.allow_unauthenticated`, and `tests/app/test_bind.py` walks every settings field
to assert there never is one.

**Both flags are required, and neither implies the other.** "I accept that there is no
authentication" and "I meant to put this on the network" are two statements, so
`--no-authentication` satisfies the third condition and only the third: a wide bind still needs
`--allow-public-bind` beside it. Folding them into one argument would hand a public bind to
somebody who wanted a private unauthenticated one. It waives nothing else: team mode and a
sensitive source refuse an unauthenticated socket whatever is typed (below).

**It is loud rather than silent, in two places.** The start banner names the flag, says that
every caller is an administrator, and — when authoring is configured — names the corpus they can
write into. And `manicule doctor`'s `transport` check stays **failing**, reworded to say that
this is deliberate: an unauthenticated index on a routable address is the same exposure whether
or not somebody meant it, so a check that softened to `ok` because an argument was typed would be
reporting an intention rather than a state. A deployment that has chosen this excludes the check
by `name`, which is what `name` is for — `docs/deployment.md` §2.

**It serves the whole surface, authoring included.** That is the capability it exists for, and
§6.1 says why a read-only version of it would be pointless.

There is a **second** refusal, and it is deliberately not the same code. `resolve_bind` decides
an address; `manicule.api.app.build_app` decides whether an *application* may exist at all, and
refuses to build an unauthenticated one whose address is not loopback. That one fires even when
something other than `manicule start` is doing the listening — a container entry point, a
production ASGI server, a hand-written uvicorn call.

**Two, and deliberately not three.** `Settings.policy_problems` carried the same condition for a
while, and `build_container` raises on it out of `Runtime.open` — which happens for *every*
command. So a pod serving with `--no-authentication`, whose configuration necessarily holds a
wide `bind_host`, could not run `manicule index --stats`, and could not run `manicule doctor`
either: the tool an operator reaches for when that deployment is the thing misbehaving. Neither
opens a socket. The refusal even advised passing `--no-authentication`, an option declared only
on `serve`, so every other command answered with an unknown option.

A rule about what may *listen* belongs where something listens. It is enforced at the two points
above and nowhere else, and `doctor`'s `transport` check reports the same condition as a finding
for anybody who wants to know without serving. The same two points enforce the team-mode and
sensitive-source refusals below; `stdio` opens no socket and is not refused by either.

#### Team mode takes the way out away

Everything above about an anonymous caller rests on there being one operator for that caller to
be. `mode = "team"` says there is not — several people share the installation — so **a team
installation with `security.auth.mode = none` is refused wherever a socket is made, loopback
included**, and `--no-authentication` is refused rather than allowed to waive it: an anonymous
administrator is a single-operator arrangement by definition. The refusal is
`manicule.app.bind.require_team_authentication`, called from `resolve_bind` and from `build_app`
for the reason each of the other refusals is repeated in both, and `doctor`'s `transport` check
reports it as failing without serving. It is not a `policy_problems` entry, for the same reason
the wide-bind rule is not: `manicule index` in a team installation opens no socket.

#### Sensitive sources take the way out away

Whoever can search a workspace reads everything in it that no reader group restricts
([`deployment.md` §1.2](deployment.md#12-who-can-read-what-is-indexed)), and with
`security.auth.mode = none` every caller is the operator, whom no grant restricts. A
connector type can register as **sensitive** (`ComponentRegistry.add(..., sensitive=True)`;
`gmail` and `mbox` do), because a mailbox is one person's and loopback reaches every other local
account and process. An installation with `security.auth.mode = none` is then refused wherever a
socket is made, **loopback included**, when any of these is true:

1. an enabled connector instance is of a sensitive type; or
2. the data directory holds any `documents` row, in any state (soft-deleted and purged rows
   count), whose source is a connector instance that a sensitive connector has synced, in any
   workspace of its SQLite database; or
3. the data directory holds any `documents` row, in any state, whose media type is
   `message/rfc822` or `application/vnd.ms-outlook`, whichever connector indexed it — the
   filesystem connector and `manicule index` are not sensitive types and cannot know what a
   directory holds, and a member of an archive is a row with its own media type
   ([`connectors/mbox.md`](connectors/mbox.md) §7). This is read from the rows, not marked as
   they are written, so it covers mail indexed before the rule existed; it takes effect when a
   server starts, so a server already serving unauthenticated when mail first appears keeps
   serving until it restarts.

`--no-authentication` is refused rather than allowed to waive it; the error says the flag does
not apply. The second condition is why the refusal outlives the configuration. The pipeline records
a mark on the source's `connectors` row (`sensitive_synced_at`) before the first sync writes
anything, and the mark is never cleared. Disabling the connector or deleting it from
configuration does not lift the refusal. Only deleting the source's documents outright does:
`manicule document delete-source SOURCE --yes` (§4, and §6.1). A database that cannot be read
also refuses when authentication is off; only "no database yet" and "a database from before the
mark existed" count as empty. With authentication on the data directory is not read for this.

The refusal is `manicule.app.bind.require_sensitive_source_authentication`, called from
`resolve_bind` and from `build_app` beside `require_team_authentication`, and `doctor`'s
`transport` check reports it as failing without serving. Write commands such as `connector sync`,
`index <path>` and `document delete` do not call it, but they run inside the serving process, so
reaching `document delete-source` takes a server running with authentication.

`workspace switch NAME --mode team` writes the mode beside the workspace in one edit of the
configuration file. The mode is installation configuration; what a workspace row records is the
mode a **writer** last opened it under, which is where `workspace list` reads the mode of every
workspace but the one being served.

### 6.1 MCP over a socket carries the read-only tools and one named write

The endpoint is `/mcp` on the same port, and a client is configured with the trailing slash:
`http://127.0.0.1:8765/mcp/`. A **path rather than a second port**, because one port is one bind
decision, one address in a plist, one firewall rule and one thing to remember; a second port
would need its own answer to every question §6 answers here, and the way that goes wrong is that
it gets a *different* answer.

**`--mcp-only` answers at that same address, directly**, which is a thing this had to be told
rather than a thing it did. The two ways of serving MCP go through different code — one is a
mount on the HTTP application, the other hands the server to the library — and left to the
library's default the second put the endpoint at `/mcp` and redirected `/mcp/` to it, the
opposite way round from the first. Both answered *something* at both addresses, so nothing
failed and a browser saw nothing; what paid for it was a client configured from this page,
sending a `POST` to `/mcp/` and getting a 307 it may not re-send a body for.
`manicule.mcp.serve.serve` now passes the path rather than accepting one, and
`tests/app/test_front_door.py` drives both ways of serving it with redirects switched off.

**Every mutating tool but one is absent from it.** Not refused — absent. `manicule.mcp.server` is
asked for the read-only surface, and it never calls `@mcp.tool` for a tool whose `readOnlyHint` is
not true, so there is no handler behind `document_delete`, `connector_sync`, `connector_reconcile`,
`connector_reconcile_resolve`, `config_set`,
`plugin_add`, `index_path`, `ask` or the eight mutating collection verbs (`collection_create`,
`collection_rename`, `collection_update`, `collection_rule_set`, `collection_rule_clear`,
`collection_delete`, `collection_add`, and `collection_remove`) on that server object. A call to
one is an unknown tool; the four read-only collection tools remain available.

`document_delete_source` (the command `document delete-source <source> --yes`) is not offered on
either MCP server, local or network, and has no HTTP route: it is a bulk, unrecoverable delete,
so it is a command a person types. Like `document delete` it runs in the serving process, so it is
refused with a message naming `manicule serve` when none is answering. It hard-deletes every
document row this workspace holds from the named source in every state: live, in the trash and
purged (a purged row stays in the index with its title until it is deleted this way). It is
scoped to the workspace in use, does not require the connector to still be configured, and prints
how many rows it removed. Without `--yes` it deletes nothing and says so.

**The exception is authoring, by name, in one frozenset.**
`manicule.mcp.server.NETWORK_AUTHORING` holds `document_create`, `document_remove` and
`document_move` and nothing else, and the surface a socket carries is asserted as a set
operation — the read-only set *plus* that constant — so another write tool cannot drift in behind
them. The three are one authority: each is addressed by an authoring collection and a slug, so
removing and moving reach only what creating could have written. `document_delete` is not among
them, because it takes any document's id and on a socket would be the ability to empty the
index of a mailbox as easily as of a memory corpus. The transport still decides the surface: run manicule
locally and you get the local one, run it on a network and you get the network one, with no new
mode and no flag.

**And the exception is not conditional on authentication.** `security.auth.mode` decides *who
may call* `document_create` — `manicule.mcp.server.require_network_member` enforces a member
floor — and never whether the socket carries it. `search` has a floor of its own for one
argument: asked to span workspaces, it asks `require_network_admin` for the admin floor
`GET /api/v1/search` asks for, since the mount's guard admits a viewer (§7). Those were briefly one question, and the answer
made the deployment authoring exists for impossible: manicule serving a memory corpus to
assistants on machines running no manicule of their own, which could search it and not write to
it. A read-only network surface makes that deployment pointless, which is the sentence this
section already used about the read-only surface generally.

**What that costs on an unauthenticated bind is worth stating plainly.** Without a credential
there is nothing to tell one caller from another, so `manicule.api.security.Principal` resolves
an anonymous caller to **admin** — right for the operator at a loopback socket, which is what
that mode assumed — and the member floor is cleared by everybody. On a bind widened with
`--no-authentication`, anything that can route to the port can therefore write into a corpus that
assistants read back as standing instructions, over the mount and over `POST /api/v1/documents`
alike. It is the same write through two doors, and the flag opens both or neither.

That risk is **accepted rather than mitigated**, by a person typing an argument no configuration
file can supply, on a network they are asserting they own. What manicule does about it is refuse
to let a file make that assertion, name the corpus in the startup banner at the moment it becomes
true, and report it from `manicule doctor` as a failing finding for as long as it holds.

The extra care is not proportional to the tool's size, and the reason is worth stating: a memory
corpus is read as *instructions*. Guidance recalled out of it is treated as standing direction by
whatever recalled it, so writing into one is the ability to place text in front of future
sessions. That is why the default is off, why the scope is a configured collection rather than any
collection the workspace holds, and why the authentication refusal is a startup failure rather
than a per-call check. The one escape hatch from that refusal does **not** remove the tool: it
takes an argument no file can supply, and what it produces is a socket that serves authoring to
whoever can reach it.

That is the same guarantee `tests/api/test_routes.py` keeps for the HTTP route table, kept the
same way and asserted in the same file: `ABSENT` names the operations with no route, and
`ABSENT_TOOLS` names the tools with no registration, each with the reason it is absent. Both
lists are held to being complete rather than merely true, so a tool added tomorrow lands in one
of the two or fails a test.

**The classification is the one already at the registrations** — the four hints of §4.1, decided
from behavior and checked against it by `tests/mcp/test_annotations.py`. There is no second
table of "tools a socket may carry": `NETWORK_AUTHORING` is not that table, because it names an
exception rather than a membership rule, it holds authoring's three tools, and the equality asserting the whole
surface is written out in `tests/api/test_routes.py` where both halves can be read together. There
is still no setting that grants an exception — a structural guarantee traded for a configuration
one is a guarantee that fails silently. The server also *says* so: the read-only surface's
instructions tell a client which write tools are not there, whether `document_create` is, and
where the rest are — so "I cannot do that" is available before a turn is spent discovering it.

**Nothing about a call outlives it.** The mount is stateless and answers with JSON rather than an
event stream, so there is no session identifier, no server-side session table, and no connection
a client can hold open. Two clients cannot see each other's state because there is no state to
see; what they share is the process — one `Runtime`, one pipeline, one session vault, one
schedule — which is right, because each of those is a fact about the process rather than about a
caller. `tests/api/test_both_surfaces.py` drives two clients at once over a real socket and
proves each is answered with what it asked for.

For the same reason **a browser's session cookie is not a credential here** (§9.2.1): a caller
presents its key on every call. An assistant running in a browser tab would otherwise inherit
whoever happens to be signed in there, which is ambient authority of exactly the kind this mount
has none of. `tests/api/test_signin.py` asserts the cookie that reads the API is refused on the
mount in the same breath.

**Every other write operation is reachable where a person is present**: at the command line, over
stdio, and over the control socket of `docs/deployment.md` §6.1. Widening that set is its own
decision with its own threat model, which is what authoring got and what the next candidate would
have to get.

### 6.2 Stopping it

Four things stop, in this order, because each step's work is what the next must not interrupt:

1. **the scheduler**, so no new sync starts — canceling a loop cancels the sync it was inside;
2. **the ingest stages** of whatever was running, which drain within `ingest.shutdown_grace_s`;
3. **the control socket**, which waits for the write commands already in flight;
4. **the MCP sessions and the HTTP server**, together and last, because one lifespan owns both.

A second interrupt stops waiting. Each step announces itself on stderr, because a stop can take
as long as the grace window plus whatever a proxied command is still doing — which is exactly
the interval in which somebody reaches for `kill -9` and gets the half-written index the grace
window exists to prevent.

**manicule handles the signal itself, and that is a change rather than a detail.** uvicorn
captures `SIGINT` and `SIGTERM` for the length of `serve()`, and on the way out it restores the
previous handler and re-raises — so the transport shuts down *first* and the three steps above
run afterwards, in whatever order is left. `manicule.api.serve.Server` overrides one method to
take the signals back. `tests/app/test_shutdown.py` asserts the order from outside a real
process that was sent a real `SIGTERM`; reverting that override turns it red.

### 6.3 What answers at `/`

The address the server prints is the address somebody opens, and it used to be a 404 — told by
the process they had just started, at the address it had just named. Everything is at a path:
the browser surface at `/ui`, the JSON API under `/api/v1`, MCP at `/mcp/`. Finding the front
door meant already knowing the layout, which is the one thing a front door exists to remove.

**On a whole server, `/` redirects to `/ui`.** A redirect rather than the dashboard served at
two paths, so what ends up in the address bar is somewhere real — bookmarkable, linkable,
reloadable. It is **307**, and temporary is the decision rather than a detail: a browser caches
a permanent redirect and goes on honoring it long after the server stopped sending one, with no
way to reach out and clear it. MCP moved onto this port in #143; `/` pointing at `/ui` is a
default, not a promise. The `Location` is relative, so it names this server's own path rather
than a value read out of the `Host` header, and the query string is carried across rather than
dropped.

**With no browser surface, `/` says so and names what is served.** `--no-web` and `--mcp-only`
each remove the thing a redirect would point at, and **redirecting to a surface an operator
switched off would be worse than the 404 it replaces** — it spends a second request to reach the
same answer, having first claimed the thing was somewhere. So each answers 200 with plain text:
what this process is serving, at absolute addresses built from the address the request arrived
on, and the flag that is suppressing the pages. `--mcp-only` is the one that matters most,
because its operator's next move is to paste an address into a client's configuration and the
bare address is not the one that works.

The wording is `manicule.app.frontdoor`, which is neither surface's, because `manicule.api.app`
builds a FastAPI application and `manicule.mcp.serve` may not load FastAPI at all — stdio is the
default transport and an editor spawning it pays for every import. `tests/app/test_front_door.py`
covers each of the three modes by name.

---

## 7. Tenancy

Everything is scoped to one workspace, and the scope is enforced twice by two mechanisms that
cannot fail the same way. The one exception — an administrator's search spanning named
workspaces — is enforced the same two ways, once per workspace, and is described at the end of
this section.

**In the store**, as a predicate: the handle carries the workspace and no method takes one
(`manicule.storage.scoped`). This is where isolation is enforced.

**At the surface**, as arithmetic: `document_id` is a digest of
`(workspace_id, source, source_id)`, so recomputing it from a document's own fields proves the
id was minted for this workspace (`manicule.app.tenancy`). It consults nothing and would still
fire if every `WHERE` clause in storage were deleted.

A foreign document is **refused whole**, never filtered out — a shortened list is a success
report for a partial answer. The refusal never quotes the offending title, URI or text: a leak
reported by quoting what leaked is still a leak.

`ask` performs the check **before the model is called**, so nothing from another tenant
reaches a provider. `tests/app/test_tenancy.py` asserts that through the answerer's own call
log rather than through the exception, because an implementation that refused after streaming
would raise exactly the same error having already sent the passages.

`tests/api/test_tenancy.py` does the same through the routes, against the same deliberately
broken stores — one that ignores its workspace filter *and* its limit, so the surface's own
identity check is what has to fire rather than a truncation catching a foreign row by accident.
Every case there has a control beside it: the same route against a correct store returns the
tenant's own document, because a surface that refused everything would satisfy the negatives
and be useless.

`tests/web/test_tenancy.py` does it a third time, through the pages and against the same broken
stores, asserting on the **rendered HTML** — because a page is where a leak would actually be
read, and a title that never reached a payload could still reach a heading or a link.

**A search spanning workspaces is the deliberate exception, and it widens nothing else.** It is
`search` with `workspaces` (§5), and three things hold it:

- **Who.** The service refuses it to any caller short of the admin role, which makes it a rule
  on every surface at once. The HTTP route, the network MCP tool and the search page also ask
  for the admin floor, through the service's own `crosses_workspaces` so the two cannot disagree
  about which requests span — which puts the refusal in each surface's ordinary 403 before a
  workspace is opened. Over stdio and at the command line the caller is the operator at this
  machine, who holds every authority the process has.
- **Where.** The admin role is a relationship with the serving workspace, not with the others.
  A caller who is a person — signed in, or presenting a key they minted — must hold an enabled
  membership of every other workspace named, or the search is refused before any is opened.
  The operator at this machine passes, and so does a key with no owner, which only that
  operator can mint and which is therefore their delegate.
- **How many.** `rag.cross_workspace_limit` bounds the workspaces one request may name (8 by
  default, 2 to 64), because each is its own scoped search.
- **Every hit, in its own workspace.** Each workspace is searched through its own scoped store,
  with the dense leg's join inside it, and each hit's identity is then checked by the arithmetic
  above against the workspace whose search returned it. A hit claimed by no workspace or by two
  is refused whole, exactly as a foreign document is on one workspace.
  `tests/app/test_cross_workspace.py` drives this against the same deliberately broken stores.

It is recorded once, in the serving workspace's query log — where it ran, by whoever ran it —
and audited as `search.cross_workspace` with the workspaces it spanned and its hit count, never
its text.

---

## 8. Two things the surfaces refuse to do

**manicule does not install plugins.** A plugin is imported into this process and runs with
everything it has (`CONTRIBUTING.md`). `plugin add` enables one that is already installed; for
one that is not, it reports the command that would install it and runs nothing. A tool an
assistant can call unattended must not be able to fetch and execute a package.

**manicule does not upgrade itself.** `upgrade` takes a backup — the part that is dangerous to
skip — into `<data_dir>-backups/pre-upgrade-<unix-seconds>`, names that path in its payload,
and reports the exact command. A failure part-way through an install leaves the installation
holding your index broken, and that is not a state to reach from a command that reads like a
version bump.

Both are design decisions rather than omissions, and both are stated in the output rather than
left to be discovered.

---

## 9. The HTTP API

`manicule.api`. Twelve route groups, `manicule start --transport http`, OpenAPI at
`/api/docs`. Every route parses a request, calls one service method, and renders the envelope
above — except the twelfth, which is the MCP endpoint of §6.1 and speaks its own protocol.

### 9.1 The groups

| Group | Routes |
|---|---|
| health | `GET /healthz`, `GET /readyz`, `GET /api/v1/health`, `GET /api/v1/stats`, `GET /api/v1/workspaces` |
| documents | `GET /api/v1/documents`, `POST /api/v1/documents`, `POST /api/v1/documents/remove`, `POST /api/v1/documents/move`, `GET /api/v1/documents/{id}`, `DELETE /api/v1/documents/{id}`, `GET /api/v1/documents/trash`, `POST /api/v1/documents/{id}/restore`, `POST /api/v1/documents/{id}/reindex`, `GET /api/v1/search` |
| chat | `POST /api/v1/chat`, `POST /api/v1/chat/stream`, `POST /api/v1/chat/research`, `POST /api/v1/chat/feedback` |
| conversations | `GET`/`POST /api/v1/conversations`, `GET /api/v1/conversations/{id}/messages`, `PATCH`/`DELETE /api/v1/conversations/{id}`, `POST`/`DELETE /api/v1/conversations/{id}/share`, `GET /shared/{token}` |
| collections | `GET`/`POST /api/v1/collections`, `PATCH`/`DELETE /api/v1/collections/{id}`, `POST /api/v1/collections/{id}/name`, `GET`/`PUT`/`DELETE /api/v1/collections/{id}/rule`, `GET /api/v1/collections/{id}/counts`, `GET /api/v1/collections/{id}/documents`, `POST`/`DELETE /api/v1/collections/{id}/documents/{docId}` |
| tags | `GET`/`POST /api/v1/tags`, `DELETE /api/v1/tags/{id}`, `POST`/`DELETE /api/v1/documents/{docId}/tags/{tagId}` |
| admin | `GET /api/v1/admin/stats`, `/reembed/{run_id}`, `/query-logs`, `/audit-logs`, `/alerts`, `POST /api/v1/admin/alerts/{id}/acknowledge`, `/search-quality`, `/plugins`, `/connectors`, `POST /api/v1/admin/connectors/{name}/sync`, `POST /api/v1/admin/connectors/{name}/reconcile` (body `{dry_run}`), `POST /api/v1/admin/connectors/{name}/reconcile/resolve` (body `{action: confirm\|discard}`) |
| plugins | `GET /api/v1/plugins`, `GET /api/v1/plugins/search`, `POST`/`DELETE /api/v1/plugins/{name}` |
| auth | `GET /auth/providers`, `GET /auth/session`, `GET /auth/login/{provider}`, `GET /auth/callback/{provider}`, `POST /auth/logout`, `POST /auth/key`, `POST /auth/password`, `GET`/`POST /api/v1/auth/keys`, `DELETE /api/v1/auth/keys/{nameOrId}`, `POST /api/v1/auth/password`, `GET`/`POST /api/v1/auth/users`, `PATCH /api/v1/auth/users/{user}`, `PUT /api/v1/auth/users/{user}/password`, `POST /api/v1/auth/users/{user}/sign-out` |
| workbench | `GET /api/v1/workbench?document_id=…` |
| websocket chat | `WS /api/v1/chat/ws` |
| mcp | `POST /mcp/` — the read-only tool surface of §6.1, plus `document_create`, `document_remove` and `document_move`. Authentication decides who may call those writes, not whether they are carried |

Plus the embeddable widget: `GET /widget/widget.js` and a static page at `GET /widget`, and the
browser surface at `/ui` — fifteen areas of server-rendered HTML over the same service, mounted on
the same application. It is not a twelfth route group: it publishes no operation of its own, and
[`web.md`](web.md) is its document.

`/healthz` and `/readyz` are the only routes that answer without an envelope, because they
answer a probe rather than a person. They also answer different questions: `/healthz` opens
nothing, `/readyz` asks the store whether the index is usable. Collapsing them gives you a
liveness probe that restarts a healthy process because a database file is briefly locked.

`/readyz` answers in bounded time however busy the process is. It runs one constant query (not a
count of the index), concurrent probes share it, and if the store has not replied in two seconds
the answer is the last one it gave, for up to two minutes after its last yes. A store that errors
is unready at once. `GET /api/v1/health` bounds each check the same way: one that outlasts twenty
seconds, or starts after the sixty-second budget is spent, is reported `unknown` ("not measured")
and the others still answer.

Both are unauthenticated, so both carry `{"status": …}` and nothing else — no counts, no
configuration and no reason for an unready answer. "412 documents, chunker structural" is a
corpus fingerprint, and so, more quietly, is the text of a database error. What "ready" *means*
is the service's decision (`ApplicationService.ready`), not the route's. It does not include
the background legacy snapshot migration, which runs after the process is serving and is reported
by `doctor`'s `legacy-snapshot-migration` check instead.

### 9.2 Identity

`security.auth.mode` decides. With `api_key`, a key is presented on **every** request as
`Authorization: Bearer <key>` or `X-API-Key: <key>` — never a query parameter, because a
credential in a URL is a credential in the access log, the browser history and every `Referer`
the page sends. On the websocket, where a browser cannot set headers, it travels in the
`Sec-WebSocket-Protocol` header as `manicule.api-key.<key>` and the server echoes the
subprotocol back.

With `oauth`, keys work exactly as above, and **a person at a browser signs in** through Google
or GitHub instead — §9.2.1. With `api_key` and a `security.auth.session_secret`, a person signs
in with a handle and password at `POST /auth/password`, or by presenting one of their own keys at
`POST /auth/key` (§9.2.1). Under either, a request
presenting no header credential is resolved from the browser's session cookie, if it carries one.
Under `api_key` with no `session_secret`, and under `none`, no cookie is a credential. A header always wins over a cookie, valid or not,
and the cookie is **never** honored beneath the MCP mount, which is stateless by design (§6.1):
an assistant running in a browser tab must not inherit whoever is signed in there.
`manicule.api.security.identify` is the one place that decision is made, for HTTP routes, pages
and the websocket alike. `GET /auth/session` reports `via` — `key` or `session` — and, for a
signed-in person, their user id, address and name.

Roles are a floor: `viewer` reads, `member` writes, `admin` administers. A route asks for the
least it needs — and one asks for more when an argument asks for more: `GET /api/v1/search` is a
viewer's until it is given workspaces other than its own, when it is an administrator's (§7).

**The key routes are the deliberate exception the other way.** `GET`/`POST /api/v1/auth/keys` and
`DELETE /api/v1/auth/keys/{nameOrId}` ask only for a viewer floor, because *who may mint, see or
revoke what key* is not a role question the route can answer on its own: it is decided by
`ApplicationService.api_key_create/list/revoke` against `manicule.app.caller.current()`. **A
person's key is theirs**, whatever their role: an administrator may mint any role and anyone else
no higher than their own, and either way the key is owned by its minter, so their membership
demotes or revokes it — a disabled administrator's keys go with them, and a key they mint
reaches no workspace they were never admitted to. **Only the operator at this machine mints an
unowned key** (`user_id` null), and so does an unowned admin key, acting as that operator's
delegate; a caller short of admin with no `user_id` may not mint at all. Listing and revoking follow the same split: an
admin or the local operator sees and may revoke every key in the workspace; anyone else sees and
may revoke only keys they own, and revoking somebody else's key by id fails exactly as an
unknown id would — the same non-disclosure `Keys.verify` already practices for a bad secret.

**Keys for a member.** `manicule auth create-key NAME --user HANDLE` and `POST /api/v1/auth/keys`
with `user` mint a key owned by that member rather than by the minter; an administrator or the
local operator may do so, and the key's role is still capped by the member's. A person is named
by user id, address, or — for a local person (§9.2.1) — handle. A key a person owns can sign a
browser in; an unowned key cannot, and keeps working for programs as it always has. A person with
a password has no need of one to sign in, and mints their own keys from the browser (§9.2.1).

A key additionally carries `allowed_ips` (CIDR ranges it may be presented from; empty means
anywhere) and `rate_limit` (its own requests-per-minute ceiling, replacing
`security.rate_limit.per_minute` — see §9.10). Both are validated by the service at mint time —
a malformed CIDR is refused by name, on the same `ip_network(..., strict=False)` rule
`security.transport.trusted_proxies` uses, and `rate_limit` must be at least 1. A key owned by a
person resolves only while that person's membership in this workspace exists and is not
disabled, and its *effective* role is `min(key's own role, owner's current membership role)` —
so demoting or removing the owner demotes or disables their keys without a second write to any
of them. `ApiKeySummary` reports `user_id`, `allowed_ips` and `rate_limit` alongside the fields
it always has; it never reports a secret.

**A refusal names the same operation a success would.** A refused request never reaches its
service call, so `op` comes from the matched route — and every route therefore carries an
explicit `name=` equal to the service method it calls. Without that it would be the handler's
Python function name (`list_documents` rather than `document_list`), and an access log of
refusals would be unjoinable to one of successes. `tests/api/test_contract.py` enumerates the
mounted routes and fails on a name that is not an operation.

With `security.auth.mode = none` there is no credential and the caller is treated as the
operator — which is tolerable because that configuration is refused twice on anything but
loopback (§6), and reachable off loopback only by a person typing `--no-authentication`. On
that bind the "operator" is anything that can route to the port — able to read the index and to
author into the configured source. That is the exposure the flag buys, named at startup and
reported by `manicule doctor` for as long as it holds. In team mode it is not available at all
(§6, "Team mode takes the way out away"), and neither is it for an installation holding a
sensitive source, on loopback or off it (§6, "Sensitive sources take the way out away").

#### 9.2.1 Signing in, and the browser session

The one description of how a person signs in; [`web.md` §5](web.md#5-what-a-browser-can-present-said-plainly)
points here rather than repeating it.

**Configuration.** The shape, as it would sit in the configuration file:

```toml
mode = "team"

[security.auth]
mode = "oauth"
session_secret = "…"          # at least 32 characters; see below

[[security.auth.providers]]
type = "google"
client_id = "…apps.googleusercontent.com"
client_secret = "…"
redirect_uri = "https://manicule.example.org/auth/callback/google"
allowed_domains = ["example.org"]
role = "member"
```

`session_secret` and every `client_secret` are credentials, and `manicule config set` refuses to
write one. Set them in the environment instead —
`MANICULE_SECURITY__AUTH__SESSION_SECRET`, and `MANICULE_SECURITY__AUTH__PROVIDERS` as a JSON list
of the provider tables above — or keep them in a configuration file only the account running
manicule can read.

`redirect_uri` is required and never derived from the request, because a `Host` header would
then choose where the provider sends the authorization code. It must be the callback registered
with the provider, and `https` unless it names a loopback host or
`security.transport.enforce_https` is off.

**The flow.** `GET /auth/login/{google|github}` generates a random `state` and a PKCE verifier,
puts both in the `manicule_signin` cookie, and redirects to the provider with the `state`, the
S256 challenge and the configured `redirect_uri`. The provider sends the browser back to
`GET /auth/callback/{provider}`, which requires the cookie, compares `state` in constant time,
deletes the cookie whatever happens next, exchanges the code with the verifier (authlib, over
`httpx`), and asks the provider who signed in — Google's OpenID userinfo (`sub`,
`email_verified`), or GitHub's numeric account `id` and the address `/user/emails` marks
primary, verified only if GitHub says so. The service then decides. Every outcome is an HTML
page: a refusal at the status the API would have used, or a short page that moves the browser
on. Neither carries a code, a token or a provider's error text.

**Admission**, decided by `ApplicationService.sign_in` on **every** sign-in rather than
remembered from the first — so removing an address stops that person at their next one:

- the provider must apply to this workspace: `workspace` unset, or naming the one being served;
- `allow_any_user = true` admits every account the provider authenticates; otherwise the address
  must be **verified** and either match an `allowed_emails` entry exactly, or have its part after
  the `@` equal an `allowed_domains` entry exactly — `team.example.org` is not `example.org`;
- a disabled membership is refused whatever the allowlist says.

A refusal says *not admitted*, *address not verified* or *disabled*, and never which allowlist
entry was consulted. The audit trail records `auth.login_refused` with the provider and that
category, and **not the address**: it belongs to somebody who is not a member. A first sign-in
creates the person (installation-wide, keyed by provider and account id — never by address) and
their membership in the provider's `role`; after that, the role is whatever an administrator
made it, and a sign-in never overwrites it.

**The two cookies.** Both are `itsdangerous` timed signatures keyed by
`security.auth.session_secret` (at least 32 characters), each with its own salt, so a forged or
over-age cookie is refused for the cost of a hash — before anything is looked up.

| | `manicule_session` | `manicule_signin` |
|---|---|---|
| Carries | a random 256-bit token; the database keeps only its SHA-256 | one sign-in's `state`, PKCE verifier and provider |
| `HttpOnly` | yes — page script cannot read it | yes |
| `SameSite` | `Strict` — attached to no request another site caused | `Lax` — the provider's return is a cross-site top-level `GET`, which `Strict` would withhold |
| `Path` | `/` | `/auth/callback` |
| `Max-Age` | `security.auth.session_max_age_s`, not extended by use | ten minutes |
| `Secure` | when `security.transport.enforce_https` | the same |

**Why the callback answers with a page.** The session cookie is `Strict`, and the callback is
the end of a redirect chain that began on the provider's site. A browser withholds a `Strict`
cookie from any further redirect in that chain, so redirecting from the callback would deliver
the person to the dashboard signed out. A page ends the chain; its
`<meta http-equiv="refresh">` — and an ordinary link, for a browser that ignores it — starts a
navigation on this origin, which carries the cookie. There is no script on it: the browser
surface's policy forbids inline script.

**Sessions are rows, so they are revocable one at a time.** The cookie names a row in
`auth_sessions`; nothing about the person is in it. A session is usable only while its row is
this workspace's, unrevoked and unexpired and its person's membership is enabled — all one
statement, with no branch that distinguishes an unknown token from a revoked one. The role is
read from the membership in that same statement, so a demotion takes effect on the next request.
A session minted for one workspace authenticates in no other. It ends when:

- the person signs out — `POST /auth/logout` revokes the row, so a copy of the cookie stops
  working at the same moment, and clears the cookie; a form post is sent on to `/ui/login`;
- an administrator signs them out everywhere, or disables them — a disable also revokes every
  key they minted and clears their password, in the same transaction;
- it expires, or `session_secret` changes — which signs every browser out at once, deliberately.

**Cross-site requests.** Two defenses, each holding without the other: `SameSite=Strict` keeps a
browser from attaching the cookie to a request another site caused, and §9.6.1's refusal of an
unsafe method from another origin runs before routing on every route — `POST /auth/logout`
included. CORS never allows credentials, so a listed origin such as the widget's presents a key
instead.

**What a role is, and is not.** Roles decide what a person may *do* — `viewer` reads, `member`
writes, `admin` administers people, keys and the installation — not which documents they may
see. **Reader groups** decide that: a source an administrator granted to groups is readable only
by their members, on every surface and for every role, administrators included
([`deployment.md` §1.2](deployment.md#12-who-can-read-what-is-indexed)). A source with no grant is
readable by every member of the workspace.

**Signing in without a provider (`api_key`).** A person can sign a browser in with a handle and
password, or with an API key they hold, without a provider. Both need the same two settings, and
both end in the same `manicule_session` cookie. The shape, as it would sit in the configuration file:

```toml
[security.auth]
mode = "api_key"
session_secret = "…"          # at least 32 characters; MANICULE_SECURITY__AUTH__SESSION_SECRET
```

*With an API key.* `POST /auth/key` takes the key in a JSON body (`{"key": "…"}`) or a form field `key`, never the
URL. On success it sets the same `manicule_session` cookie, with the same attributes, as the
OAuth callback: a browser form post is answered `303` to `/`, and a JSON caller gets the
envelope without the token. `/ui/login` shows the form, and `GET /auth/providers` reports
`key_login_path` and `password_login_path`. Both sign-ins need `auth.mode = api_key` **and** a `session_secret` of at least 32
characters. With no secret nothing breaks: sign-in is simply not offered, `doctor`'s `sign_in`
check stays `ok` and says how to enable it, and the cookie is not honored.

*A key session is bound to its key.* The `auth_sessions` row carries `key_id`, so the effective
role is the lesser of the key's role and the member's membership role; a revoked or expired key
ends the session at once; the key's `allowed_ips` are enforced on every session request; and a
disabled member's sessions end. A key with no owner cannot sign a browser in, and the refusal
names `auth add-user` and `auth create-key --user`. A wrong key at `/auth/key` is charged to the
same per-address failed-authentication bucket, and counts toward the same `brute_force` alert,
as a wrong header key (§9.10), then answers 429. As elsewhere, the cookie is never honored beneath
`/mcp`, and a header credential beats a cookie. The audit trail records `user.created`,
`auth.login` (provider `key`, with `key_id`) and `auth.login_refused` (provider `key`, reason
`key_not_usable` or `key_has_no_owner`).

**Signing in with a password.** `POST /auth/password` takes `handle` and `password` in a JSON
body or as form fields, never the URL, and sets the same cookie with the same attributes as the
key sign-in: a browser form post is answered `303` to `/`, and a JSON caller gets the envelope
without the token. `/ui/login` shows the form beside the one for a key. The session it starts
has no `key_id`, like an OAuth session, so the person has the full role their membership gives
them and is not bound to any key. A person may have a password, keys, or both; the two are
independent, and neither is needed for the other.

*Only a local person has a password here.* A person an identity provider vouches for signs in
through that provider, which holds their password; there is none for manicule to keep. A
password cannot be cleared on its own once set. Disabling the person clears it, in the same
transaction that revokes their sessions and keys, so enabling them again restores the membership
and not the password: an administrator sets a new one.

*The policy.* At least 12 characters and at most 256 bytes, and not only whitespace. The
password is normalized to Unicode NFKC, on set and on check alike, so one typed on the command
line and one typed into a browser compare equal whichever composed or decomposed form either
sent. Nothing is stripped: a space is a character a person may have chosen. There are no
composition rules; length is the property that predicts how long guessing takes.

*How it is stored.* Through scrypt (`hashlib.scrypt`, `n = 2^16`, `r = 8`, `p = 1`, a random
16-byte salt), so a copy of the database costs an attacker real memory and time for every guess,
and manicule takes on no dependency to do it. The stored string is
`scrypt$n$r$p$salt$hash`, and it names its own cost: a check reads `n`, `r` and `p` from the
string rather than from today's constants, so the cost can be raised later without locking
anyone out. Hashing runs off the event loop, behind a semaphore of two, because each attempt in
flight holds tens of megabytes. The hash lives in `users.password_hash` (`docs/storage.md`
§4.8) and is in no result: a person is reported with `has_password`, whether and nothing more.

*Where a password may travel.* In a request body, and nowhere else. One hand-written parser
reads every body that carries a secret (`presented_fields`), bounded at 4096 bytes, because a
pydantic model would answer a rejected request with `422` and echo the input back, and the input
is a password. It is not a query parameter, so it is in no access log. It is not a parameter of
any MCP tool, and it is not a command-line argument: `auth add-user --password` and
`auth set-password USER` prompt without echo (once to enter, once to confirm), or read one line
from a pipe.

*One refusal.* An unknown handle, a person an identity provider vouches for, a person with no
password, a disabled person and a wrong password are refused with one sentence, status `403` and
reason `bad_credentials`. The work is the same for each: when there is no hash to check, the
password is checked against a decoy hash of the same cost, so neither the words nor the time say
which it was. A failure is charged to the same per-address failed-authentication bucket as a
wrong key, and counts toward the same `brute_force` alert (§9.10, §9.11). The audit trail
records `auth.login` (provider `password`, with `session_id`) and `auth.login_refused`
(provider `password`, reason `bad_credentials`; never the handle that was tried, which may belong
to nobody).

*An address that has failed too often is refused before the password is checked.* This is a
deliberate difference from a key. A key is 256 random bits, so refusing a correct one buys no
protection and costs a shared address its access; a password is chosen by a person and can be
guessed, so an address that has spent its allowance of failures would otherwise keep guessing at
the speed the hash allows, with every correct guess still succeeding. The sign-in is refused
with `429` and `Retry-After` until the bucket refills, whatever was typed. The token is spent
*before* the password is hashed and given back when it was right, so a burst of concurrent guesses
cannot all pass a budget none of them has yet spent. The cost is that
people behind one address share a budget for typing passwords wrongly. Keys are unaffected (§9.10).
There is no lockout of the person. It would let anyone who knows a handle lock that person out,
so the only thing counted is the address. The risk that remains is guessing spread across many
addresses, which is bounded only by the cost of scrypt and by the buckets being per process.

*Your own password.* Any signed-in person, whatever their role, creates, lists and revokes only
their own keys (the rules of §9.2) and changes only their own password. `POST /api/v1/auth/password`
takes `current_password` and `new_password`. It needs the current password, so a browser left
open or a stolen cookie cannot set a new one, and it must come from a browser session that a
password could have started: not a presented API key, because a leaked key must not be able to
take the account over, and not a session that a key started. A wrong current password is charged
and refused exactly as a wrong sign-in is. On success every other session the person holds ends,
and the response carries a fresh `manicule_session` cookie in place of the one in use. The audit
trail records `user.password_changed`.

*Recovery.* Manicule sends no mail, so there is no reset link. A forgotten password is replaced
by an administrator: `manicule auth set-password USER`, `PUT /api/v1/auth/users/{user}/password`
(body `{"password": "…"}`), or Set password on `/ui/users`. That ends every session the person
holds, in every workspace (the password is the person's across the installation), and leaves their
keys alone, and the audit trail records `user.password_set`. The
administrator hands the new password over and the person changes it. Nothing forces them to.

**Decisions that need review.** Each is a choice made so the feature could ship, and each is
open to being made the other way:

1. *No forced change after an administrator sets a password.* The person is expected to change
   it, and nothing enforces that.
2. *No emailed reset.* Manicule sends no mail, so recovery is always an administrator.
3. *No per-person lockout.* The address is rate-limited instead, for the reason given above.
4. *No password for identity-provider people.* Their provider holds it.
5. *Passwords cannot be cleared on their own.* Disable the person instead, which clears the
   password along with their sessions and keys. Enabling them again restores the membership and
   not the password, so an administrator must set a new one before they can sign in with one.
6. *Existing hashes are not re-hashed on sign-in when the cost is raised.* Re-hashing would end
   the person's other sessions, so a hash keeps the cost it was made with until the password is
   next set.

*Local people.* `manicule auth add-user HANDLE [--role] [--password]` and `POST /api/v1/auth/users`
(admin; body `{handle, role, password}`, with `role` and `password` optional; the Add a person
form on `/ui/users`) create a person with provider
`local`, subject the lower-case handle, no email, a membership, and either a password or a first
key named `<handle>-key` whose secret is shown once. A handle is lower-case letters, digits, `.`,
`_` and `-` (at most 64, starting with a letter or digit); a duplicate is refused (409), and a handle is unique across the installation: a person is one
account with one password, so another workspace cannot create the same one. More
keys come from `auth create-key NAME --user HANDLE`. Given a password, a person has no key
made for them and mints their own after signing in; given none, they have the key and no
password until an administrator sets one. **Not built:** deleting a person
(a disable already revokes their sessions and keys and clears their password, and audit rows refer to them); a generic
OIDC provider. Existing unowned operator keys are untouched; to give one a browser identity,
mint a personal key with `auth create-key NAME --user HANDLE` and revoke the old one.

**The first administrator.** Under `api_key`: `manicule auth add-user NAME --role admin
--password`, which runs as the operator at the machine and prompts for the password they will
sign in with; or without `--password`, hand over the key it prints. Under `oauth`, either give one provider `role = "admin"` with an allowlist that
names only that person, sign in, and then narrow the provider back to `member`; or let people
sign in as members and promote one from the command line, which runs as the operator at the
machine: `manicule auth set-role <user-id-or-address> admin`. A workspace that has an enabled
administrator always keeps one — the last one cannot be demoted or disabled, on any surface,
the command line included, because promoting somebody first is always possible. Nobody can
disable themselves.

**Refused at serve time, reported by `doctor`.** Under `oauth`, `build_app` refuses to serve —
and `doctor`'s `sign_in` check reports as failing — a missing or short `session_secret`, no
provider that applies to the served workspace, two applicable providers of one type, a
`redirect_uri` that does not end with `/auth/callback/<type>` or is plain `http` on a
non-loopback host while `enforce_https` is on, and a provider that admits nobody. None of these
is a `policy_problems` entry: none of them stops a command that serves nothing.

Under `api_key`, `doctor`'s `sign_in` check is `ok` either way and reports the facts
`key_sign_in` and `password_sign_in`, which are both true under one condition: `auth.mode =
api_key` and a `session_secret` of at least 32 characters. Neither is offered without it, and the
check's detail says which setting is missing.

**People over HTTP**, all admin except the first two: `POST /auth/password` signs a browser in
(`sign_in_with_password`, no credential needed, §9.2.1) and `POST /api/v1/auth/password` changes
the caller's own password (`password_change`, viewer floor, any signed-in person).
`POST /api/v1/auth/users` creates a local person (`user_create`; body `handle`, optional `role`
and `password`) and, when no password is given, their first key, secret shown once;
`GET /api/v1/auth/users` lists members with their role, standing, whether they have a password (`has_password`) and live session count;
`PATCH /api/v1/auth/users/{user}` takes `role` and/or `disabled`;
`PUT /api/v1/auth/users/{user}/password` sets a local person's password and ends their sessions
(`user_set_password`); `POST /api/v1/auth/users/{user}/sign-out` ends every session the member
holds.
`{user}` is a user id, a handle (local people), or an address that names exactly one member of
this workspace — two accounts at two providers can share one, and then the id is required.

### 9.3 Whose address a request has

`X-Forwarded-For` is a header, and clients set headers. Read without qualification it turns
every IP-based decision into a value the caller chose, silently.

So: **a forwarding header is believed only from a peer inside
`security.transport.trusted_proxies`, and that list is empty by default.** With no proxies
configured the header is not read at all — the socket peer is the answer, and a socket peer is
not something a caller can set. When a proxy *is* trusted, the client is the **right-most**
entry that is not itself a trusted proxy, because a caller controls the left-hand end of the
header: everything it fabricates is prepended, and what the real proxy appended is at the
right. An entry that does not parse as an address is skipped rather than passed along.

A malformed CIDR in `trusted_proxies` is refused at startup. It would otherwise fail closed and
silently, with the operator believing a policy is in force that is not.

### 9.4 Cross-origin, framing and the widget

The widget runs inside somebody else's page, which is the only part of manicule that is
deliberately cross-origin.

- **CORS is explicit or absent.** With no `security.transport.allowed_origins` the middleware
  is not installed, which means same-origin. Configuration refuses `*` outright: a wildcard
  over a document index means any page a user visits can read it.
- **Credentials are never permitted cross-origin.** A key is presented per request, and the one
  cookie that is a credential — a signed-in browser's session — is `SameSite=Strict` and for this
  origin's own pages. `allow-credentials` stays off, because it is the ingredient a CSRF needs.
- **Framing is refused unless somebody named the frames.** Every response carries
  `frame-ancestors`, naming `security.transport.widget_allowed_domains` and `'none'` when that
  is empty.
- **The widget builds DOM, never markup.** Every piece of answer text and every citation label
  reaches the page through `textContent`. An answer is model output over indexed documents;
  treating it as markup would make any document in the corpus a script into every embedding
  page. The served script is a module-level constant with no request value in it.
- **A widget key is as public as the page it is on.** manicule does not pretend otherwise: mint
  a dedicated key, give it the least role that works, and revoke it on its own.

The application-wide policy is `default-src 'none'`, which is right for JSON and for the script
and **wrong for the one page that loads the script** — a browser applies it to the document and
refuses the `<script src>`. So `GET /widget` states its own, narrower policy: `script-src
'self'`, `connect-src 'self'`, inline styles for the shadow root, and still `frame-ancestors
'none'`. Nothing else on the surface is loosened.

### 9.5 Streaming

`POST /api/v1/chat/stream` emits `delta`, `citation`, `drop` and one `final` event. The `final`
frame is the **identical envelope** `POST /api/v1/chat` would have returned, because the service
builds the settled payload once and both paths carry it. A client that reads only that frame
has made the non-streaming call.

Every frame is `json.dumps` of a model dump. An SSE event ends at a blank line, so answer text
containing one would terminate a frame early on a hand-built `data:` line — a frame-injection
primitive built out of a model writing a paragraph break.

The websocket carries the same sequence, wrapped as `{"event": …, "data": …}`, over a
connection that answers several questions.

### 9.6 What the HTTP surface will not do

Seven operations exist on the command line and have **no route**. This surface is the one an
unattended caller reaches, so each of them is absent rather than merely guarded:

| Absent | Why |
|---|---|
| `document delete --hard` | Unrecoverable. The route soft-deletes, and `POST /documents/{id}/restore` undoes it |
| `document delete-source` | Permanently removes every document of a source, trashed and purged ones included, with no restore. It has no MCP tool either |
| `reset-index` | Resets derived search state while retaining durable source and history roots |
| `backup` / `restore` | One writes wherever the caller names; the other overwrites the live data directory |
| `import` / `export` | The same, over a corpus archive |
| `upgrade` | Fetching and executing code |
| plugin *install* | The same. `POST /plugins/{name}` enables one already installed |
| document *upload* | An ingest path with no filesystem permission check and no path the operator chose |
| creating a connector | A connector holds credentials and reaches a remote system. Sources are declared in configuration, where the whole set is reviewable in one place |
| a benchmark endpoint | A benchmark on request is one HTTP call away from an unusable installation |
| `config get` / `config set` | Reading and writing configuration over the network is how an installation gets repointed at a different data directory |
| `reembed plan/start/execute/abandon/cleanup` | A full-corpus snapshot or accelerator/disk migration is an unbounded local operator action; only aggregate status is remotely readable |

`tests/api/test_routes.py` asserts each absence by name. An absence with no test is an absence
that comes back.

The browser surface adds **no operation**, so it inherits all of it — and
`tests/web/test_boundaries.py` asserts the same absences again under `/ui`, because an absence
protected by a test that only knows about `/api` is an absence a second package can undo. Two of
these were asked for by [#12](https://github.com/mgd43b/manicule/issues/12)'s checklist and are
deliberately not built; [`web.md` §6](web.md#6-what-this-surface-will-not-do) says why.

### 9.6.1 Cross-site writes

An unsafe method a browser says came from another origin is refused unless that origin is in
`security.transport.allowed_origins`. `manicule.api.origins` decides it, checked in middleware
before routing.

The threat needs a browser holding *ambient* authority, which is the posture manicule ships as:
loopback with `security.auth.mode = none` (refused once the installation holds a sensitive source,
§6), where there is no credential and the caller is whoever can reach the port. A signed-in browser's session cookie is the other case (§9.2.1). CORS hides the **response** to a cross-origin request and does not stop a
"simple" one being sent, so a form `POST` from a page the operator merely visited would take
effect. `Sec-Fetch-Site` is the primary signal because page script cannot set it; `Origin`
compared against `Host` is the fallback. A request with neither header — every non-browser
client — is unaffected.

**The websocket gets the same check, at the handshake**, because middleware never sees a
websocket scope — and it is the more serious case: a browser applies no cross-origin policy to a
`WebSocket` at all, so the page reads every frame rather than only causing an effect it cannot
see. It is refused before `accept` and before the credential is read.

### 9.7 Request and tool completion logs

The transport logs one completion record per HTTP request and one per MCP tool call. These are
local operator diagnostics, emitted as JSON Lines to stderr and to a persistent file through the
`manicule.requests` logger. They are enabled by default for a local process; set
`[logging] requests = false` or `MANICULE_LOGGING__REQUESTS=false` and restart the process to
disable them. Configuration is read at transport startup, so changing it does not alter an
already running server.

The default file is `<data_dir>/logs/requests.jsonl` (for the default data directory, see
[`deployment.md` §1](deployment.md#1-what-the-data-directory-contains)). It is opened in append mode and
survives restarts. Rotation uses a 10 MiB `max_bytes` limit and keeps five backups as
`requests.jsonl.1` through `.5`; the limit is approximate because one record may itself exceed
the remaining space. The directory is created `0700` when new, and the log files are `0600`,
including when an existing file is reopened. A pre-existing custom directory is not chmodded.
An unwritable file or parent at startup is a configuration error with a corrective hint.

The file and rotation settings can be changed alongside the switch:

```toml
[logging]
requests = true
file = "logs/requests.jsonl"       # relative to data_dir; absolute paths are accepted
max_bytes = 10485760                # 10 MiB
backup_count = 5
```

The corresponding environment names are `MANICULE_LOGGING__REQUESTS`,
`MANICULE_LOGGING__FILE`, `MANICULE_LOGGING__MAX_BYTES`, and
`MANICULE_LOGGING__BACKUP_COUNT`. A `~` in `logging.file` is expanded. To follow the default
file across rotations, use `tail -F ~/.local/share/manicule/logs/requests.jsonl` in a standard
local installation. Independent server processes should use different log files: rotation is
owned by the one process serving a data directory.

Every record has these fields:

| Field | Meaning |
|---|---|
| `event` | Always `request` |
| `timestamp` | UTC ISO 8601 timestamp emitted for the record |
| `surface` | `http` or `mcp` |
| `operation` | Registered route or tool name; `unmatched` for an HTTP request that did not match a route or was refused before routing, `unknown` for an unknown MCP tool |
| `outcome` | `ok`, `error`, `canceled`, or `incomplete` |
| `duration_ms` | Elapsed completion time |

HTTP records also carry the normalized method and response status. Standard methods retain their
usual uppercase spelling (`GET`, `POST`, `PUT`, `PATCH`, `DELETE`, `HEAD`, `CONNECT`, `OPTIONS`, `TRACE`);
any other method is `OTHER`. The ASGI logger observes the complete response stream, so its
duration includes the stream lifetime rather than stopping when response headers are sent.
An HTTP status of 400 or above, or an exception, produces `error`; cancellation produces
`canceled`. A response that returns without finishing its body is `incomplete`. A cancellation
before headers has a null status; an exception before headers is recorded as 500.

MCP records describe tool calls, including calls made through stdio, the combined HTTP/MCP
surface at `/mcp/`, and `--mcp-only`. The MCP transport can return HTTP 200 while the envelope
contains `ok: false`; that is an `error` outcome in the MCP record. An HTTP access record and an
MCP tool record can therefore both be correct for one `/mcp/` exchange: they answer transport
and application questions respectively. Protocol discovery does not produce a tool record,
though its HTTP exchange still produces an access record. Websocket handshakes and messages
are outside both logs. Stdio records go to stderr, keeping stdout reserved for MCP messages.

These records intentionally contain no raw path, query string, header, request body, result,
exception text, identity, or peer address. The built-in Uvicorn access logger remains disabled,
including in MCP-only mode, because its path logging could expose bearer share tokens. Existing
`query_logs` and `audit_logs` telemetry is unchanged, and these local records are not exported to
an external sink.

An application embedding manicule can configure its own handler on `manicule.requests` before
transport startup; in that case manicule leaves the existing handlers alone and does not add its
default file or stderr sinks. Constructing the ASGI app or MCP server alone does not install a
handler.

### 9.8 Telemetry, and what a failed write costs

`search` and `ask` record a row in `query_logs`, and that recording is the **service's** rather
than a surface's: telemetry written only by whichever surface remembered to write it describes
that surface's traffic instead of the installation's.

The two writes this surface makes are treated **differently on purpose**:

- **A failed query-log write does not fail the query.** Retrieval is a read; recording it is a
  write, and on SQLite a write can lose to a lock. Letting it propagate would make a search that
  worked yesterday return 500 today because an observability insert could not get the writer. It
  is logged at warning — without the query text, which is user content — rather than swallowed.
- **A failed audit write fails the operation it was auditing.** A trail with holes in it is
  worse than none, because the holes are invisible and the operation reported success.

**Every row names who did it and from where.** `identify`, the MCP mount guard and the
websocket handshake each resolve a principal and then run the rest of the request inside
`with acting_as(principal.caller):` — the one context manager `manicule.app.caller` provides —
so `_audit` reads the acting caller's key id (or signed-in person, or `"anonymous"`) and address
off `manicule.app.caller.current()` rather than recording neither. Nothing that reaches the
service outside those three entry points calls it: the command line and stdio MCP never call
`acting_as` at all, so `current()`'s own default — the local operator — is what a row from
either of those records, as `"local"` with no address.

Audited events now cover, beyond key minting and share links: `auth.failed` (a presented
credential that did not authenticate — the header it arrived in, `bearer` or `x-api-key`, and
never its value), `config.changed` (the dotted key only, never the value — a value can be a
credential even when the name is not one `secret_setting` recognizes), `workspace.switched`,
`collection.created`/`collection.deleted`, `plugin.added`/`plugin.removed`,
`document.accessed` (see §9.11 — the same instrumentation point as `export_volume`),
`security.alert` and `security.alert_acknowledged`. `api_key.created` now carries the owner,
`allowed_ips` and `rate_limit` alongside the id, name and role it always has.

### 9.9 Search quality

`GET /api/v1/admin/search-quality` **reports**; it does not measure. `manicule.evaluation` is
the only thing in this project that decides whether one retrieval configuration beats another,
and it refuses to report at all for a system it cannot distinguish from guessing. The route
reads that harness's own store and renders its own report.

`available: false` means nobody has judged any pairs — which is the truth, and is not a score
of zero. `is_evidence: false` means the query set behind the numbers is an **example** one, and
the harness's caveat travels with it. See [`evaluation.md`](evaluation.md).

### 9.10 Rate limiting and 429s

`security.rate_limit` (`manicule.app.throttle`) is an in-process token bucket in front of every
network surface — HTTP, the MCP mount, and the websocket handshake. Two buckets, both bounded to
`max_tracked` distinct entries with the least-recently-touched evicted first:

- **A caller bucket**, keyed `key:<id>` for a presented API key, `user:<id>` for a signed-in
  person with no key, else `addr:<address>`. Refilled at `per_minute` tokens per minute, holding
  at most `burst` at once. A key's own `rate_limit` (§9.2) replaces **both** numbers for that
  key's bucket alone — capacity equal to the rate, so a key capped at, say, 5 requests per minute
  cannot still burst up to the installation's default just because its bucket happened to be
  full from disuse.
- **A failed-authentication bucket per address**, refilled at `failed_auth_per_minute` — its own
  rate is also its capacity, for the same reason. It is charged by a header credential that did
  not work, by a wrong key posted to `POST /auth/key`, and by a wrong password posted to
  `POST /auth/password` or `POST /api/v1/auth/password` (never by a request with no credential, never by one that succeeded, never by a stale
  session cookie, and never under `auth.mode = 'none'`, where nothing is checked), and once it is
  spent such requests are refused with 429. **A working key or session from the same address is
  never refused by it.** Behind a proxy nobody configured as trusted, or one office's NAT, every caller
  shares an address, and a bucket that refused correct keys would let one client with a stale key
  lock every member out — for nothing, since a key is 256 bits and a session cookie is signed.
  What it bounds is how fast an address may keep guessing; a failure past the budget is not
  audited as `auth.failed`, so a guesser at full speed does not write the trail at full speed.
  **A password is the one credential this reverses for.** A key is 256 random bits and a password
  is chosen by a person, so guessing one is possible and a correct guess must not be free. A
  sign-in by password is therefore charged up front and refunded when the password is right, and
  refused with 429 and `Retry-After` while the address has spent its allowance, before the
  password is checked at all. The price is that people behind one shared address also share the budget for typing
  passwords wrongly; a key from that address still works. There is no lockout of the person,
  because that would let anyone who knows a handle lock that person out (§9.2.1).

`identify` runs both checks ahead of routing, so a request bound for the MCP mount is metered by
the identical bucket an ordinary route would spend — the mount's own guard does not charge a
second time, which would meter it more strictly than everything else for no reason anyone
configured. The websocket has no `identify` to run inside (an HTTP middleware never sees a
websocket scope), so its handshake repeats both checks itself, once, before `accept`; the charge
covers the whole connection rather than each message on it, because metering every message at
the same per-minute rate an HTTP client spends one request at a time would let one long-lived
socket ask far more of the corpus than an HTTP caller ever could for the same charge.

`/healthz` and `/readyz` are exempt from both buckets: a process supervisor polls them on a fixed
schedule that has nothing to do with load, and the point of a liveness probe is that it cannot be
made to fail by load.

A refusal is `RateLimitedError`, mapped to **429** with a `Retry-After` header (whole seconds,
rounded up) — the ordinary envelope over HTTP and the MCP mount, and the browser surface's HTML
refusal page for a `/ui` request. `security.rate_limit.enabled = false` turns both buckets off;
every method then reports every request admitted.

### 9.11 Security alerts

`security.alerts` (`manicule.app.alerts`) detects four patterns over sliding windows of
`window_s` seconds, each firing at most once per window per subject:

| Kind | Trigger | Subject |
|---|---|---|
| `brute_force` | `failed_auth_threshold` failed authentications from one address, wrong passwords at `POST /auth/password` and `POST /api/v1/auth/password` included | the address |
| `key_abuse` | `key_address_threshold` distinct addresses presenting one key, **or** `failed_auth_threshold` rate-limit refusals of one key | the key id |
| `export_volume` | `export_document_threshold` distinct documents whose content one caller reads | the actor |

"Content" means `document_get` with `chunks=true` and `document_resolve` with `content=true` —
the two operations that hand back a document's stored text or bytes rather than a title, a
status, or a ranked passage. Search hits are deliberately not counted: a search result is a short
passage ranked for relevance, which is the corpus's core function rather than an export, and
counting it here would flag ordinary use and scale with how often somebody searches rather than
with how much of the corpus they have read. The local operator is not monitored for export
volume — they already hold every authority the command line gives them, including `export`, so
there is no boundary here for an alert to be evidence of crossing — but `document.accessed` is
still audited for every caller, local included (§9.8).

An alert is persisted to the workspace's `security_alerts` (`docs/storage.md`), logged at
`WARNING` with no document text or credential, and audited as `security.alert` — all three
**independently of `security.audit.enabled`**: the row and the log are the alert, and only the
extra `audit_logs` entry follows that switch. `GET /api/v1/admin/alerts` lists them
(`?unacknowledged_only=true` to filter), `POST /api/v1/admin/alerts/{id}/acknowledge` clears one
and audits `security.alert_acknowledged` naming who. `manicule doctor` reports a `degraded`
`security_alerts` check while any are unacknowledged, naming the count and
`manicule auth alerts` / `manicule auth ack-alert <id>`. `security.alerts.enabled = false` turns
detection off; nothing is persisted or logged. Not exposed over MCP.

---

## 10. Export and import

`export` writes **retained source bytes and document metadata**. No chunks and no vectors:
`ArchiveManifest` has nowhere to put them. `import` feeds the archive through the ordinary
ingest pipeline, so the importing installation derives chunks and vectors with **its own**
fingerprints.

Copying chunks between machines would move an index built by another chunker and another
embedder into a store whose fingerprints say otherwise — the silent mismatch that
`EmbedFingerprint` and `ChunkFingerprint` exist to prevent. The archive version is checked
before a single byte is read, and a newer one is refused rather than parsed optimistically.

For a byte-identical copy of an installation, use `backup` and `restore`. They are different
operations answering different questions.
