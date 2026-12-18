# Deployment

What running manicule puts on disk, who can read it, how to copy it safely, and what a network
bind will cost you when there is something to bind. Written for the person who has to answer
"where did the documents go and who else can see them" — not for the person choosing a color
scheme.

Two facts decide most of this document, and both are consequences of decisions taken
elsewhere:

- **The data directory is the corpus**, not a derived index of it (§1).
- **The index holds everything the sync account can see**, and the source's own restrictions
  do not travel with it. Inside a workspace, an administrator can restrict a source to reader
  groups; anything else one user can search, every user can search (§1.2).

---

## 1. What the data directory contains

`<data_dir>` defaults to `$XDG_DATA_HOME/manicule` — `~/.local/share/manicule` on a machine
with no `XDG_DATA_HOME` set — and is overridden by `data_dir` in the config file or
`MANICULE_DATA_DIR` in the environment. Inside it:

| | |
|---|---|
| `manicule.db` | SQLite: documents, chunks, versions, workspaces, API key digests, conversations |
| `vectors/` | The LanceDB table the dense leg searches — under the default, `storage.vector_db = "lancedb"` |
| `blobs/sha256/…` | **The retained original bytes of every ingested document** |
| `logs/requests.jsonl` | Content-free HTTP and MCP completion records, with `.1` through `.5` rotated backups |

That blob row is the one to read twice.

The second row is conditional on that default. Set `storage.vector_db = "qdrant"` and the dense
index moves off this filesystem entirely, onto the server named by `storage.vector_db_url` —
no vector index data lives under `<data_dir>` any more — `prepare_data_dir` still creates an
empty `vectors/`, for the reason §2 gives — and a copy of this directory is a copy of the
authority and the retained bytes only. §6.5 says what running that way changes.

The request log is persistent local diagnostics, not corpus content. Its default path is
`<data_dir>/logs/requests.jsonl`; configuration, rotation and the fields it excludes are in
[`surfaces.md` §9.7](surfaces.md#97-request-and-tool-completion-logs). The file is appended
across restarts and retains five rotated files. In the Compose deployment, the existing named
`manicule-data:/data` volume preserves the log and its rotations along with the rest of the
data directory. To follow it without starting manicule, run:

```bash
docker compose run --rm --entrypoint tail manicule -F /data/logs/requests.jsonl
```

The command mounts the same volume and only reads it, so it can run beside a server or another
Compose command. The container also keeps the stderr copy, which is available through
`docker logs` when a long-running container is used. A host bind mount in place of the named
volume must be writable by uid/gid `10001` (the image's `manicule` account); its directory and
the files created below it retain the private permissions described in §2.

### 1.1 It is a complete, verbatim copy of everything indexed

`docs/storage.md` §7 makes `original_ref` point at the source bytes as they were fetched, so
that fixing a parser bug means re-parsing rather than re-crawling. The consequence is
immediate and is stated here rather than left to be discovered: **every PDF, every attachment,
every wiki page body is in `<data_dir>/blobs`, byte-identical to the original.** Before
retention the directory held extracted text and vectors, and reconstructing the sources from
it would have been lossy and partial. It is not that any more.

So the directory is not "an index that can be rebuilt". It is a second copy of the corpus, and
it should be given whatever the corpus itself is given — the same disk encryption, the same
backup handling, the same answer to "may this leave the building".

Two exceptions, both narrow and both recorded rather than silent. A document above 256 MiB is
not retained — `manicule.storage.blobs.MAX_ORIGINAL_BYTES`, a constant rather than a setting —
and its `original_ref` is `NULL` with `original_omitted_reason` saying why. And
`storage.retain_source_bytes = false` changes the installation default, at the cost of making
every re-parse a re-fetch. A connector may set `retain_source_bytes = true` or `false` beside
`enabled`; omitting it inherits the storage default. This is useful when remote sites need an
offline copy but a durable local Git checkout should remain the only copy of its own bytes.

### 1.2 Who can read what is indexed

Content is fetched as whatever account the connector is configured with, so the index holds
everything **that** account can see. `docs/connectors/confluence.md` §9 says this for
Confluence and it is a property of the whole system: source-side restrictions do not travel
with the content, and they do not travel with the retained bytes either.

The operational form of that: **the sync account is the blast radius.** Point a connector at
an account with access to exactly what the index is meant to hold. An admin token indexes
everything an admin can see, into a directory that is a verbatim copy, on a machine whose file
permissions are now the only access control left.

**A role does not change this.** A role decides what a person may *do* — read, write,
administer — and not which documents they may see
([`surfaces.md` §9.2.1](surfaces.md#921-signing-in-and-the-browser-session)).

**Reader groups do.** An administrator can restrict a source of a workspace to the members of
one or more reader groups, and from the next query on, a document of that source is readable
only by them:

```bash
manicule readers create finance
manicule readers add finance alice bob          # members of this workspace, by handle or id
manicule readers grant ledger finance           # the source, as documents name it
manicule readers list                            # groups, members, and every granted source
manicule readers revoke ledger finance          # its last grant revoked, everyone reads it again
```

What that does, precisely:

- **A source with no grant is readable by every reader of the workspace**, which is every
  source of an installation that granted nothing; such an installation reads exactly as it did
  before reader groups existed. A source with any grant is readable only by a member of a group
  it is granted to.
- **The operator at this machine is not restricted**: the command line, stdio MCP and a served
  process with `security.auth.mode = none` act with the authority of whoever started the process.
  Every network caller is, **administrators included** — an administrator who needs to read a
  restricted source joins a group granted it, and with `security.audit.enabled` on, that change
  is in the audit trail. A key nobody owns has no
  person to put in a group, so it reads only sources with no grant; mint keys for a person
  (`manicule auth create-key --user HANDLE`) when a program needs to read a restricted source.
- **It is enforced where the workspace is**: by the store when it hydrates retrieved chunk ids
  into documents and when it runs the lexical leg's statement, and again on the way out of the
  service, by a check that reads only the gates each document came back carrying. Never in the
  vector store, whose schema carries no reader column. A refused document is refused whole, and
  the refusal names no document.
- **Counts follow it.** `stats`, `collection_counts` and `workspace_list` report what the
  caller may read; `index_status` and `doctor`, which report the whole index and can name its
  documents, are an administrator's while any grant is in force; an administrator is shown the
  workspace's totals. A grant names a source the workspace knows — a configured connector, or
  the source of a document — and a name nothing uses is refused rather than granted.
- **Conversations follow it.** Every stored answer records the documents whose passages
  were put in front of the model, cited or not. While any grant is in force a restricted caller
  opens, answers into and rates only conversations they started; an answer is shown to them only
  if they may read every document it was built from and cites, and an answer stored before
  that was recorded is not shown to them at all. Conversations cannot be shared — a share link
  is read by whoever holds it, so it can honor no reader set — and links minted earlier stop
  serving.
- **Grants are per source, not per page.** A Confluence page's own restrictions are still not
  read; restrict the source that indexes it, or index it into another workspace.

Content some members must not read belongs either in a source granted only to the people who
may read it, or in a workspace they are not members of.

---

## 2. Filesystem permissions

`manicule.storage.engine.prepare_data_dir` creates `<data_dir>`, `vectors/` and `blobs/` mode
`0700`, and the blob store writes retained bytes `0600`. The modes are set explicitly rather
than left to the process `umask`, because a default that varies with the invoking shell is not
a default.

That call does not branch on `storage.vector_db` — it runs wherever the SQLite engine is
opened, which is every process regardless of which vector store is configured. So `vectors/`
is still created, still `0700`, under `storage.vector_db = "qdrant"`; it is simply never
written into, because the dense index lives on the Qdrant server instead. An install that
switches backends later finds an empty directory where the index used to be, not a missing one.

**`manicule doctor` fails — not warns — when `<data_dir>` carries any group or other
permission bit**, and names the directory and the mode:

```
   failing  permissions  /srv/manicule carries group or other permissions (055), so it is
            reachable by accounts other than the one running manicule. It holds the retained
            source bytes of every indexed document, which makes this an exposure of the
            corpus rather than a tidiness problem. Run `chmod 0700 /srv/manicule`.
```

Failing rather than degraded is deliberate. Nothing stops working when the directory is
world-readable; the corpus has simply been published to every account on the machine, and
nothing else in the system will ever mention it. A warning is the wrong shape for a fact that
has already happened.

The check is on the directory and only on the directory. POSIX gates every read on the modes
of every ancestor, so a directory nobody else can enter is one nobody else can read *through*,
whatever the files inside it say — and walking the blob store would make a diagnostic cost one
`stat` per retained document.

That distinction is load-bearing rather than theoretical: **`manicule.db` and its `-wal` and
`-shm` siblings are created `0644`**, because SQLite creates them and manicule does not chmod
them afterwards. Unreachable inside a `0700` directory, and worth knowing before copying one
of those files somewhere with a different parent. The copies manicule makes itself are the
exception: `backup` writes its snapshot database `0600` and `export` writes every file in an
archive `0600` (§3), because those copies are made to be moved.

**Do not branch a script on `manicule doctor`'s exit status.** It exits **0** whenever it
managed to produce a diagnosis, whatever the diagnosis says — which is the exit-status
contract in `docs/surfaces.md` §2 working as written, because producing the diagnosis is the
operation and it succeeded. To gate on health, read the envelope:

```bash
manicule doctor --json | jq -e '[.data.checks[] | select(.state == "failing")] | length == 0'
```

`--json` goes on either side of the command name; `manicule --json doctor` is the same
invocation. Select on `.name`, which is the stable identifier — never on `.detail`, which is
prose and is free to be reworded. Each check also carries `.facts` for the numbers behind that
sentence and `.remedy` for the suggested fix, so a gate that reports *what to do* does not have
to parse English to find it:

```bash
manicule doctor --json | jq -r '.data.checks[] | select(.state == "failing") | "\(.name): \(.remedy)"'
```

**The common way to fail this is to point `data_dir` at a directory you made yourself.**
`mkdir /srv/manicule` under the usual `umask 022` produces `0755`, and manicule will use it as
it found it. `chmod 0700` is the whole fix.

Running manicule as root is the other way, and it is worth saying plainly: the account that
runs manicule owns the corpus. Give it its own account, and the data directory to go with it.

---

## 3. Backup

`manicule backup --output <dir>` takes a consistent snapshot: the SQLite database through
SQLite's own online backup API, then the vector table, then the blob store — in that order, so
the derived stores can only ever be *ahead* of the database snapshot, never behind it. A
manifest records the schema revision, the embedding and chunking fingerprints and an inventory.
`manicule backup --restore <dir>` puts one back.

A backup takes `<data_dir>/backup.lock` exclusively for as long as it copies. A served process's
scheduled sweep — which purges soft-deleted documents and deletes retained files nothing
references — holds the same lock shared while it runs, so a backup started during a pass waits
for it, for up to a minute, and then refuses with a message saying a maintenance pass holds the
lock; a pass that finds a backup running declines and tries again at its next interval. Ingest
and queries are not affected (`storage.md` §9.1).

That "vector table" is `vectors/`, and under `storage.vector_db = "qdrant"` it holds nothing to
copy (§1, §2): the collection lives on the Qdrant server, off this filesystem, and `backup`
never reaches out to it. A Qdrant-configured snapshot is therefore the authority and the
retained bytes only — correct as far as it goes, and silent about the leg it cannot see.
`manicule backup --restore <dir>` puts that much back; the dense index then has to come from
somewhere else, and there are two honest sources rather than one. Re-ingesting lets the reuse
path rebuild vectors from `chunks.embed_text` (`storage.md` §6.2), which needs nothing from
Qdrant and costs a full pass of the embedder over the corpus. Or the collection was backed up
separately, on Qdrant's own schedule, in which case the restored pair has to be reconciled the
way any crash is (`storage.md` §8.3): the authority wins, and vectors it does not account for
are tombstoned rather than trusted. `storage.md` §9.4 has the full argument, including why the
offline acceptance test in this repository does not exercise this backend.

The output directory is created `0700`, and the snapshot database and manifest inside it
`0600`.

**A backup is a second copy of the corpus, and it is the copy most likely to end up somewhere
careless** — a shared drive, a `/tmp` scratch, an object store with a permissive bucket policy.
Everything §1 says about the data directory applies to it unchanged, so `backup` applies §2's
rule to where you send it:

```console
$ manicule backup --output /srv/share/manicule
backup failed: InsecureTargetError
backup target /srv/share/manicule carries group or other permissions (055), so what
manicule writes into it would be readable by accounts other than the one running
manicule. … Run `chmod 0700 /srv/share/manicule`, choose a target only this account
can read, or pass --allow-insecure-target to write it there knowingly.
```

The refusal names the path and the mode, and `chmod 0700` on that path is the whole repair.
It covers a directory that was already there, which is the one that matters: a target manicule
creates is `0700` because it made it, and a target you created last month is whatever your
`umask` said at the time.

`--allow-insecure-target` writes the backup anyway, unchanged and unhidden — for a volume
whose permissions are somebody else's decision, where the protection is the volume rather than
the mode. It is a consent, not a repair: nothing about the copy is different, and it is a
complete copy of every document indexed.

Two habits are still worth having:

- Prefer a target only the manicule account can read, rather than one manicule was told to
  accept. The refusal checks the directory it writes into; it has no opinion about a volume
  that is exported over NFS, replicated to an object store, or backed up by something else.
- Treat an off-machine backup as an export of the corpus, because that is what it is.

### 3.1 `export` is held to the same rule

`manicule export --output <dir>` is a different thing and is not a backup: it writes retained
bytes and metadata but never chunks or vectors, so the importing machine re-derives both with
its own fingerprints. It is how a corpus moves between installations. It is also a complete
copy of the source documents — which is why it refuses a group- or world-readable target in
the same words, with the same `--allow-insecure-target` to override it, from the same function
that decides for `backup`.

It is held to a **stricter** rule about the files inside, not a looser one. The archive
directory is `0700`, its `blobs/` shard `0700`, and **every file in it `0600`** — the manifest
and every retained document alike. A backup is written to sit still; an archive is written to
be carried, and a file copied out of a `0700` directory takes its own mode with it, not the
directory's. Until [#68](https://github.com/mgd43b/manicule/issues/68) an export asked for no
mode at all, so a fresh archive of the entire corpus landed `0755`/`0644` under the usual
`umask` — weaker than the backup path even before that was fixed.

### 3.2 `upgrade` takes one first, and you do not choose where

`manicule upgrade` takes a snapshot before it tells you how to upgrade. It writes to a sibling
of the data directory — `<data_dir>-backups/pre-upgrade-<unix-seconds>`, so
`~/.local/share/manicule-backups/…` for a default install — and reports the path it used:

```console
$ manicule --json upgrade | jq -r .data.backup
/home/manicule/.local/share/manicule-backups/pre-upgrade-1786539202
```

Beside the data directory rather than inside it, because `backup` refuses to snapshot a
directory into itself — the copy would include itself — and for a while that refusal met a
caller that asked for exactly that, so every `manicule upgrade` failed unless `--skip-backup`
was passed ([#66](https://github.com/mgd43b/manicule/issues/66)). Two consequences worth
knowing:

- **These accumulate.** One directory per upgrade, each a full copy of the corpus, each
  `0700`. Nothing prunes them; delete the old ones when you are satisfied the new version
  works.
- **`doctor` does not look there.** Its permissions check is about `<data_dir>`. The snapshot
  directory is created and verified `0700` by `backup` itself, but if you move one somewhere
  else, §1 applies to it from then on.
- **Run `manicule doctor` once the new version is up.** Its `index` check fails when the
  upgrade moved something the index's fingerprints record — an embedder, the chunk budget, a
  middleware that rewrites embedding input — and names each field that moved with both of its
  values. Every ingest into that index is refused until it is re-derived, while search keeps
  answering from what it holds, so this is the moment to find out rather than the first write
  that fails.
- **After upgrading a large corpus from before snapshots, expect a background pass.** The server
  is ready immediately; it does not wait for it. A served process (`manicule serve`) gives the
  retained originals of older publications an owner in the background, one connector at a time,
  and `manicule doctor` shows its progress as `legacy-snapshot-migration` (`ok` while it runs,
  with the documents recorded so far in the detail; `degraded` only if work remains and no served
  process is running it). Reads and search are unaffected. Writes are not entirely: while a
  connector is being swept, other syncs, standalone document writes and maintenance queue behind
  it. A restart resumes where it stopped. One-shot commands such as `sync` and `reindex` do not
  run it.

---

## 4. Binding a port

`manicule start` serves MCP over **stdio** by default, which opens no socket at all, and that
is still the ordinary way to run it. `manicule start --transport http` serves the HTTP API
([#11](https://github.com/mgd43b/manicule/issues/11)) on `security.transport.port`, 8765 by
default, **and the browser surface at `/ui`**
([#12](https://github.com/mgd43b/manicule/issues/12)) **and MCP at `/mcp/`** on the same socket.
There is no separate UI server, no separate MCP server and no second port.

MCP served that way carries the **read-only tools, plus `document_create`** — every other
mutating tool is absent from it rather than refused on it, for the reason
[`surfaces.md` §6.1](surfaces.md#61-mcp-over-a-socket-carries-the-read-only-tools-and-one-named-write)
gives. Over stdio, where one client talks to one process down a pipe, the whole surface is
offered.

What the browser surface does on a published port depends on how the installation
authenticates. A browser cannot attach a header to a page load, so with `security.auth.mode =
api_key` a page load carries no credential and is refused — with a page saying so — and
publishing a port gets you the API and the widget while the pages refuse, which is the safe
direction for the surface that renders the corpus. Setting `security.auth.session_secret`
(at least 32 characters) under `api_key` lets a person sign in at `/ui/login` with one of their
own keys instead, with no identity provider. With `security.auth.mode = oauth` people sign
in through Google or GitHub at `/ui/login` and the pages work for them; that needs
`security.auth.session_secret`, a provider whose `redirect_uri` is this deployment's own
`https://<host>/auth/callback/<type>`, and an allowlist, and `manicule serve` refuses to start
without them. [`web.md` §5](web.md#5-what-a-browser-can-present-said-plainly) says what a
browser can present in each mode, and
[`surfaces.md` §9.2.1](surfaces.md#921-signing-in-and-the-browser-session) is the sign-in.

**Publish to host loopback, with authentication on.**

```bash
docker run -p 127.0.0.1:8765:8765 …     # reachable from this machine
docker run -p 8765:8765 …               # reachable from the network. Not this.
```

The image still publishes nothing by default and `compose.yaml` still declares no `ports:`,
because serving HTTP is something an operator asks for rather than the default posture.

The bare form binds `0.0.0.0` on the host, which means every interface the machine has,
including the one facing the office network. A search index over a verbatim copy of the corpus
is precisely the service that must not be reachable by anyone who can route a packet to it.

manicule refuses the software half of this on its own. `manicule.app.bind.resolve_bind` wants
three separate things before it will bind anywhere but loopback: a non-loopback host somebody
wrote into configuration, `--allow-public-bind` on the command line where no config file can
supply it, and `security.auth.mode` set to something other than `none`. Any one missing is a
refusal.

Two more refusals hold on every address, **loopback included**, and `--no-authentication` does
not waive either. A team installation (§4.1) with `security.auth.mode = "none"` is refused. So is
an installation with `none` that holds a **sensitive source**: an enabled connector instance of a
sensitive type (`gmail`, `outlook`, `mbox` and `trilium`), or any document, in any state, from a source such a
connector has synced, or any document of a mail media type (`message/rfc822`,
`application/vnd.ms-outlook`) from whichever connector indexed it, in any workspace of the data
directory. Disabling the connector or deleting
it from configuration does not lift the second case, because the documents are still in the data
directory. They have to be gone: `manicule document delete-source SOURCE --yes`, which runs in the
serving process, so it needs a server running with authentication on. See
[`surfaces.md` §6](surfaces.md#6-where-a-server-listens).

**Commands that open no socket are not subject to it**, which matters in a container: a pod
serving with `--no-authentication` has a wide `bind_host` in its configuration, and
`kubectl exec … manicule index --stats` or `manicule doctor` runs there normally. The bind
policy governs binding; it is enforced when an address or an application is made, not when the
data directory is opened. (The sensitive-source rule reads the data directory, but only when a
socket is about to be made and authentication is off.)

`manicule doctor`'s `transport` check reports what that produced: `ok` for a loopback bind,
`degraded` for a non-loopback bind with authentication on — reachable from the network, which
you meant, and worth saying — and `failing` for a non-loopback bind with authentication off. It
is also `failing` on loopback when authentication is off and the installation is a team
installation or holds a sensitive source, since every server start would be refused; for a
sensitive source `facts.sensitive_sources` names the connector instances.

**A private installation on a trusted network can serve unauthenticated on purpose**, with
`--no-authentication` beside `--allow-public-bind`, unless it is a team installation or holds a
sensitive source, which the flag cannot waive. Both flags are required and neither implies the
other. It is an argument rather than a setting for the reason `--allow-public-bind` is: a
configuration key granting it would put an unauthenticated listener one file edit away, in a
file that gets copied between machines. Three consequences to plan for.

- **The socket serves authoring, and anyone who can reach it may call it.** `document_create` is
  on the mount and `POST /api/v1/documents` is on the HTTP surface, and an anonymous caller here
  is an *administrator* — there is no credential, so there is nothing to tell one caller from
  another. That is the capability the flag exists for and the risk it accepts: a corpus read back
  by assistants as standing instructions, writable by anything that can route to the port. Pass
  it only where you own the network in front of the process.
- **Without the flag, an installation with authoring configured still refuses to start.** A
  corpus is never exposed by forgetting a setting; it takes the argument.
- **The `transport` check stays `failing`**, reworded to say this is deliberate. The exposure is
  the same whether or not somebody meant it, so the health gate below must exclude the check by
  `name` rather than expect it to pass.

What it does not bound is the rest of the HTTP API. Every route this process serves is reachable
by an anonymous administrator on that address — `config_set`, `plugin_add`, `index_path` and the
rest — so this is for a network an operator owns, and `--no-web` is worth considering beside it.

**In a container the two decisions compose, and both are yours.** A loopback bind *inside* a
container is reachable only from inside it — `-p` forwards to the container's routable
address, not to its `127.0.0.1` — so publishing anything at all means the container-side bind
was already widened, which means manicule's three bind conditions were already satisfied: either
authentication is on, or `--no-authentication` is in the command that started it (which a team
or sensitive-source installation cannot use). What `-p`
then decides is which of the **host's** interfaces see it, and `-p PORT:PORT` decides all of
them. The guard inside the container cannot make that
choice for you and does not try to.

### 4.1 Running for a team

The pieces above compose into one path; this section is that path, not new mechanism. Every
fact below is documented once, at the reference cited — this is where they meet.

**Choose the mode, then the credential.** `mode = "team"` says several people share this
installation, and it is stricter than the personal-mode binding rule above: a team installation
with `security.auth.mode = "none"` is refused wherever a socket is made, loopback included, and
`--no-authentication` is refused rather than honored — there is no anonymous operator to fall
back to (`docs/surfaces.md` §6, "Team mode takes the way out away"). A program still authenticates
with `security.auth.mode = "api_key"`. A person at a browser needs either
`security.auth.mode = "oauth"`, or `"api_key"` with a `security.auth.session_secret`, where they
sign in with a handle and password, or by presenting a key of their own (`manicule auth add-user`
creates the person with a password, or with a first key; `docs/surfaces.md` §9.2.1). The second
needs no provider, no `redirect_uri` and no allowlist; the secret is set as
`MANICULE_SECURITY__AUTH__SESSION_SECRET`, and without it nothing breaks, sign-in is simply not
offered. `manicule doctor`'s `sign_in` check reports both sign-ins as available or not, on that one
condition (`api_key` and a secret of at least 32 characters). Manicule sends no mail, so a person
who forgets a password asks an administrator, who sets a new one with `manicule auth set-password`
or on the People page.

**Sign-in configuration** is one `[security.auth]` block plus one `[[security.auth.providers]]`
table per identity provider — the exact shape, with `example.org` in place of a real domain, is
`docs/surfaces.md` §9.2.1. Two things from that shape matter specifically at deployment time:

- `redirect_uri` must be this deployment's own `https://<host>/auth/callback/<type>`, registered
  with the provider, and never derived from the request — a `Host` header is not a trusted
  source for where an authorization code gets sent.
- `session_secret` and every provider's `client_secret` are credentials, and `manicule config
  set` refuses outright to set one (`ConfigError`, naming the key) rather than accepting and
  then silently dropping it. Supply them as environment variables —
  `MANICULE_SECURITY__AUTH__SESSION_SECRET`, and `MANICULE_SECURITY__AUTH__PROVIDERS` as a JSON
  list of the provider tables — or write them directly into a config file only the account
  running manicule can read; `docs/surfaces.md` §9.2.1 has both forms. The config file, unlike
  the data directory, is not what `manicule backup` or `manicule export` copies, but a
  hand-written secret in it is still a secret on disk: keep it out of version control the same
  way §1 and §2 ask of everything else that can read the corpus.

**Behind a TLS-terminating reverse proxy**, two settings point in different directions and both
need to be right:

- `security.transport.enforce_https` (default on) governs what the *browser* is told, not what
  manicule's own socket receives: it marks the session and sign-in cookies `Secure` and requires
  `redirect_uri` to be `https://`. Leave it on — the browser really did speak HTTPS to the
  proxy, even though the proxy's own connection to manicule behind it is plain HTTP. Turning it
  off is for a plain-HTTP network an operator owns outright, not for "there's a proxy in front."
- `security.transport.trusted_proxies` must name the proxy's own address (or the network it
  connects from), or every caller behind it is attributed to the proxy's peer address instead of
  its own — collapsing every rate-limit bucket, alert subject and audited address onto one
  entry (`docs/surfaces.md` §9.3). An empty list, the default, is correct only when nothing sits
  in front of manicule at all.

**Bootstrapping the first administrator** is a one-time step, not a setting. Under `api_key`
it is `manicule auth add-user NAME --role admin --password` at the machine, which prompts for
the password that person signs in with at `/ui/login`. Without `--password` it prints their first
key once instead, and they sign in with that. Under `oauth`, give one provider
`role = "admin"` with an `allowed_emails`/`allowed_domains` entry naming only that person, sign
in once, then narrow the provider back to `role = "member"` for everyone who signs in after —
or let people sign in as members from the start and promote one from the command line, which
runs as the operator at the machine rather than over the network:
`manicule auth set-role <user-id-or-address> admin`. A workspace that has an enabled
administrator always keeps one; the command line cannot demote or disable the last one either
(`docs/surfaces.md` §9.2.1, "The first administrator").

**Rate limits, security alerts and the audit trail** are the operational surface a team
deployment watches day to day, sized and wired at §6.6 below — nothing about them is specific to
how the installation is reached, so they are not repeated here.

---

## 5. The container

[`Dockerfile`](../Dockerfile) and [`compose.yaml`](../compose.yaml) build an image that
carries everything it needs: the Python environment, the tree-sitter grammars as an installed
offline bundle, and the `BAAI/bge-m3` ONNX weights. The final build stage runs `doctor`,
`init`, an index and a search **with `--network=none`**, so an image that would have fetched
anything on first use fails to build.

**There is a published image, so most deployments need not build one.** Every release pushes
`ghcr.io/mgd43b/manicule`, built by [the release workflow](../.github/workflows/release.yml)
from the tag it names:

```sh
docker pull ghcr.io/mgd43b/manicule:0.1.16   # a release, and it never moves
docker pull ghcr.io/mgd43b/manicule:latest   # whatever the newest release is
```

The version tag is the version PyPI has and `manicule --version` prints, without the `v` the
git tag carries. `latest` is moved only by the newest release: the release workflow's
`workflow_dispatch` hatch can rebuild and republish *any* existing tag, and when the tag it is
given is not the newest it deliberately leaves `latest` where it was. Recovering a failed
upload cannot walk a deployment that tracks `latest` backwards onto an older release.

**amd64 only.** There is no arm64 image and no manifest list, so an Apple silicon host pulls this
under emulation and indexes slowly. Nothing builds this `Dockerfile` on arm64 — not CI, not the
release — so whether it builds there is untested rather than known, and the two places it would
fail are the ones that are platform-specific: the grammar bundle compiles and hashes a library per
platform, and the `embeddings` extra resolves onnxruntime. A Mac wants the native install with
`manicule-mlx` rather than any image regardless, for the reason the ONNX note below gives.

Pin the version — or the digest, which `docker inspect` will give you — for anything whose
behavior you would want to reproduce. `latest` is a convenience for trying it.

Building it yourself stays a first-class path and is the only one for a modified tree:
`docker compose build`, or `docker build .`. The published image is that build, of the released
source, with `org.opencontainers.image.version` and `.revision` labels naming the release and
the commit it came from.

What that buys, and what it costs:

- **No network at run time — for the configuration that ships.** `HF_HUB_OFFLINE=1` is set in
  the image and the grammar bundle is installed as a distribution, so nothing reaches out
  mid-ingest, as long as `storage.vector_db` is left at its default. Point `storage.vector_db_url`
  at a reachable Qdrant instead and the container dials it on every search, every upsert and
  every delete — that is the whole reason the backend exists (`storage.md` §6.7), and it is an
  outbound connection this image did not need before an operator asked for one.
- **About 3.4 GB on disk and 1.73 GB to pull**, of which 2.3 GB uncompressed — 1.36 GB of the
  pull — is the model. Weights are baked in rather than mounted from a cache volume so that the
  download happens during `docker build`, where a long step is expected, rather than inside a
  first `index` that appears to hang.
- **Unprivileged.** uid 10001, `/data` created `0700` and owned by it, `cap_drop: ALL` and
  `no-new-privileges` in the compose file. A named volume mounted at `/data` inherits the
  ownership and mode from the image, which is what keeps `doctor` passing.
- **No published port.** The image `EXPOSE`s nothing and the compose file declares no
  `ports:`, because the default command serves MCP over stdio. Publishing one is an operator's
  decision, and §4 is what it costs.
- **Upgrading pulls what changed, not the whole image.** The embedding model is 1.36 GB of the
  1.74 GB, and it is the same 1.36 GB in every release — the revisions are pinned and the
  files inside a Hugging Face cache are named after their own hashes. What that is worth
  depends entirely on the layer being *byte*-identical and not merely equivalent, because a
  registry shares blobs by digest: between 0.1.17 and 0.1.21, five releases produced five
  digests for identical content, every file's mtime being the moment that build happened to
  download it, and so every node re-pulled 1.7 GB for a version bump.

  The release build sets `SOURCE_DATE_EPOCH` to a constant and exports with
  `rewrite-timestamp=true`, which normalizes those mtimes. The constant is deliberate and is
  not to be set to the commit timestamp, the usual convention — that is a different value every
  release, and it would move every digest with it. The cost is that files in the image are dated
  2023-11-14; `org.opencontainers.image.version` and `.revision` are what map a running
  container back to a commit, which is what those labels are for.

  That was necessary and not sufficient, and 0.1.22 → 0.1.23 is what showed it: still 1.36 GB
  re-pulled, with the two layers differing by four compressed bytes. Reading the tar headers out
  of both, sixty-six of the sixty-seven entries are identical down to the mtime — the
  normalization works — and the sixty-seventh is `xet/logs/xet_<wall clock>_<pid>.log`, a
  135 KB transfer trace `hf_xet` writes beside the cache and the build then copied in with it.
  A timestamp in a file's *name and body* is not a tar header and no exporter can rewrite it, so
  the image now copies `hub/` out of the download and leaves the scratch behind. Both halves are
  load-bearing: restore either and the layer moves again.

  The same failure had a second instance, in the venv. Of the 10,140 files that differed
  between those two releases, **10,130 were `.pyc`** — 147.6 MB of them — against eight `.py`
  files that had actually changed. CPython's default invalidation mode writes the source's
  mtime into the bytecode header, and uv stamps installed files with the moment of the install,
  so every rebuild reissued every one of them. The image now compiles with `compileall
  --invalidation-mode unchecked-hash`: PEP 552 hash-based bytecode records the source's hash
  rather than when it was written, which is a property of the file and not of the build. That
  is also *faster* to import than what shipped before — a timestamp `.pyc` makes the
  interpreter `stat()` each source file to validate it, and `unchecked` skips that entirely.
  Measured in the image: `manicule --help` 1.24s → 0.66s, `manicule doctor` 3.31s → 1.82s.

  With the bytecode stable, the venv is worth splitting, and the build stages exist for it. The
  dependency tree is installed in `deps` and manicule's own code in `build`; the runtime stage
  copies the first and then the second over the top, and BuildKit writes only what differs.
  ~306 MB of dependencies stop moving, and a release moves an 11.5 MB layer instead of a 327 MB
  one. Neither half stands alone: split the venv while the bytecode still carries a clock and
  the dependency layer takes a new digest anyway.

  Together, and with the model layer, an upgrade between two releases that change only
  manicule's own code pulls **about 18 MB of a 1.73 GB image** — the 11.5 MB venv overlay and
  the 6.7 MB the smoke test leaves — rather than the 1.696 GB measured for 0.1.22 → 0.1.23.

**Why the default stays `lancedb`, here specifically.** The `--network=none` smoke test below
is an assertion about the configuration this image actually ships with, not about every
configuration it is able to run. Proving a Qdrant-configured container needs no network would
mean putting a reachable Qdrant inside the build with nothing able to reach it, which asserts
nothing; proving it of the embedded default is what makes "this image works offline" a claim
the build backs rather than one that merely sounds true. The `qdrant` extra installs into the
image regardless (`ARG EXTRAS` above), so the image *can* be pointed at a server — `manicule
init` and this Dockerfile simply never choose that for you.

The container puts its config file in the data directory too — `MANICULE_CONFIG_FILE` is
`/data/config.toml` — so one named volume carries the whole installation. `MANICULE_CACHE_DIR`
is `/data/cache` for the same reason; that subdirectory is regenerable and is the one thing
under `/data` that is safe to delete.

**ONNX is the default**, and the shipped, network-free configuration above is proven against it
specifically. MLX is Apple silicon and no Linux container can use it. `ollama` is installed in
the image too and selectable from `/data/config.toml` — it moves the forward pass to a server
rather than running it in this process, and §5.3 covers what its own setup needs. Switching between ONNX and MLX changes throughput and does not change output — the
`backend parity (macOS)` CI job compares vectors from both backends precisely so that sentence
can be a guarantee rather than a hope.

**Run MCP natively rather than in the container.** MCP over stdio means the client owns the
process, and putting `docker compose run` in that position adds failure modes the assistant
sees as a tool that will not start. Use the container for the CLI and for batch ingest. If a
native install and a container share a data directory they are the same index — but not at the
same time: SQLite's locking is per-file and a concurrent ingest from two processes is not
something this design has been exercised against.

### 5.1 An install with no network, outside the container

This is the air-gap story for the embedded default, `storage.vector_db = "lancedb"` — an
install that, once these three are seeded, never needs a route to anywhere. `storage.vector_db
= "qdrant"` gives that property up on purpose (§6.5): a route to `storage.vector_db_url` is not
optional there, on the first search and on every one after. Nothing below changes what the
grammars, the vocabularies or the model weights need; it changes only whether the vector leg is
one more thing seeded onto this machine or one more thing this machine reaches over the network
for.

The image carries what it needs because the build put it there. A native install on an
air-gapped host has to be given the same two things, and neither of them ships in a wheel.

**Grammars** are [`parsing.md`](parsing.md) §8.1.1's offline bundle, built with
`tools/build_grammar_bundle.py` on a machine that has network access and the same platform.
Leave `grammar_cache_dir` unset for offline installs. To move the default cache, set
`TREE_SITTER_LANGUAGE_PACK_CACHE_DIR` to a private root before starting manicule.
For direct use of a trusted read-only bundle, set it to the bundle's `libs/` directory.

**BPE vocabularies** are the same story arriving through `tiktoken`, and the failure it caused
is worth knowing because it does not look like a missing artifact: the host **indexes
perfectly**, which reads as a working install, and then fails at the first question with a
connection error naming a blob storage host. Three things fix it, in increasing order of
effort:

```sh
# 1. On a host that has a network — the ordinary case, and `manicule init` already did it.
#    5.3 MB, once. The same command repairs an install that was made before it had a route.
manicule doctor --fix

# 2. On a host that never will. Build the bundle where there is a network:
python tools/build_vocabulary_bundle.py --output dist/vocabularies
#    copy `dist/vocabularies` across, point manicule at it, and seed from it:
export MANICULE_VOCABULARY_BUNDLE=/opt/manicule/vocabularies
manicule doctor --fix

# 3. Or build it into a distribution, so it installs like any other dependency
#    and needs no environment variable at all:
python tools/build_vocabulary_bundle.py --output build/pkg --package
```

`init` and `doctor --fix` seed the vocabularies through the same call, alongside the grammars,
so an install and a repair cannot come to mean different things. A pre-seed that could not
complete is a **note in the report, not a refusal to finish**: the configuration is written,
and an air-gapped host with no bundle can still install software it is perfectly able to run
once the bundle arrives. `doctor` then reports it as **failing** — not degraded, which is what
a missing grammar is, because a corpus of Markdown works fine without a grammar and nothing
works without a vocabulary.

**Where the vocabularies live, and why it is not where `tiktoken` would put them.** With
nothing set, `tiktoken` caches under the system temporary directory — and a temp sweep that
removes 5 MB turns a working install into one that refuses every question, weeks later, with
nothing having changed and nothing having said so. macOS sweeps `$TMPDIR` on a schedule. So
manicule's default is `$XDG_CACHE_HOME/manicule/data-gym-cache`, which nothing reclaims on a
timer, and it points `TIKTOKEN_CACHE_DIR` at that directory for the duration of every call
that reads or writes the cache — because `tiktoken` is the reader, and a manicule that merely
*answered* differently would seed one directory and leave the library looking in another.

**`TIKTOKEN_CACHE_DIR` still wins wherever it is set**, and remains how a deployment moves the
cache: the image sets it to `/opt/manicule/tiktoken`, and a read-only deployment can point it
straight at a bundle's `vocab/` directory, which is laid out as a `tiktoken` cache and needs no
copy. `manicule doctor` reports the cache as **degraded** when it resolves to somewhere under
the system temporary directory — which, after this default, takes somebody having put it
there.

manicule does not redistribute these files and will not: OpenAI publishes them with no SPDX
license expression, so manicule cannot state the terms under which it would be handing them
on. The bundle manifest records the URL every file came from, so whoever carries one can see
exactly what is in it.

**Model weights** are the third, and they are a different kind of artifact: 2.3 GB of ONNX
export, not something anyone carries in a manifest. They are pre-seeded rather than bundled —
`uv run tools/prefetch_embedding_models.py`, or point `embedding.model` (or a backend's
`weights`) at a local directory — and `HF_HUB_OFFLINE=1` is what stops the hub looking at all.
Set it on any host that has pre-seeded: a first search on a machine with a slow route to
huggingface.co otherwise spends half a minute in what looks like a hang. A model that is
neither cached nor reachable now refuses naming the pre-seed rather than surfacing the hub's
own exception mid-query.

**A served backend needs one small file instead**, and it is the same mechanism with a
different artifact: `manicule-ollama` runs no weights in this process, so what it cannot do
without is a `tokenizer.json`. `uv run tools/prefetch_embedding_models.py --backend ollama`
fetches exactly that, reading `tokenizer` and `tokenizer_revision` out of the configuration the
backend itself reads, and `tokenizer` accepts a directory wherever a repository id is accepted.
§5.3 has the container version of this, where the model cache is read-only and the directory is
usually the answer.

**Nothing on the query path downloads silently.** A vocabulary that was never seeded is a
refusal while retrieval is being assembled — naming the encoding, the cache that was read and
where a bundle was looked for — rather than a download at the first question. A model that is
not on the machine says which command supplies it. And the model table the generation provider
library fetches at import is switched off: manicule sets `LITELLM_LOCAL_MODEL_COST_MAP` unless
you have, so both an air-gapped host and a networked one read the table pinned in the lockfile
instead of whichever revision a GitHub repository is serving today.

### 5.2 Redistributing an image

manicule is **MIT**, so publishing an image built from it obliges you to little: keep the
copyright notice and the license text with it. Modifications need not be published. The
`Dockerfile` here builds an MIT image — it installs the `onnx` embedding backend, and nothing in
its dependency closure is copyleft.

`ghcr.io/mgd43b/manicule` is that image: the shipped `Dockerfile`, unmodified, with neither
`manicule-mlx` nor the `rerank` extra in it. Redistributing it carries the same short
obligations as redistributing your own build of it.

**Two things in an image can still carry terms of their own, and neither is manicule.**

- **`manicule-mlx`, if you add it.** The Metal backend is GPL-3.0-or-later, and it is Apple
  silicon only — so it has no place in a Linux image and the shipped `Dockerfile` does not
  install it. An image that did would be a GPL-3.0 distribution: corresponding source on the
  same terms, including modifications.
- **Bundled third-party binaries.** `pypdfium2`'s wheels ship a `BUILD_LICENSES/` directory
  that must be carried through, and `selectolax`'s wheel contains an LGPL-2.1 engine alongside
  the permissive one manicule imports. Both are ordinary redistribution conditions and both
  predate any of this.

See [`LICENSE`](../LICENSE), and take advice if you are packaging manicule together with
anything copyleft.

### 5.3 Embedding on a GPU node, from a pod that cannot embed well

The image ships `manicule-ollama` for one deployment shape: a host with neither Apple silicon
nor AVX2, next to a node already running Ollama. Selecting it is ordinary configuration —

```toml
[embedding]
provider = "ollama"
model = "qwen3-embedding:0.6b"
prefix_scheme = "qwen3"        # what this model was trained with; see embeddings.md §9.1

[plugins.config."embedder.ollama"]
base_url = "http://ollama.internal:11434"
tokenizer = "/models/qwen3-embedding"
```

— and it is ordinary configuration only because the image no longer pins
`MANICULE_EMBEDDING__PROVIDER`. It used to, and the environment outranks the config file in
manicule's settings sources, so `provider = "ollama"` in `/data/config.toml` was read, ignored,
and never mentioned: `onnx` is a real backend, so it resolved cleanly and embedding carried on
in-process. The image now leaves the field at its own default, which is `onnx` anyway, so the
setting means what it says. A provider this image cannot satisfy — `mlx` — still fails at
startup by name, listing what is installed, which is the better failure and needed no
pre-empting.

**On this host the vector backend is a second decision, and it used to be a fatal one.** AVX2
is missing for the embedder and for everything else in the process, and LanceDB's extension
module is compiled around it — so `import lancedb` on an Ivy Bridge Xeon is `SIGILL`, not a
slow import. Setting `storage.vector_db = "qdrant"` is the supported answer (§6.5), and through
0.1.21 it did not work: `manicule.app.runtime` imported the Lance classes to decide whether a
store wanted the publication-following wrapper, so the process died with exit 132 just after
the bind banner and `manicule doctor` died the same way, both while configured for a backend
that needs none of it. The backend-agnostic paths now ask the store what it can do through a
protocol, and `tests/test_import_boundary.py` fails the build if one of them loads LanceDB
again. Note that the extension still has to be *installed* — the `storage` extra carries
LanceDB and PyArrow alongside the relational store — it simply is no longer imported.

**The tokenizer is the part that needs a decision.** Ollama serves GGUF and exposes no
tokenizer, while manicule counts tokens to place chunk boundaries and to refuse text the model
would truncate, so `tokenizer` is required and has no default
([`embeddings.md`](embeddings.md) §3.4). Inside this image a repository id usually cannot
satisfy it: `HF_HUB_OFFLINE=1` is set and `HF_HOME` is a baked image path that a hardened
deployment mounts read-only, so a repository that was not pre-seeded at build time can be
neither fetched nor cached. Two routes, and the first is the one to reach for:

- **Mount a directory holding `tokenizer.json`** and point `tokenizer` at it. A few megabytes,
  no revision — a local vocabulary is identified by the digest of its bytes — and no network:
  a path short-circuits before `huggingface_hub` is imported at all, which is also what keeps
  the hub's own resolution-cache writes off a read-only filesystem.
- **Bake a cache** on a machine that has a network, and copy it to `HF_HOME`:

  ```bash
  uv run tools/prefetch_embedding_models.py --backend ollama \
      --tokenizer Qwen/Qwen3-Embedding-0.6B --tokenizer-revision <40-character commit>
  ```

  With no flags it reads `tokenizer` and `tokenizer_revision` out of the configuration the
  running backend reads, so an image build passes them and an operator seeding their own cache
  does not.

Whichever route, the tokenizer is checked rather than believed: setup compares its counts
against the server's own `prompt_eval_count`, one probe per request, and one token of
disagreement is a refusal. A tokenizer that cannot be resolved is also a refusal — at
construction, naming `tokenizer`, both routes above, and `HF_HUB_OFFLINE` when that is why
nothing was fetched.

Two things this backend does not change: `MANICULE_CACHE_DIR` under `/data` is where it writes
the small declaration it plans from later, so it composes with a read-only root filesystem
already; and the `--network=none` guarantee in §5 is about the *shipped* configuration, which
is ONNX. Embedding over HTTP is a network call by construction, and choosing it is choosing
that.

---

## 6. Running manicule as a server

`manicule serve` is the long-lived writer. It takes the data directory's lock for its whole life
(§2, and `docs/ingest.md` §6.4), runs whatever schedule configuration asks for, holds any
captured Confluence session in memory, and answers write commands from the command line over a
Unix domain socket. `manicule start` is the same command under its older name; both work.

**What this changes for somebody using manicule, in one table.**

| | With a server running | With none |
|---|---|---|
| `search`, `ask`, `doctor`, `document list`, `connector snapshot/verify`, `rebuild plan/status` | work | work |
| `connector sync`, `connector reconcile`, `index`, `document reindex`, `rebuild execute`, the repair verbs | run **in the server** | refused, naming `manicule serve` |
| `connector login` (Confluence) | captures here, hands the session to the server | refused before it opens a browser |
| `connector login` (Gmail) | opens a browser here and writes the refresh token where you say; no server involved | the same |
| A Confluence sync | uses the session the server holds | there is no session to use |

The refusal is deliberate and it is not a fallback. A Confluence session lives in the server's
memory and nowhere else, so a sync in a process that is not the server has no credential and
never will; falling back to a local run would mean falling back to a run that cannot
authenticate, reported as a sync that failed rather than as an arrangement nobody set up. And
**nothing starts a server for you**. A command line that spawned a background writer you did not
ask for would hold the lock, outlive your terminal, and be found later by somebody wondering what
has the data directory.

`manicule init` is the one write that does not need a server, because it writes the
configuration file a server reads at startup — requiring one first would be a cycle.

### 6.1 The control socket

A `0600` Unix domain socket, inside a `0700` directory owned by you, in this machine's runtime
directory: `$XDG_RUNTIME_DIR` on Linux, `$TMPDIR` on macOS, `/tmp/manicule-<uid>` otherwise. It
is named for a digest of the data directory it serves, so one data directory has one socket and
two have two.

**Not the HTTP API**, for two reasons that are worth keeping separate. A route that started a
sync would cross the line `docs/surfaces.md` draws and `tests/api/test_routes.py` asserts by
name — the destructive operations have no route, and #113 refused one for corpus-wide reparse
because an unattended caller could hold the accelerator for an hour. And an HTTP control channel
would drag the bind policy (§4) and the authentication model into a question a socket with no
network does not raise. **The bind policy is unchanged by any of this**, and the socket is not a
way around it: it is unreachable from the network, and what protects it is the filesystem.

**It is not in the data directory**, which is where the pid file is, and the reason is measured
rather than stylistic: `sockaddr_un.sun_path` is 104 bytes on macOS and an ordinary data
directory under a per-user temporary path is already past that before a filename is added.

The client checks the owner and the mode before it writes a byte. A socket anybody else can
reach is refused rather than used.

### 6.2 Scheduled syncs

Per source, beside the source:

```toml
[connectors.handbook]
type = "confluence"
enabled = true
schedule_s = 3600          # sync this source hourly

[connectors.runbooks]
type = "filesystem"
schedule_s = 600           # and this one every ten minutes
retain_source_bytes = false # use the durable local tree instead of copying its bytes
```

Four things about it, each of which is a decision rather than an accident:

- **Only a server runs it.** An unserved installation has no process to run a schedule in.
- **A source with no `schedule_s` is not scheduled**, which is every configuration written
  before this existed.
- **`enabled = false` is honored.** A disabled source is never scheduled, whatever its
  `schedule_s` says — a schedule is exactly where a source you turned off would come back to
  life without anybody typing anything.
- **The first run is one interval after startup, not at startup.** Restarting is how a session
  is re-taken, so it is something you will do deliberately and often; a server that swept every
  scheduled source on startup would turn each of those into a full corpus sync nobody asked for.

A source never overlaps itself: the loop awaits its own sync before waiting again, so a source
whose sync takes longer than its interval runs back to back. A sync that fails does not stop the
schedule — the failure is reported and the next interval is tried, because an instance that was
down at ten past may be up at twenty past, and a session that expired needs a person rather than
a stopped loop.

`schedule_s` existed before and was deleted in #98, because it configured a scheduler that did
not exist and would have been cited as evidence that one did. It is back because one does.

**Deletion detection is scheduled separately, and for every enabled source.** A sync cannot see a
document that left its source, so a served manicule also runs a reconciliation pass
(`docs/ingest.md` §11): it asks the source which documents still exist and soft-deletes the ones
that do not. It is not tied to `schedule_s`, because a source that is only ever synced by hand
still has documents leaving it.

```toml
[ingest]
reconcile_interval_s = 604800        # the installation default, weekly
reconcile_max_delete_fraction = 0.1  # a pass deleting more than this is refused, not applied

[connectors.handbook]
type = "confluence"
reconcile_interval_s = 86400         # this source daily; unset inherits the default above
```

- **A full sync is followed by a pass** whether or not the interval has elapsed. A bounded
  (`--limit`), `--acquire-only` or incomplete sync is not, because it holds a prefix of the source.
- **The loop polls; it does not sleep the interval.** Each enabled source is looked at every hour
  (every interval, if that is shorter) and reconciled when its stored record says it is due: the
  interval has elapsed since a pass last concluded, by a clean pass or an operator's
  `--discard`. The record is in the database, so a restart loses nothing and a server restarted
  more often than weekly still reconciles. A source that has never reconciled is due at the first
  look after startup, one poll in.
- **Not due:** a disabled source, a source with no live documents, and a source whose refused
  proposal is waiting for an operator. A source whose session is missing is retried at the next
  look, like a scheduled sync, and the server announces on its stderr that it awaits sign-in.
- **A pass is refused above the ceiling, not retried.** Nothing is deleted, the proposal is
  recorded and the server logs it. `manicule connector reconcile NAME --confirm` deletes exactly
  the reviewed set (without enumerating again); `--discard` keeps everything and restarts the
  interval. `manicule connector reconcile NAME` runs a pass now, and `--dry-run` previews one.
- **Where to look.** `manicule connector list` shows each source's `reconcile_interval_s`,
  `last_reconciled_at`, `reconcile_overdue` and any waiting proposal's counts. `manicule doctor`
  has `reconciliation-overdue` (a source more than twice its interval behind) and
  `reconciliation-proposals` (a refused deletion waiting), both `degraded` rather than `failing`,
  and both reading the same stored record the scheduler does. Everything reported is a count or a
  connector name: no source id, title or URI.
- **It shares the data with a sync.** A pass takes the exclusive side of the in-process barrier
  that every sync holds a lease on (`docs/ingest.md` §8.4), so it never interleaves with a sync of
  any source in this server: it begins once the syncs running when it asked have finished, and
  keeps new ones out until it is done. A source that syncs for a long time delays the pass rather
  than racing it — and, because a waiting pass closes admission, delays a `document_create`
  that arrives behind it for the same reason.

### 6.3 Running it under launchd

`tools/launchd/com.manicule.server.plist` is a template. Four paths in it contain `REPLACE` —
the `manicule` executable, the two log files and the working directory — so `grep REPLACE` on
your copy is how you know you have finished editing it. Copy, edit, check, load:

```bash
mkdir -p ~/Library/Logs/manicule
cp tools/launchd/com.manicule.server.plist ~/Library/LaunchAgents/
$EDITOR ~/Library/LaunchAgents/com.manicule.server.plist   # `which manicule` gives the first
grep REPLACE ~/Library/LaunchAgents/com.manicule.server.plist   # silence means it is finished
plutil -lint ~/Library/LaunchAgents/com.manicule.server.plist   # and that it is still a plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.manicule.server.plist
```

An **absolute** path to `manicule` matters more than it looks: launchd does not read your
shell's profile, so `PATH` is the system default and a bare `manicule` is a job that fails to
start with nothing useful in the log. So does `WorkingDirectory` — launchd's default is `/`, and
a relative `[connectors.<name>] root` would resolve against the root of the disk.

`launchctl print gui/$(id -u)/com.manicule.server` says whether it is running and what it last
exited with. To stop it: `launchctl bootout gui/$(id -u)/com.manicule.server`.

**A user agent, not a system daemon.** manicule installs per user with no privileged component:
the data directory is in your home, the sessions are yours, and the control socket is `0600`
owned by you. A root daemon would put a verbatim copy of everything you indexed (§1.1) behind an
account you do not log in as.

**Restarting does not fight the lock, and a refusal says which kind it is.** The data directory
has one writer (§2), so during a restart the outgoing process may still hold it when the incoming
one starts. That is not a fault and it fixes itself. A wrong setting is a fault and does not. So
`manicule serve` exits with one of two statuses:

| Status | Meaning | What is in the way | What to do |
|---|---|---|---|
| **75** `EX_TEMPFAIL` | try again later | another manicule holds the data directory, or something answers on the control socket | nothing — it clears when that process goes |
| **78** `EX_CONFIG` | somebody has to fix it | a bind this configuration forbids, a plugin that will not import, a data directory that cannot be opened, a runtime directory another account owns or others can read | read the message; it names the setting or the path |

**launchd restarts the job either way, and it is worth being exact about that** because the
opposite is widely assumed. `launchd.plist(5)`'s `KeepAlive` conditions are `SuccessfulExit`,
`PathState`, `OtherJobEnabled` and `Crashed` — **none of them keys on an exit status** — so there
is no way to tell launchd "stop retrying this one". What bounds the loop is `ThrottleInterval`:
one attempt every thirty seconds rather than a spin, for both.

The status is therefore a *diagnostic*. `launchctl print gui/$(id -u)/com.manicule.server` reports
the last exit status, so a service that keeps coming back tells you in one line whether it is
waiting for a process to let go (75, and it will stop on its own) or waiting for you (78, and it
will not). A repeating 78 with no repair is a server that will never come up; the log line beside
it names the setting.

A claim you will find repeated elsewhere — that launchd declines to restart a job exiting
`EX_CONFIG` — is not in the manual page, and nothing here depends on it.

The lock itself needs no cleanup. It is an `flock` held by an open file description, so the
kernel releases it however the process died — including `SIGKILL` and a power cut. The lock
*file* is left behind and is a diagnostic rather than a lock; nothing has to delete it.

**A restart signs you out, and that is the design rather than a bug.** A Confluence session lives
in the server's memory and nowhere else, so a crash, a logout or a reboot ends it. What manicule
guarantees is that you find out in the two places you would look rather than from a sync that
quietly stopped working:

- **The scheduler says so, in its own sentence.** A scheduled sync of a source with no session
  does not report a failure that reads like the instance being down. It says the server holds no
  session, that the instance has not been contacted, that this is expected after a restart, and
  it names `manicule connector login <name> --browser`.
- **`doctor` reports it.** The `sessions` check asks the running server — over the control
  socket, because a `doctor` typed at a terminal is a different process and holds no sessions —
  and reports `degraded` naming the source and the same command. It also tells the two apart:
  no server at all is its own state with its own remedy.

So the morning after a reboot, `manicule doctor` is enough:

```text
sessions   degraded   the manicule server holds no Confluence session for 'handbook', so the
                      next scheduled sync of that source stops without contacting the instance.
                      … Sign in again with `manicule connector login handbook --browser`.
```

**Stopping it.** `launchctl bootout` sends `SIGTERM`, and manicule handles it itself rather than
letting the HTTP server handle it: the scheduler stops first so no new sync starts, whatever was
syncing drains its ingest stages within `ingest.shutdown_grace_s`, the control socket waits for
the write commands already in flight, and the MCP sessions and the HTTP server close last. A
second `SIGTERM` — or a second `Ctrl-C` — stops waiting. `docs/surfaces.md` §6.2 has the order
and why it is that order.

### 6.4 Keeping the vectors honest

Vectors are the one part of the corpus that no amount of metadata can vouch for, whether they
sit in `<data_dir>` or out on a Qdrant server. A chunk's text is content-addressed, a blob has a
digest, a document has a fingerprint — but a vector is a thousand floats whose only
distinguishing property is being those floats. Change one of them into another perfectly valid
float and every identity, fingerprint, dimension and publication check in manicule still passes.

So every vector manicule writes carries a SHA-256 over the exact `float32` values that are
stored — on disk for `lancedb`, on the Qdrant server for `qdrant` — recomputed on every read.
`docs/storage.md` §6.2.5 has the contract; what an operator needs is the four-way distinction it
sits inside, because these get called "integrity" interchangeably and only one of them is what a
green check means:

| You want to know | What answers it | What it costs |
|---|---|---|
| Are the stored numbers the numbers that were written? | the vector checksum — `manicule vector-checksum --verify` | a hash per row; ~18,000 rows/s at `D = 1024` on `lancedb` — a network round trip per page against `qdrant`, so the bound is the server's latency rather than local disk |
| Is this vector this chunk's, made by this model? | the embedding-input identity and the fingerprint, on every read | a comparison per row |
| Did the model produce the *right* vector for the text? | re-embedding, and nothing else | a forward pass per row — hours over a large corpus |
| Could somebody have changed a vector without leaving a trace? | nothing manicule ships | out of scope |

The last row is not a hedge. The checksum is unkeyed and stored beside the vector it describes,
so anything with write access to where the vectors live can change both. It detects
**accident** — bit rot, a partial write, a storage layer that rewrote a block — and says nothing
about an actor. `<data_dir>` permissions (§2) are what keep actors out of an embedded index; a
Qdrant collection is shared infrastructure instead, reached over the network rather than through
the filesystem, and anything holding `storage.qdrant.api_key` can write into it exactly as
manicule does — which is why coverage is measured on the server rather than assumed from the
fact that this store always writes a checksum.

**Reading the report.** `manicule index` with no path and `manicule doctor` both report
coverage as two counts, and the distinction between them is the whole point:

```text
vector integrity   412 of 1,204 row(s) checksummed
  unverified       792 row(s) predate checksums; run manicule vector-checksum --yes
```

`unverified` is not damage. It is a corpus indexed before this version, whose rows carry no
checksum because none existed when they were written. They are readable, searchable and correct
as far as anything knows; what is true is that nothing has vouched for their numbers.

**After upgrading.** Run `manicule vector-checksum --yes` until `remaining` reaches zero. Each
pass reads and rewrites one bounded page (`storage.checksum_backfill_batch`, default 512),
hashes the vectors as stored — on disk for `lancedb`, over the wire for `qdrant` — and contacts
nothing but that store: no model, no connector, no source system. It is safe to interrupt: the
next pass selects rows that still record neither half of the checksum pair, so it resumes
without a cursor and cannot duplicate or skip a row. Running it once
more after it finishes reads nothing. Rows it will never touch — a vector it cannot hash, or a row
holding one half of the pair and not the other — are reported as `failed` rather than backfilled,
because writing over them would erase what they are telling you.

**What a backfill cannot do.** It records a checksum over the bytes as they are *now*. A row that
was already corrupted gets a digest over the corruption and verifies from then on. That is not
fixable from inside — nothing on disk records what the vector used to be — so if you have reason
to suspect *past* corruption, the answer is `manicule rebuild plan <snapshot>` followed by
`manicule rebuild execute <snapshot>`, which re-derives vectors from the retained source bytes
(`docs/storage.md` §7) rather than trusting what is in the vector table. A backfill protects the
future; a rebuild is what re-establishes the past.

**`failing` means something else entirely**, and it has two causes that the report keeps apart.
A row carrying only half of its checksum record — a checksum with no version, or a version with
no checksum — is found by counting alone, because it takes two fields to see and no vector
read; nothing can be compared against it, and it is reported as `malformed`. A recorded
checksum that no longer matches its vector is a row whose numbers changed after they were
written, and only `manicule vector-checksum --verify` can say so. That command reports how many
and of what kind without printing any of them; the response to either is a rebuild of the
affected generation and a look at what is underneath it — the disk for `lancedb`, the
collection for `qdrant` — not a backfill.

**What the count costs.** `manicule index` and `manicule doctor` count rather than recompute, and
counting reads no vector. On `lancedb` it is three `count_rows` calls over two string columns. On
`qdrant` it is the same three, as exact count requests: every point, the points recording neither
half of the pair, and the points recording exactly one. A count whose filter the server cannot
answer from an index reads every point's payload, so its cost follows the corpus and the size of
its payloads rather than the answer, and a healthy corpus returns zero after paying for all of it.
Both checksum fields are therefore indexed (`docs/storage.md` §6.7); the version field is the one
an upgrade adds. Counting is the cheap
mode and not a free one, which is why the rest of the system is arranged around it: the readiness
probe makes one constant query and never asks for coverage; `doctor` runs the count under a
per-check time limit and reports `unknown`, never `ok`, when it does not finish; and nothing is
cached, because a shared collection can be written by a process this one cannot observe, so a
remembered count could not be told from a current one. The counts are three requests rather than
one snapshot, so a write between two of them can leave a figure slightly stale; it cannot make
coverage impossible, and a half-written row that is present when the counts run is always
reported. `tests/benchmarks/qdrant_checksum_coverage.py` measures the count's latency and the
server's responsiveness around it on a synthetic corpus, against a throwaway server it is
pointed at; run it with payloads the size of yours before relying on any figure.

### 6.5 Running against Qdrant

Setting `storage.vector_db = "qdrant"` and `storage.vector_db_url` to a reachable Qdrant HTTP
endpoint (`https://qdrant.internal:6333`, say) moves the dense index off this machine and onto that
server. `storage.qdrant` carries what the dial needs beyond the endpoint: `collection_prefix`,
`prefer_grpc` and `grpc_port` for the data path, and `timeout_s` for how long one request is
allowed to take. The rest of it shapes the collections, and is described below.

**Set `collection_prefix` per installation if the server is shared.** A collection is named
`<prefix>_<workspace digest>_chunks__<fp8>`, so one installation's workspaces and embedding
spaces already cannot collide. An *installation* has no identity of its own that survives a
moved data directory or a rebuilt container, so the prefix is it — and two installations that
both leave it at `manicule` while pointing at one server share collections. Retrieval survives
that, because the hydrating join admits only document ids the local authority knows; nothing
else does. `manicule index` reports the union, and the second installation to prepare a
workspace is refused outright when its embedder differs from the first's. The collection's shape
becomes a contest as well: it is configuration rather than part of the name, so two installations
whose shape settings (below) differ each bring the shared collection back to their own whenever
they prepare it, and the `reshaped Qdrant collection` line appears in both logs.

What sharing a prefix does *not* do is let one installation's `reset-index` delete another's
collections, and that holds even for the awkward case where one prefix contains the other —
`foo` and `foo_<the first installation's workspace digest>`. A reset matches a collection's
whole name against the naming rule above rather than its opening, so a name only belongs to a
workspace when its digest is immediately followed by the `chunks__<fp8>` segment; another
installation's name always has its own workspace digest in between (`storage.md` §6.7).

`storage.qdrant.api_key` is a secret, and is also read from the `QDRANT_API_KEY` environment
variable when the setting itself is left unset — so a credential need not be written into the
config file at all.

**Upgrading adds one payload index, and the first prepare builds it before it answers.** Every
prepare declares every payload index the store filters on (`docs/storage.md` §6.7), and creating
one that exists is a no-op, so a collection made by an earlier release gains the one it lacks — the
`keyword` index on `vector_checksum_version`, which the checksum count needs (§6.4) — on the first
prepare after the release that added it. There is no step to run and no collection to rebuild; Qdrant
builds the index online, and the request waits for it so that a build which failed fails the
prepare rather than leaving a collection that is quietly slower. On a collection large enough
that one build outlasts `storage.qdrant.timeout_s`, the prepare reports a `TimeoutError` naming
that setting instead of becoming ready. Nothing is left half-prepared, and trying again is safe; if
it keeps timing out, raise `timeout_s` for that one run. An index an operator added by hand to
that field as an integer is replaced by the keyword one, because an integer index cannot answer
the string match the count asks.

**Shaping the collections.** Seven more settings under `storage.qdrant` decide what a collection
costs the server in memory and how its search trades recall for speed. None of them changes which
chunks a filter admits, so none is part of a collection's name: changing one creates no new
collection and re-embeds nothing. What the graph and quantization settings can change is how
closely an approximate search finds the nearest of the admitted chunks — and so, at the margin,
which of them reach the top of a ranking.

| Setting | Default | What it does |
|---|---|---|
| `quantization` | `"none"` | `"scalar"` keeps an int8 copy of every vector, a quarter of the originals' size, and searches that. The `float32` originals stay as written, and so does every checksum over them, so the RAM it saves comes from pairing it with `on_disk_vectors`. Setting `"none"` again drops the copy |
| `quantization_always_ram` | `true` | Holds that copy in RAM even when `on_disk_vectors` puts the originals on disk. Read only when `quantization` is `"scalar"` |
| `on_disk_vectors` | `false` | Serves the `float32` vectors from disk through the page cache instead of holding them in RAM |
| `on_disk_payload` | `true` | Keeps each point's payload on disk. The payload carries the whole chunk, a second copy of the corpus text; the fields a query filters on are indexed and stay in RAM either way — including the two checksum fields, indexed so that the coverage count (§6.4) does not have to read every payload off disk to answer |
| `hnsw_m` | `16` | Edges per node in the HNSW graph: better recall and a larger graph as it rises. At least `4` |
| `hnsw_ef_construct` | `100` | Neighbors considered for each node while the graph is built: a better graph and a slower build, at no cost per query. At least `4` |
| `indexing_threshold_kb` | `10000` | Kilobytes of vectors a segment holds before Qdrant builds a graph for it; below that the segment is searched exactly. A 1024-dimension vector is 4 kB, so the default is about 2,500 chunks. `0` never builds a graph. Unrelated to `storage.ann_index_threshold`, which counts vectors and is read only by `lancedb` |

A value below those bounds, or a negative `indexing_threshold_kb`, is refused when the
configuration loads. `hnsw_m = 0` in particular is not passed through: Qdrant reads it as no graph
at all, and keeping search exhaustive already has one spelling, `indexing_threshold_kb = 0`.

**Every default is Qdrant's own** for a collection nobody tuned, which is what every existing
collection already is, so upgrading changes nothing on a server running its stock configuration.
A server whose own `config.yaml` chose other defaults is the exception: its existing collections
are brought to the values above, so say what you want here rather than relying on the server's
configuration to say it.

**An edit reaches the collection you already have**, not only one created after it. The first time
a process searches or ingests, and again before an ingest or a migration writes, manicule reads the
collection back and sends one update carrying only the settings that differ, logging each change:

```text
reshaped Qdrant collection manicule_<digest>_chunks__<fp8>: quantization 'none' -> 'scalar'
```

A collection that already matches is not written to. Changing the graph, the quantization or
where the vectors live has Qdrant rebuild segments in the background, so on a large collection
expect a period of server CPU and disk activity afterwards. If the server takes the update and
still reports an old value — which is what a Qdrant too old to know the field does — the store
refuses to open, naming each setting beside the value the collection has: upgrade the server, or
set the setting to what the collection has.

**The collection's vectors are checked as well.** A collection under this installation's name
whose vectors manicule cannot write or verify — named vectors, the wrong size, a distance other
than cosine, multivectors, a datatype other than `float32`, as one made by hand or restored from another
installation's snapshot can be — is refused rather than written into. `manicule reset-index`
discards this workspace's collections for the next ingest to recreate; a `collection_prefix` of
this installation's own leaves that collection alone instead.

**There is no datatype setting, and `quantization` is why none is needed.** A `float16` or
`uint8` collection hands back numbers other than the `float32` values every checksum (§6.4) was
taken over, so the whole corpus would read as corrupt and drop out of search, including the rows
`migrate-vectors` carried across, which keep the checksum they arrived with. `vector-checksum
--yes` would not repair it either, because it fills in only checksums that are missing.
Scalar quantization paired with `on_disk_vectors` saves more RAM than `float16` would, and leaves
the originals exactly as written (`storage.md` §6.7).

**For a large corpus**, the two settings worth changing are these. A 320,000-chunk corpus at
1024 dimensions holds about 1.3 GB of `float32` vectors, all of it in RAM at the defaults:

```toml
[storage.qdrant]
quantization = "scalar"    # an int8 copy, about 330 MB for that corpus, held in RAM
on_disk_vectors = true     # the float32 originals, served from disk through the page cache
```

`quantization_always_ram` stays at its default, `true`. The copy in RAM with the originals on disk
is the pairing that makes quantization a memory saving rather than a latency cost: a search picks
its candidates from the copy and reads the originals only for those, to score them exactly —
manicule asks for that rescoring, since Qdrant does not rescore scalar quantization by default. The graph settings answer a measured
recall problem, not a memory one, and are best left at their defaults until there is one.

**`manicule doctor` reports reachability, once the store has been built.** Component health in
this system reports on what a process has already constructed, so a fresh process that has not
yet opened the vector store — before the first search or the first ingest — shows nothing for
it, the same as it would for any other component nobody has touched yet. From then on, `doctor`
carries a check backed by the store's own `health()`: it asks the server for its collection list
rather than pinging a bare health endpoint, because that exercises the transport, the TLS and
the credential this installation actually configured, and a failure names both
`storage.vector_db_url` and `storage.qdrant.api_key` in its remedy rather than leaving you to
guess which of the two is wrong.

**Four refusals, checked at startup before anything is built.** `Settings.policy_problems()` —
surfaced by `manicule config show` and by `doctor`'s `configuration` check — makes two about the
endpoint and two about where the corpus goes.

- `storage.vector_db = "qdrant"` with `storage.vector_db_url` empty. A networked store has
  nowhere to be by default.
- `storage.vector_db = "lancedb"` with `storage.vector_db_url` set. The embedded store lives in
  a directory under the data directory and dials nothing, so the URL would read as a setting in
  force and not be one.
- `qdrant` at a non-loopback URL when `security.data_policy.cloud_allowed` is false.
- `qdrant` at a non-loopback URL when any `local_only` source is configured, whatever
  `cloud_allowed` says.

The last two rest on the same fact: the chunk's text travels with its vector, so a vector store
on another host is an egress path for document *text*, not merely for embeddings, and
`local_only`'s premise — that search never leaves this machine — does not survive indexing into
one.

**Moving an index you already have does not cost a re-embed.** An installation that has been
running on the embedded backend has its vectors in `vectors/` right now, and `manicule
migrate-vectors` carries them into the configured store without loading a model — the row a
Qdrant payload holds is the row a Lance table holds, so the move is a read of the directory
rather than a pass of the embedder (`storage.md` §6.8). The order is: set `storage.vector_db`
and `storage.vector_db_url`, leave the vectors directory alone, run `manicule migrate-vectors`
to see what would move, then `--yes`. Setting the configuration first is what puts the two
egress refusals above in front of the copy rather than behind it, and what has the destination
collection created in the shape `storage.qdrant` describes.

It plans by default and the plan creates nothing, so it is safe to run while deciding. It
refuses a destination that already holds rows, a rebuild or re-embed still in flight, and any
row whose stored numbers no longer match its checksum — that last one stops the copy rather
than carrying damage to a place the original is no longer there to be compared against. Verify
afterwards with `manicule vector-checksum --verify`, which now reads the destination. Once
search is being served from it, the `vectors/` directory is no longer read and can go.

**Backup and restore are Qdrant's problem for the vector leg**, and §3 above has the honest
version of what that means: `manicule backup` still captures the authority and the retained
bytes; the index itself is either re-embedded or restored from a snapshot Qdrant took on its own
schedule, and nothing manicule ships does that for you.

`lancedb` stays the default everywhere, including in the published container image (§5) — the
`qdrant` extra ships in it too, but an installation opts into the networked backend by one
setting rather than having it chosen for them.

### 6.6 Rate limits, security alerts and the audit trail

Every served process metering itself — `security.rate_limit` — costs a handful of dictionaries
and touches no store, so it needs no operational attention beyond the defaults being sane for
the traffic actually expected: `per_minute` and `burst` per caller, `failed_auth_per_minute` per
address for failed authentications, and `max_tracked` bounding memory. `docs/surfaces.md` §9.10
is the reference; the one thing worth planning for at deployment time is that the buckets are
**per process**, not shared across replicas — a caller spread across two served processes behind
a load balancer gets two independent buckets, effectively doubling its ceiling. That matters most
for passwords, which are the one credential the failed-authentication bucket refuses up front,
before the password is checked, because a person can guess one. Guessing spread across many
addresses is bounded only by that bucket in each process and by the cost of scrypt, so a public
deployment should set `trusted_proxies` correctly (§4.1) and keep passwords long. People behind
one shared address also share the budget for mistyped passwords, which a key does not. A single-process
deployment (the only kind manicule serves today; there is no shared bucket store) does not have
this problem.

`security.alerts` writes to `security_alerts` (`docs/storage.md`) and logs at `WARNING`,
independently of whether `security.audit` is on. An operator who wants to be notified rather than
having to poll `manicule auth alerts` should watch the process's own log output for lines from
the `manicule.app` logger naming `security alert`, or poll `GET /api/v1/admin/alerts` on a
schedule. There is no push notification or webhook delivery for an alert yet — `security.audit`
declares a `destination` of `local`, `syslog` or `webhook`, but only `local` (the `audit_logs`
table) is wired to anything today; the other two values are accepted and currently do nothing,
which `manicule doctor` does not yet flag.

`security.audit` (`docs/surfaces.md` §9.8) is off by default, on the same reasoning as
`telemetry` — a trail nobody asked for is a trail that has to be secured, retained and eventually
explained to someone. Turning it on costs one row per audited event, written on the same
connection an operation's own writes use, so a failed audit write fails the operation: plan
capacity for the relational store accordingly if `security.audit.enabled = true` on a busy
deployment, the same way `docs/storage.md` already asks for `query_logs`.

## 7. Still open

Not settled here, and deliberately:

- **Encryption at rest** and its key management
  ([#19](https://github.com/mgd43b/manicule/issues/19)). Today the answer is the volume's, not
  manicule's: full-disk encryption, or an encrypted filesystem under `<data_dir>`.
- **Whether retention is opt-out per connector**, and the split between retaining a live
  document's bytes and retaining prior versions' (`docs/storage.md` §7).
