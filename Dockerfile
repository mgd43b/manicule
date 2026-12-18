# syntax=docker/dockerfile:1
#
# manicule in a container.
#
# **Everything the shipped configuration needs arrives with the image.** The grammars, the
# model weights and the Python environment are all resolved while the build has a network, and
# the final stage proves it by doing a whole index-and-search with the network switched off —
# for `storage.vector_db`'s default, `lancedb`. That is manicule's own rule applied to the
# image: pre-seed, never lazy-load. A container that downloads two gigabytes the first time
# somebody types `index` looks broken for ten minutes and then works, which is the worst of
# both. Point `storage.vector_db_url` at a Qdrant server instead — the `qdrant` extra ships in
# this image too, so nothing more needs installing — and the container dials it on every
# search and every ingest: a route this build never had to prove, because it does not exist
# until an operator adds it.
#
# The image runs as an unprivileged user and its data directory is `0700`. That is not
# decoration either: with retained source bytes the data directory holds the corpus itself
# (docs/storage.md §7.1), and `manicule doctor` fails on a data directory anybody else can
# read. The build runs `doctor` and will not finish if it does not pass.
#
# No port is exposed and none should be. manicule serves MCP over stdio, which opens no
# socket at all.

# **Base image tags are literal, and that is a requirement rather than a style.** These were
# `ARG PYTHON_VERSION` / `ARG UV_VERSION`, referenced from the `FROM` lines below as
# `python:${PYTHON_VERSION}-slim-bookworm`. That reads well and is invisible to Dependabot: its
# Docker parser records a dependency only when the tag is a literal token, so an ARG-supplied
# version is parsed as no version at all and the image is skipped entirely. The base images of a
# container that is published to ghcr.io and pulled by a cluster were therefore tracked by nothing.
#
# So do not reintroduce the indirection. Nothing needed it — no `--build-arg` for either name
# appears in compose.yaml, in CI, or in the documentation — and the failure it causes is silent:
# dependency tracking stops, while `.github/dependabot.yml` goes on looking correct. To build
# against another interpreter, edit the two `FROM` lines.

# --- the environment, the grammars and the weights ------------------------------------------
#
# Two builder stages out of what was one, and the seam is load-bearing rather than tidy.
# `deps` ends with the dependency tree installed and nothing of manicule's in it; `build`
# continues from there and adds the parts that change on every release. The runtime stage
# copies both, in that order, which is what puts ~900 MB of dependencies in a layer a version
# bump does not touch. Everything else about the arrangement is unchanged: one network, and
# manicule importable so that what is fetched is decided by manicule's own code rather than by
# a list copied into this file and left to drift.

FROM ghcr.io/astral-sh/uv:0.13.15 AS uv
# The language pack 2.1.1 wheels require glibc >= 2.38. Bookworm has 2.36, so uv
# attempts a source build there. Keep the builder and runtime on the same libc.
FROM python:3.14-slim-trixie AS deps

COPY --from=uv /uv /usr/local/bin/uv

# **Bytecode is shipped, but never the kind with a clock in it.** `UV_COMPILE_BYTECODE=1` was
# here, and CPython's default invalidation mode is *timestamp*: a `.pyc` header carries the
# mtime of the source it was built from, and uv stamps installed files with the moment of the
# install. So every one of the 10,130 `.pyc` files in this venv carried the wall clock of the
# build that made it. Between 0.1.22 and 0.1.23, 10,140 files in the venv layer changed and
# 10,130 of them were bytecode -- 147.6 MB re-pulled by every node for the eight `.py` files
# that actually changed. `rewrite-timestamp` reaches none of it: the timestamp is *inside* the
# file rather than in its tar header, which is exactly why it could not reach `xet/logs/`
# either.
#
# Shipping none at all was measured and rejected. With `PYTHONDONTWRITEBYTECODE` set in the
# runtime stage nothing is cached on the way past, so every container start and every CLI
# invocation recompiles: the offline smoke test went from 24.0s to 43.1s, and `manicule
# doctor` from ~1.8s to ~3.7s. That is a permanent tax on every command to fix a build-time
# problem.
#
# So the bytecode is made deterministic instead, and `compileall` below is what does it --
# PEP 552 hash-based, `unchecked` specifically. A hash-based `.pyc` records the source's hash
# in place of its mtime, which is a property of the file rather than of the moment it was
# written; `unchecked` then tells the interpreter to trust it without re-hashing the source on
# every import, which is the half `checked-hash` would charge for at run time. The trade is
# that a hand-edited `.py` inside a running container is ignored until its `.pyc` is removed.
# For an image whose whole design is to be immutable and pre-seeded, that is not a cost.
#
# `PYTHONDONTWRITEBYTECODE` stays, and is not redundant with any of the above. `compileall`
# writes through it -- it calls `py_compile` directly rather than going through the import
# system -- but the steps further down run `python -c 'from manicule import ...'` against this
# venv, and an ordinary *import* caches what it touches. Without this, the grammar seed, the
# vocabulary pre-seed and the weight prefetch would each scatter freshly-stamped timestamp
# `.pyc` files through site-packages after `compileall` had written deterministic ones, and the
# churn would come back through a side door with nothing naming it.
ENV UV_PROJECT_ENVIRONMENT=/opt/manicule/venv \
    UV_FROZEN=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONDONTWRITEBYTECODE=1

# The extras a running installation needs, and no more. `rerank` is deliberately absent: it is
# torch, it is gigabytes, and the retrieval profiles reach a cross-encoder through a seam that
# is simply unfilled without it. `embeddings` resolves to onnxruntime here — mlx-embeddings is
# marked for Apple Silicon in pyproject.toml and does not install on Linux at all.
#
# `ollama` is here and `manicule-mlx` is not, and the reasoning inverts rather than differing:
# MLX is excluded because there is no Linux container in which it is a valid answer, while an
# HTTP client is valid *precisely* in a container — a pod that cannot embed well beside a GPU
# node that can is the deployment that backend exists for. The image is also the one place an
# operator cannot install it afterwards, which is what left `manicule-ollama` unusable in
# 0.1.19: the package was in the tag and in the workspace, declared only in the `dev` group,
# and this line installs with `--no-dev`.
ARG EXTRAS="--extra storage --extra qdrant --extra embeddings --extra parsers --extra retrieval --extra generation --extra connectors --extra ingest --extra serve --extra ollama"

WORKDIR /src

# Dependencies before source, so that editing a docstring does not re-resolve the world.
# `packages/` is copied because it holds uv workspace members named by uv.lock; `--no-dev`
# means they are not installed.
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY packages ./packages
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev --no-install-project ${EXTRAS}

# Compiled here rather than left to uv, so that the bytecode for ~900 MB of dependencies is
# written once, deterministically, and lands in *this* stage's layer. `|| true` because
# `compileall` reports failure for any file it cannot parse, and a dependency tree this size
# reliably contains a few -- vendored Python 2 fragments, deliberately broken test fixtures --
# none of which this image imports. A real failure surfaces at the smoke test, which imports
# what the image actually runs.
RUN /opt/manicule/venv/bin/python -m compileall -q -j 0 \
    --invalidation-mode unchecked-hash /opt/manicule/venv/lib || true

# --- everything from here changes when manicule does ----------------------------------------
#
# The cut. Above it is ~900 MB that moves only when `uv.lock` does; below it is manicule's own
# code, the grammar bundle and the weights. The runtime stage copies `deps` and then `build`
# over the top, and BuildKit's `COPY` compares against what is already there and writes only
# the files that differ -- so the second copy is manicule-sized, not venv-sized, and a release
# that changes eight source files moves eight source files.
#
# This is only worth anything because the bytecode above is deterministic: measured on the
# published 0.1.22 and 0.1.23 layers, 10,130 of the 10,140 differing files were `.pyc` carrying
# the build's wall clock. A `deps` layer full of *those* takes a new digest on every build and
# the seam buys nothing at all. The `compileall` above and this cut are one mechanism in two
# places; neither works alone.
FROM deps AS build

# Re-declared because `ARG` does not cross a `FROM`. Left unset it would expand to nothing and
# `uv sync` would quietly install none of the extras -- an image that builds, passes the smoke
# test's default-configuration checks, and is missing every optional backend.
ARG EXTRAS="--extra storage --extra qdrant --extra embeddings --extra parsers --extra retrieval --extra generation --extra connectors --extra ingest --extra serve --extra ollama"

COPY src ./src
COPY tools ./tools
# `--no-editable`, which is not the default. `uv sync` installs the workspace root as an
# editable install pointing at `/src`, and `/src` does not exist in the final stage — so the
# image would carry a `.pth` file naming a directory that is not there and fail at
# `import manicule`. A built wheel is what gets copied out.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev --no-editable ${EXTRAS}

ENV PATH=/opt/manicule/venv/bin:$PATH

# --- tree-sitter grammars, as an installable offline bundle ---
#
# `tree-sitter-language-pack` ships no grammars in its wheel; they are fetched from a release
# bundle on first use. A container that did that would need egress to parse a `.py` file, and
# would parse it differently on a host that had no egress. `tools/build_grammar_bundle.py`
# pre-seeds the declared set, copies each library, and records the pack release, the platform
# and a SHA-256 per library — so what lands in the image is described rather than assumed.
#
# `--package` writes an installable `manicule-grammars` distribution — the module, the bundle
# as package data, and the packaging metadata. This file supplied that metadata itself until
# #62; it no longer does, and it should not: the version and description name the pack release
# and the platform the bundle is valid for, which are facts the builder knows and a Dockerfile
# would have to be told. The point of taking this route rather than the
# `MANICULE_GRAMMAR_BUNDLE` environment variable is that an installed distribution is what
# `grammar_bundle.locate()` finds with nothing configured, and nothing configured is one fewer
# thing for a deployment to get wrong.
#
# **Where the libraries come from is the build's choice, and both answers build the same
# bundle.** Until #80 there was only one: download the release, here, on every build. That made
# every merge in the repository depend on a third-party host being reachable at that moment,
# and when it was not — a transfer dropping part-way, three times in an hour — nothing could be
# merged. So a caller that already has the pack may stage it into the context and the build will
# use it, which is what CI does; `.github/workflows/ci.yml` restores it from a cache keyed on
# the pack release, so the release is fetched once per version rather than once per pull request.
#
# The staged directory is named for the pack release it holds, and this looks for the release
# *this image installs*. That is the whole safety argument: a cache left over from another
# version is not a directory this can find, so it falls through to the download rather than
# packaging libraries under a version they are not. It is the same reason the pack's own cache
# carries a version in its path.
#
# Neither branch can produce a partial bundle, which is the property worth more than the cache.
# `build_grammar_bundle.py` downloads only when asked with `--prefetch`, so the staged branch is
# a copy and a hash; and a staged directory missing a language fails naming it rather than
# writing a bundle without it. An image shipping twenty-three of twenty-four grammars would
# build, pass every check below, and silently parse the twenty-fourth as plain text.
COPY .ci/grammars /build/grammar-cache
RUN <<'GRAMMARS'
set -eu
installed=$(python -c 'from manicule.parsers import grammars; print(grammars.pack_version())')
staged="/build/grammar-cache/${installed}"
# Libraries, not merely a directory. A staged directory can exist and hold nothing this image
# can load — most obviously one staged on a developer's macOS machine, which is `.dylib` — and
# "there is nothing here I can use" and "there is nothing here" deserve the same answer: fetch
# it. What this deliberately does *not* do is second-guess a directory that does hold Linux
# libraries but is short of a language; that one goes to the builder and fails naming it.
if ls "${staged}"/*.so >/dev/null 2>&1; then
  echo "grammars: building from the staged pack for ${installed}; nothing is downloaded"
  python tools/build_grammar_bundle.py --output /build/grammars --package --source "${staged}"
else
  echo "grammars: nothing usable staged for ${installed}; fetching the release"
  python tools/build_grammar_bundle.py --output /build/grammars --package --prefetch
fi
GRAMMARS
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /opt/manicule/venv/bin/python /build/grammars

# The second pass, and **narrowed to `manicule*` for a reason that cost a rebuild to find**.
# Pointing it at the whole venv again looks harmless -- `unchecked-hash` output is a function of
# the source alone, so every dependency's bytecode comes back byte-identical. It is not.
# `compileall` rewrites an up-to-date file rather than skipping it, and BuildKit's `COPY`
# decides what changed from stat metadata rather than from content, so all 10,130 identical
# files came back with fresh mtimes and were copied again. Measured: the overlay layer went
# from 8.5 MB to 61.3 MB without a single byte of bytecode differing.
#
# So this compiles only what the `build` stage actually adds -- manicule, `manicule_ollama` and
# the grammar bundle -- and the dependency tree keeps the bytecode `deps` wrote for it.
RUN python -m compileall -q -j 0 --invalidation-mode unchecked-hash \
    /opt/manicule/venv/lib/python*/site-packages/manicule* || true

# --- embedding weights ---
#
# BAAI/bge-m3, the configured model, as its ONNX export: about 2.3 GB. Baked in rather than
# left to a cache volume, and the trade is worth stating. Baking costs image size and a long
# `docker build`; the alternative costs a first `manicule index` that appears to hang while it
# fetches, on a machine where nobody yet trusts the software. A build is where a long step
# belongs, and the result is an image that needs no network at all.
#
# **Fetched through `tools/prefetch_embedding_models.py`, and the reason is the revision.**
# This step used to call `snapshot_download('BAAI/bge-m3', ...)` inline with no `revision=`,
# which resolves `main` and stores the result under `snapshots/<whatever-HEAD-is-today>`.
# Everything that *reads* the cache asks for an exact commit instead: `embedding/plugin.py`
# resolves `builtin_model_revision(...)`, which is `5617a9f6…`, and a 40-hex revision goes
# straight to `snapshots/<that sha>` without consulting `refs/main`. The two agreed only for
# as long as `5617a9f6…` stayed HEAD. Any push to the upstream repository — a README edit is
# enough — would have baked the weights under a new sha, and the offline smoke test below,
# which runs with `HF_HUB_OFFLINE=1` and `--network=none`, would fail to find the pinned one.
# The `container` job runs on every pull request, so that is every merge blocked by an event
# in somebody else's repository.
#
# `--backend onnx` fetches exactly what this image loads: the card files at
# `builtin_model_revision`, and `onnx/*` at `builtin_revision(model, "onnx")`. Both are the
# same commit for bge-m3, so the cache layout is what it always was — pinned rather than
# whatever the day's HEAD happened to be. Calling the tool rather than restating its patterns
# also keeps this from being a second copy of the file list that could drift from the first.
ENV HF_HOME=/opt/manicule/models
# **`hub/` alone, and the narrowing is the point of this line.** It used to copy all of
# `/tmp/hf`, and an `HF_HOME` holds more than the cache: `huggingface-hub` depends on `hf_xet`
# on every architecture this image is built for, and a Xet download also writes `$HF_HOME/xet`,
# whose `logs/` keeps a JSON-lines trace of the transfer — named `xet_<wall clock>_<pid>.log`,
# and about 135 KB of microsecond-stamped lines inside. The name and the contents are both
# different on every build by construction, so the 1.36 GB model layer took a fresh digest
# every release and every node re-pulled it for a version bump.
#
# That survived #356 because #356 fixed the other half, and fixed it correctly. Reading the two
# published layers: all sixty-seven entries — paths, sizes, modes, ownership, and every single
# mtime — are identical between 0.1.22 and 0.1.23 except this one log. `rewrite-timestamp`
# normalizes tar headers, which is what it is for; a timestamp written into a file's *name and
# body* is not a header, and the only answer to one is not to ship the file.
#
# Named rather than pruned afterwards, because an allowlist and a blocklist fail in opposite
# directions: `rm -rf`-ing today's scratch directories ships whatever `hf_xet` writes next,
# while naming what the runtime reads ships nothing new. If this ever narrows too far, the
# `--network=none` smoke test below is what says so — it resolves this snapshot under
# `HF_HUB_OFFLINE=1` and runs a real index and a real search through it.
RUN --mount=type=cache,target=/tmp/hf \
    HF_HOME=/tmp/hf python tools/prefetch_embedding_models.py --backend onnx \
    && mkdir -p "${HF_HOME}" && cp -a /tmp/hf/hub "${HF_HOME}/hub"

# --- tiktoken vocabularies ---
#
# BPE vocabularies, none of them shipped in the `tiktoken` wheel: `cl100k_base`, the chunker's
# stand-in counter, and `o200k_base`, which both the context fitter and the generation budget
# measure prompts with. They are fetched from a Microsoft-hosted blob — which once meant a
# container that indexed happily offline and then failed on the first *search*, because that
# is the first thing to build a context.
#
# This is the same call an operator makes on any air-gapped host, and the encodings come from
# `required_encodings()` — one definition, read here, by CI and by the bundle builder, so an
# image cannot end up with the chunker's vocabulary and not the fitter's. The pre-seed asserts
# the cache afterwards rather than trusting the fetch, so a build that wrote nothing fails
# here instead of shipping an image that cannot answer.
ENV TIKTOKEN_CACHE_DIR=/opt/manicule/tiktoken
RUN mkdir -p "${TIKTOKEN_CACHE_DIR}" && python -c "\
from manicule import vocabularies; \
wanted = vocabularies.required_encodings(); \
print('tiktoken vocabularies seeded:', vocabularies.prefetch(wanted)); \
missing = vocabularies.missing_vocabularies(wanted); \
assert not missing, f'vocabularies still missing after pre-seed: {missing}'"

# --- the image ------------------------------------------------------------------------------

FROM python:3.14-slim-trixie AS runtime

LABEL org.opencontainers.image.title="manicule" \
      org.opencontainers.image.description="Self-hosted document search and answers, with citations that resolve." \
      org.opencontainers.image.source="https://github.com/mgd43b/manicule" \
      org.opencontainers.image.licenses="MIT"

# A fixed uid, so a bind-mounted host directory has one predictable owner to match. `--system`
# is not used: this account owns a home directory, because the grammar cache lives in it.
RUN groupadd --gid 10001 manicule \
 && useradd --uid 10001 --gid 10001 --create-home --home-dir /home/manicule --shell /usr/sbin/nologin manicule

# Two copies of one directory, and the order is the whole point. `deps` is the dependency tree
# and lands as its own layer; `build` is the same path with manicule, the grammar bundle and a
# release's worth of change in it, and BuildKit writes only the files that differ from what the
# first copy already put there. Collapse these back into one and every upgrade re-pulls ~327 MB
# to deliver a few megabytes of Python.
COPY --from=deps /opt/manicule/venv /opt/manicule/venv
COPY --from=build /opt/manicule/venv /opt/manicule/venv
COPY --from=build /opt/manicule/tiktoken /opt/manicule/tiktoken
# Owned by the account that reads them. `huggingface_hub` keeps a small resolution cache
# beside the weights and rewrites it on every load; root-owned, that becomes a "corrupted tree
# cache file … Permission denied" warning on the front of every single command, which is a
# scary-looking line about nothing.
COPY --from=build --chown=manicule:manicule /opt/manicule/models /opt/manicule/models

# Deliberately not `MANICULE_EMBEDDING__PROVIDER=onnx` here. `EmbeddingSettings.provider`
# already defaults to `"onnx"` (settings.py), so the image is correct before anybody has run
# `init` without this line doing anything. Setting it anyway would cost something real: the
# environment outranks the config file in manicule's settings sources, so an operator writing
# `[embedding] provider = "ollama"` into `/data/config.toml` would be silently ignored — and
# this image ships `--extra ollama` precisely so that setting works (see `ARG EXTRAS` above).
# A provider this image cannot satisfy, `mlx`, does not need pre-empting here either: it is not
# installed, so selecting it fails at startup with the registry naming what is available, which
# is a better failure than a variable that forecloses it silently.
ENV PATH=/opt/manicule/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/home/manicule \
    HF_HOME=/opt/manicule/models \
    HF_HUB_OFFLINE=1 \
    TIKTOKEN_CACHE_DIR=/opt/manicule/tiktoken \
    MANICULE_DATA_DIR=/data \
    MANICULE_CACHE_DIR=/data/cache \
    MANICULE_CONFIG_FILE=/data/config.toml

# `0700`, set here rather than left to the daemon's umask, and owned by the account that will
# write to it. A named volume mounted over this path inherits both. docs/deployment.md says
# what ends up inside it.
RUN install --directory --mode=0700 --owner=manicule --group=manicule /data

USER manicule
WORKDIR /home/manicule

# Seed the grammars out of the installed bundle, and prove the shipped configuration works
# offline.
#
# `--network=none` is the assertion, not a precaution: this step reaches for grammars, model
# weights, a database and a LanceDB vector index — everything the default configuration
# needs — and it runs with no route to anything. A build that passes it cannot be an image
# that quietly fetches on first use, for that configuration. It says nothing about a container
# later pointed at `storage.vector_db = "qdrant"`, which reaches for a server instead of a
# local index and needs a route this step was never asked to have — docs/deployment.md §5
# says what changes.
#
# `doctor` is in here because it is the acceptance test for everything above it: it fails, not
# warns, on a data directory that is group- or world-readable, so an image that ran as root
# and left a `0755` data directory would stop here.
RUN --network=none <<'SMOKE'
set -eux

# `manicule doctor` exits 0 whenever it managed to *produce* a diagnosis, whatever the
# diagnosis says — that is the exit-status contract in docs/surfaces.md §2, and it is right:
# the operation succeeded. It also means `manicule doctor` on its own asserts nothing. The
# state has to be read out of the envelope, or this whole step is a build that passes while
# reporting `overall: failing` in its own log.
assert_healthy() {
  manicule doctor
  manicule --json doctor | python -c "
import json, sys
checks = json.load(sys.stdin)['data']['checks']
bad = [check for check in checks if check['state'] == 'failing']
if bad:
    raise SystemExit(f'doctor is failing inside the image: {bad}')
"
}

# Seeding the grammars out of the installed bundle, through the command an operator would run
# rather than through a call into manicule's internals. This step used to reach for `prefetch`
# directly because nothing shipped called it; `doctor --fix` is now that caller, so the image
# is built the way an air-gapped host is repaired. With `--network=none` in force, the grammars
# that land in the cache can only have come out of the installed distribution.
#
# The state is read out of the envelope, and `ok` specifically: a missing grammar is *degraded*
# — an installation with no code in its corpus is fine as it is — so `assert_healthy` below
# would not catch an image that shipped without them, and this image is meant to have them.
#
# The vocabularies `doctor --fix` also seeds need no equivalent line here, and the reason is
# the severity: a missing vocabulary is *failing*, because no corpus can be searched without
# one, so `assert_healthy` catches an image that shipped without them on its own.
manicule --json doctor --fix | python -c "
import json, sys
checks = {check['name']: check for check in json.load(sys.stdin)['data']['checks']}
grammars = checks['grammars']
print('grammars:', grammars['detail'])
if grammars['state'] != 'ok':
    raise SystemExit(f'the image did not seed its grammars from the bundle: {grammars}')
"
# Against the real `/data` first, before anything is redirected: this is the check that the
# directory the image ships — the one a named volume inherits its ownership and mode from —
# is one this account owns and nobody else can read. `manicule` creates a data directory
# `0700` itself, so what this catches is a `/data` that already existed with a looser mode,
# which is what `mkdir -p /data` in a Dockerfile leaves behind. Emptied afterwards so the
# image ships an empty data directory rather than a database.
assert_healthy
find /data -mindepth 1 -delete

export MANICULE_DATA_DIR=/tmp/smoke/data
export MANICULE_CACHE_DIR=/tmp/smoke/cache
export MANICULE_CONFIG_FILE=/tmp/smoke/config.toml
mkdir -p /tmp/smoke/corpus
printf 'def retry(attempts: int) -> None:\n    """Retry up to `attempts` times with a fixed backoff."""\n' > /tmp/smoke/corpus/retry.py
printf '# Retries\n\nThe retry policy waits one second between attempts.\n' > /tmp/smoke/corpus/retries.md
manicule init
assert_healthy

# A write command goes to the server, so the smoke test starts one — which is the point of
# running it this way rather than a workaround for it. `manicule index` used to run in this
# shell and take the data directory itself; a served manicule holds that directory for its
# whole life, so indexing here is now a proxied command over the control socket. If the socket
# does not bind inside this image, or the proxy cannot reach it, this step fails at the point
# an operator would hit it rather than at the point somebody reads the documentation.
#
# `--transport http` on loopback rather than `stdio`, because a stdio server reads the protocol
# from its own stdin and would exit immediately in a build step. `--network=none` is still in
# force: a loopback socket opens no route out of the container.
manicule serve --transport http --port 8765 &
SERVER=$!

# Waiting on the socket rather than on a sleep. The socket is the same liveness signal the
# command line proxies on, so this waits for exactly the condition the next command needs.
SOCKET_DIR="${XDG_RUNTIME_DIR:-${TMPDIR:-/tmp}}/manicule-$(id -u)"
for _ in $(seq 1 100); do
  if [ -n "$(ls -A "$SOCKET_DIR" 2>/dev/null)" ]; then break; fi
  sleep 0.1
done
[ -n "$(ls -A "$SOCKET_DIR" 2>/dev/null)" ] || {
  echo "the server never opened its control socket in $SOCKET_DIR" >&2
  exit 1
}

manicule index /tmp/smoke/corpus
# `--json` so the assertion is on the result rather than on prose that wraps in a terminal
# box. A search that returns nothing exits 0 with an empty list, so the count is the check.
#
# `search` deliberately runs while the server is still up: it takes no writer lock and must
# keep answering with one holding the data directory, which is the half of this arrangement
# that would be worst to get wrong.
manicule --json search "retry policy" --top 2 | python -c "
import json, sys
hits = json.load(sys.stdin)['data']['hits']
print('search hits:', [hit['title'] for hit in hits])
if not hits:
    raise SystemExit('the image indexed two documents and then matched neither')
"
manicule stop
wait "$SERVER" 2>/dev/null || true
rm -rf /tmp/smoke
SMOKE

VOLUME ["/data"]

# No `EXPOSE`, and no default that binds anything. The default command prints help.
# `manicule serve --transport stdio` opens no socket. HTTP mode serves the API on
# `security.transport.port`; publishing it is an operator's decision, and docs/deployment.md
# §4 says what it requires of you.
ENTRYPOINT ["manicule"]
CMD ["--help"]
