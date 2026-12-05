"""Conformance suites: the obligations an implementation must meet, as runnable checks.

Shipped rather than kept in the test tree, so a third-party plugin can be held to the same
standard as a built-in one with an import instead of a copied file.

Every check here corresponds to a promise made in :mod:`manicule.core.protocols` — or, for the
last two, in :mod:`manicule.config` and by the stores that carry the workspace boundary. A
promise in a docstring is a hope; the same promise with a function that fails when it is broken
is a contract.

Checks raise :class:`AssertionError` explicitly rather than using ``assert``, so they keep
working under ``python -O``.
"""

from __future__ import annotations

from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Sequence,
)
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING
from urllib.parse import urlsplit, urlunsplit

from manicule.core.anchors import Unlocated
from manicule.core.content import (
    LEGACY_PUBLICATION,
    Chunk,
    Document,
    DocumentStatus,
    ParsedBlock,
    RawDocument,
)
from manicule.core.embedding import (
    VECTOR_CHECKSUM_VERSION,
    EmbedFingerprint,
    Pooling,
    Vector,
    VectorIntegrity,
    VectorState,
    embedding_input_identity,
    vector_checksum,
)
from manicule.core.errors import ContextOverflowError, FingerprintMismatchError, ManiculeError
from manicule.core.ids import vector_id
from manicule.core.organization import ChunkRelationType, CitationState, CollectionRule
from manicule.core.protocols import (
    AdoptingVectorStore,
    Chunker,
    ChunkRelationStore,
    CollectionStore,
    Connector,
    DocStore,
    Embedder,
    Middleware,
    Parser,
    RetrievalStage,
    TagStore,
    TrashStore,
    VectorStore,
    VersionStore,
    read_blocks,
)
from manicule.core.readers import admits
from manicule.core.retrieval import Candidate, Query

if TYPE_CHECKING:  # pragma: no cover - imported for typing only, never at run time
    from manicule.config.settings import Settings


@asynccontextmanager
async def closing[T](iterator: AsyncIterator[T]) -> AsyncGenerator[AsyncIterator[T]]:
    """Consume an async iterator and close it deterministically if it can be closed.

    An async *generator* suspended at a ``yield`` holds whatever it had open — a database
    session, a file, an HTTP response — until it is finalized. Drained bare, that finalization
    happens at garbage-collection time through the event loop's async-generator hook, possibly
    after the loop it belongs to has closed. That is a resource leak at best and an
    interpreter crash at worst; it has been observed to segfault CPython 3.13.

    :func:`contextlib.aclosing` is the standard answer but requires an ``AsyncGenerator``,
    while every protocol in :mod:`manicule.core.protocols` declares the wider
    ``AsyncIterator`` — deliberately, so an implementation is free to return a hand-written
    iterator. This closes what can be closed and leaves the rest alone, so the protocol does
    not have to narrow.
    """
    try:
        yield iterator
    finally:
        aclose = getattr(iterator, "aclose", None)
        if aclose is not None:
            await aclose()


def _fail(message: str) -> None:
    raise AssertionError(message)


def _require(condition: object, message: str) -> None:
    if not condition:
        _fail(message)


def _normalize(text: str) -> str:
    """Collapse whitespace, which parsers legitimately reflow."""
    return " ".join(text.split())


# --- protocol shape ---------------------------------------------------------------------


def assert_protocol_signatures(implementation: object, protocol: type) -> None:
    """Check that an implementation's method *signatures* match the protocol's.

    ``@runtime_checkable`` deliberately checks only that attributes exist — never their
    signatures — so ``isinstance(store, DocStore)`` returns ``True`` for an implementation
    whose parameter is called ``text_query`` where the protocol says ``text``. The mismatch
    surfaces at the first keyword call, which may be in a caller written months later, and the
    ``isinstance`` check that was supposed to catch it reported success the whole time.

    This is what makes a structural protocol safe to rely on: every method the protocol
    declares must exist, be callable, and accept the same parameters in the same order under
    the same names. An implementation may add parameters the protocol does not have, provided
    they have defaults — a caller working from the protocol will never pass them.

    Args:
        implementation: The object or class under test.
        protocol: The :class:`typing.Protocol` it claims to satisfy.

    Raises:
        AssertionError: A method is missing, is not callable, or has a different signature.
    """
    import inspect  # noqa: PLC0415 - only this check needs it

    for name, declared in vars(protocol).items():
        if name.startswith("_") or not inspect.isfunction(declared):
            continue

        found = getattr(implementation, name, None)
        _require(found is not None, f"{protocol.__name__}.{name} is not implemented")
        _require(callable(found), f"{protocol.__name__}.{name} is not callable")

        expected = _parameters(inspect.signature(declared))
        actual = _parameters(inspect.signature(found))  # pyright: ignore[reportArgumentType] - callable, checked above

        _require(
            actual[: len(expected)] == expected,
            f"{protocol.__name__}.{name} takes {expected} but the implementation takes "
            f"{actual}. isinstance() cannot see this: @runtime_checkable checks that the "
            f"attribute exists, not what it accepts, so a keyword call fails at run time "
            f"against a check that passed",
        )
        for extra in actual[len(expected) :]:
            _require(
                extra.endswith("="),
                f"{protocol.__name__}.{name} has an extra required parameter {extra!r}; a "
                f"caller working from the protocol will never pass it",
            )


def _parameters(signature: object) -> list[str]:
    """Parameter names in order, with ``=`` appended to those carrying a default.

    ``self`` is dropped: it is present on the protocol's unbound function and absent from a
    bound method, and the difference says nothing about compatibility.
    """
    import inspect  # noqa: PLC0415

    if not isinstance(signature, inspect.Signature):  # pragma: no cover - defensive
        return []
    names: list[str] = []
    for parameter in signature.parameters.values():
        if parameter.name == "self":
            continue
        suffix = "=" if parameter.default is not inspect.Parameter.empty else ""
        names.append(f"{parameter.name}{suffix}")
    return names


# --- parsers ---------------------------------------------------------------------------


async def assert_parser_contract(parser: Parser, raw: RawDocument) -> list[ParsedBlock]:
    """Check a parser's promises against one document, and return what it produced.

    Verifies the round-trip obligation: resolving each block's anchor returns the text the
    block claims. This is the check that stops citations pointing at places that do not
    exist — the failure mode is not a crash but a plausible wrong number, so it has to be
    tested rather than reviewed.
    """
    _require(parser.media_types, "parser declares no media types, so nothing routes to it")

    blocks = await read_blocks(parser, raw)

    for index, block in enumerate(blocks):
        where = f"block {index}"
        _require(block.text, f"{where}: empty text; a block with no text is not a block")

        resolved = await parser.resolve(block.anchor, raw)

        if isinstance(block.anchor, Unlocated):
            _require(
                resolved is None,
                f"{where}: the anchor is Unlocated but resolve() returned text, so the "
                f"anchor claims less than the parser knows",
            )
            _require(block.anchor.reason, f"{where}: Unlocated without a reason")
            continue

        _require(
            resolved is not None,
            f"{where}: anchor {block.anchor!r} does not resolve. An anchor that cannot be "
            f"resolved is a citation that cannot be checked; emit Unlocated instead",
        )
        _require(
            _normalize(block.text) in _normalize(resolved or ""),
            f"{where}: the anchor resolves to text the block does not claim.\n"
            f"  block:    {block.text[:120]!r}\n"
            f"  resolved: {(resolved or '')[:120]!r}",
        )

    return blocks


# --- chunkers --------------------------------------------------------------------------


def assert_chunker_contract(
    chunker: Chunker,
    document: Document,
    blocks: Iterable[ParsedBlock],
    embedder: Embedder | None = None,
) -> list[Chunk]:
    """Check a chunker's promises, and return what it produced.

    Pass ``embedder`` to also check the budget: a chunk budget above the embedder's
    effective sequence length is silently truncated at embed time, and the chunk is then
    indexed as its opening tokens while still claiming all of its text.
    """
    block_list = list(blocks)

    if embedder is not None:
        limit = embedder.fingerprint.max_sequence_length
        _require(
            chunker.fingerprint.max_tokens <= limit,
            f"chunk budget is {chunker.fingerprint.max_tokens} tokens but the embedder "
            f"attends to {limit}. Everything past the limit is dropped without an error, so "
            f"the chunk would claim text the index never saw",
        )
        _require(
            chunker.fingerprint.tokenizer_id == embedder.fingerprint.tokenizer_id,
            f"the chunker counts tokens with {chunker.fingerprint.tokenizer_id!r} and the "
            f"embedder uses {embedder.fingerprint.tokenizer_id!r}. A budget measured with "
            f"the wrong vocabulary is not a budget",
        )

    chunks = chunker.chunk(document, block_list)

    seen: set[str] = set()
    for position, chunk in enumerate(chunks):
        where = f"chunk {position}"
        _require(chunk.document_id == document.id, f"{where}: belongs to a different document")
        _require(chunk.text, f"{where}: empty text")
        _require(chunk.id not in seen, f"{where}: duplicate id {chunk.id!r}")
        seen.add(chunk.id)
        _require(
            chunk.position == position,
            f"{where}: position is {chunk.position}, breaking document order",
        )
        _require(
            _normalize(chunk.text) in _normalize(chunk.embed_text),
            f"{where}: embed_text does not contain text. embed_text carries the heading "
            f"breadcrumb *and* the text; dropping the text embeds the scaffolding alone",
        )
        _require(
            chunk.token_count > 0,
            f"{where}: token_count is 0, so context fitting cannot account for it",
        )

    if any(block.text.strip() for block in block_list):
        _require(chunks, "blocks with text produced no chunks")
    return chunks


# --- embedders -------------------------------------------------------------------------


async def assert_embedder_contract(embedder: Embedder, texts: Sequence[str] | None = None) -> None:
    """Check that an embedder's output matches the identity it advertises.

    The dimension is taken from the embedder, never assumed here. That is the point: a check
    that knew the number would be a second place for it to be wrong.
    """
    sample = list(texts) if texts is not None else ["the first text", "a second, longer one"]
    fingerprint = embedder.fingerprint

    _require(fingerprint.dimension > 0, "fingerprint.dimension must be positive")
    _require(fingerprint.model_id, "fingerprint.model_id must identify the model")

    vectors = await embedder.embed(sample)
    _require(
        len(vectors) == len(sample),
        f"embed() returned {len(vectors)} vectors for {len(sample)} texts",
    )
    for index, vector in enumerate(vectors):
        _require(
            len(vector) == fingerprint.dimension,
            f"vector {index} has {len(vector)} dimensions, but the fingerprint says "
            f"{fingerprint.dimension}. The fingerprint is what the index is built against, "
            f"so a disagreement here corrupts every later search",
        )

    empty = await embedder.embed([])
    _require(list(empty) == [], "embed([]) must return an empty list, not a batch of nothing")


async def assert_refuses_oversized_chunks(
    embed_batch: Callable[[Sequence[Chunk]], Awaitable[object]], embedder: Embedder
) -> None:
    """Check that a path which embeds stored chunks refuses ones the model cannot read.

    Aimed squarely at **re-embed**, which is where this goes wrong. Re-embedding reads
    stored ``embed_text`` and does not re-chunk, so the chunker's own budget refusal never
    runs. If the model is later reconfigured to a shorter sequence length — a different
    checkpoint, an edited config, a changed backend default — the embedding fingerprint is
    unchanged, no comparison fires, and every oversized chunk is silently truncated into a
    vector claiming text it never saw. Across a corpus, in one command, with no error.

    Pass the function that embeds a batch of stored chunks. It must call
    :func:`manicule.core.embedding.require_within_context` — or do the equivalent check
    itself — before handing anything to the model.

    Args:
        embed_batch: The path under test. Called with one chunk that does not fit.
        embedder: Whose ``max_sequence_length`` the chunk is built to exceed.
    """
    limit = embedder.fingerprint.max_sequence_length
    oversized = Chunk(
        id="oversized-by-one",
        document_id="doc",
        text="x",
        embed_text="x",
        anchor=Unlocated(reason="synthetic chunk for a contract check"),
        position=0,
        token_count=limit + 1,
    )

    try:
        await embed_batch([oversized])
    except ContextOverflowError:
        return
    _fail(
        f"a chunk of {limit + 1} tokens was embedded by a model that reads {limit}. "
        f"Everything past the limit is dropped without an error, so the stored vector "
        f"describes an opening fragment while the chunk still claims all of its text. "
        f"Call require_within_context() before embedding stored chunks"
    )


# --- vector stores ---------------------------------------------------------------------


async def assert_vector_store_is_dimension_agnostic(
    make_store: Callable[[], VectorStore], chunks: Sequence[Chunk]
) -> None:
    """Check that a store works at whatever dimension the embedder happens to report.

    Run at two deliberately unusual dimensions. Any implementation carrying a hardcoded
    dimension — in a schema, a buffer size, an assertion — fails at least one of them, which
    turns "never hardcode the dimension" from an instruction into something the build
    enforces.
    """
    for dimension in (7, 13):
        fingerprint = _fingerprint(dimension)
        store = make_store()
        await store.ensure_ready(fingerprint)

        stored = await store.fingerprint()
        _require(
            stored is not None and stored.matches(fingerprint),
            f"the store did not record the fingerprint it was prepared with at d={dimension}",
        )

        vectors: list[Vector] = [[float(i)] * dimension for i, _ in enumerate(chunks)]
        await store.upsert(list(chunks), vectors)
        _require(
            await store.count() == len(chunks),
            f"the store holds the wrong number of vectors at d={dimension}",
        )

        results = await store.search([0.0] * dimension, k=len(chunks))
        _require(results, f"search returned nothing at d={dimension}")
        _require(
            all(result.chunk.text for result in results),
            "search must return Candidates carrying the chunk, not bare ids: a reranker "
            "cannot score an id, and refetching per stage turns one query into N",
        )


async def assert_vector_store_ranks_best_first(
    make_store: Callable[[], VectorStore], chunks: Sequence[Chunk]
) -> None:
    """Check that a search returns the nearest rows, all of them, best first, at any depth.

    The dense leg stops widening a search at the first row under its similarity floor. That is
    only sound if everything a wider search would add ranks below that row; a store that returns
    rows in another order, or leaves a nearer one out, silently loses results. Give it between a
    dozen and 64 chunks, and a store configured to search exactly: an approximate or quantized
    search may miss a neighbor, which is its recall setting rather than a defect here.
    """
    dimension = 64
    _require(
        12 <= len(chunks) <= dimension,  # noqa: PLR2004 - a dozen, so that a quarter is several
        f"ranking is judged on between a dozen and {dimension} chunks",
    )
    store = make_store()
    await store.ensure_ready(_fingerprint(dimension))
    # Row ``n`` differs from the query in the sign of ``n`` components, so each is strictly
    # further than the one before. Every vector is exactly unit length in binary floating point,
    # so no store's normalization or rounding can move one and the expected ranking is exact.
    component = 0.125
    vectors: list[Vector] = [
        [-component] * turned + [component] * (dimension - turned) for turned in range(len(chunks))
    ]
    await store.upsert(list(chunks), vectors)

    expected = [chunk.id for chunk in chunks]
    for depth in (len(chunks) // 4, len(chunks)):
        found = await store.search([component] * dimension, k=depth)
        scores = [result.score for result in found]
        _require(scores == sorted(scores, reverse=True), "search must return rows best first")
        _require(
            [result.chunk.id for result in found] == expected[:depth],
            f"a search for {depth} rows must return every nearest row, in order",
        )


async def assert_vector_store_rejects_foreign_vectors(
    make_store: Callable[[], VectorStore],
) -> None:
    """Check that a store refuses vectors from a different model.

    Including a different model of the *same* dimension, which is the case a size check
    misses and the one that quietly ruins retrieval: the writes succeed, the searches
    return, and every answer is drawn from a space the query does not live in.
    """
    store = make_store()
    await store.ensure_ready(_fingerprint(8, model_id="model-a"))

    try:
        await store.ensure_ready(_fingerprint(8, model_id="model-b"))
    except FingerprintMismatchError:
        return
    _fail(
        "the store accepted a second model with the same dimension. Vectors from two models "
        "are not comparable, and nothing downstream can detect that they were mixed"
    )


async def assert_vector_store_records_vector_checksums(
    make_store: Callable[[], VectorStore], chunks: Sequence[Chunk]
) -> None:
    """Check that a store records a checksum over the numbers it actually persists.

    Every provenance check a vector store makes compares a row against *metadata* — its
    recorded embedding input, its fingerprint, its dimension, its publication. A bit flip that
    turns one finite component into another finite component leaves all of that intact, so
    without a checksum there is nothing in the row for the corruption to disagree with, and the
    damaged vector is reused and ranked forever.

    Run against every store manicule ships and any store a plugin contributes, because the
    guarantee belongs to the *backend*: a store that wrote no checksum would report
    :attr:`~manicule.core.embedding.VectorIntegrity.UNVERIFIED` for a row it had just written,
    and the whole publication fence downstream would then refuse it.

    Two cases, and the second is the one a store that hashes the wrong thing fails:

    1. **A row just written verifies.** The store recorded a checksum and recomputing it from
       what was read back matches.
    2. **It verifies for a vector that is not already unit length.** A store that hashed the
       *argument* rather than the canonical values it persists would pass the first case,
       because a one-hot vector needs no normalization, and fail here — which is exactly the
       shape of the bug, since real embedders return vectors a hair off unit length.
    """
    fingerprint = _fingerprint(8)
    store = make_store()
    await store.ensure_ready(fingerprint)
    if not chunks:  # pragma: no cover - the caller supplies a fixture with enough
        _fail("this check needs at least one chunk")
    stored = chunks[0]

    await store.upsert([stored], [[1.0 if column == 0 else 0.0 for column in range(8)]])
    verdict = (await store.stored_vectors([stored]))[stored.id]
    _require(
        verdict.integrity is VectorIntegrity.VERIFIED,
        f"the store read back a row it had just written as {verdict.integrity.value!r} rather "
        f"than verified. A newly written row must record a checksum over the numbers it "
        f"persists, or nothing downstream can tell a corrupted vector from a correct one",
    )

    await store.upsert([stored], [[3.0, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    rescaled = (await store.stored_vectors([stored]))[stored.id]
    _require(
        rescaled.integrity is VectorIntegrity.VERIFIED,
        f"the store read back a rescaled vector as {rescaled.integrity.value!r}. The checksum "
        f"has to be taken *after* whatever normalization and float32 conversion storage "
        f"performs — hashing the caller's argument produces a digest that no readback can "
        f"ever match, and every row then looks corrupt",
    )


async def assert_vector_store_adopts_rows_verbatim(
    make_store: Callable[[], AdoptingVectorStore], chunks: Sequence[Chunk]
) -> None:
    """Check that a store taking another backend's rows carries them rather than rebuilding them.

    :class:`~manicule.core.protocols.AdoptingVectorStore` is how a corpus moves between backends
    without a corpus-sized forward pass, and the whole value of it rests on one property: what
    comes out is what went in. Run against every store that claims the capability, because the
    guarantee belongs to the backend — a store that rebuilt the row from its ``chunk_json`` on
    the way past would satisfy every *shape* a migration checks and still quietly change the
    corpus.

    Three cases, and the third is the one that matters most:

    1. **The row arrives.** A search finds the adopted chunk, so the vector is queryable rather
       than merely stored.
    2. **The identity is carried, not recomputed.** ``embed_identity`` is derived from the
       configured ``embed_text`` middleware, so a store that recomputed it would produce a
       different value on an installation whose middleware had moved since the rows were
       written — and every reuse lookup would then miss, re-embedding a corpus that had just
       been migrated precisely to avoid that.
    3. **A checksum that does not describe its vector is refused, not refreshed.** This is the
       one a plausible implementation gets wrong. Hashing the incoming vector is the obvious
       thing to do and it is what turns a damaged row into a verified one: the digest then
       describes the damage, and the integrity check that exists to notice reports the corpus
       as healthy forever.
    """
    fingerprint = _fingerprint(8)
    store = make_store()
    await store.ensure_ready(fingerprint)
    if not chunks:  # pragma: no cover - the caller supplies a fixture with enough
        _fail("this check needs at least one chunk")
    chunk = chunks[0]
    # One-hot, and that is load-bearing rather than lazy: its norm is exactly 1, so a backend
    # that re-normalizes on write (a cosine collection does) writes back exactly what it was
    # given. A vector a hair off unit length would move by an ulp on some implementations and
    # not others, which would make this suite fail by platform rather than by defect.
    vector = [1.0 if column == 0 else 0.0 for column in range(8)]
    recorded = embedding_input_identity(
        chunk.embed_text, document_id=chunk.document_id, embed=fingerprint, middleware=()
    )

    def row(*, identity: str, values: Sequence[float], checksum: str) -> dict[str, object]:
        return {
            "id": vector_id(LEGACY_PUBLICATION, chunk.id),
            "chunk_id": chunk.id,
            "publication_id": LEGACY_PUBLICATION,
            "document_id": chunk.document_id,
            "kind": chunk.kind.value,
            "lang": chunk.lang,
            "position": chunk.position,
            "chunk_json": chunk.model_dump_json(),
            "embed_identity": identity,
            "vector_checksum": checksum,
            "vector_checksum_version": VECTOR_CHECKSUM_VERSION,
            "vector": list(values),
        }

    written = await store.adopt_rows(
        [row(identity=recorded, values=vector, checksum=vector_checksum(vector))]
    )
    _require(
        written == 1,
        f"the store reported adopting {written} row(s) when it was given one. The count is what "
        f"a migration reports against the source, so a store that miscounts makes a short copy "
        f"indistinguishable from a complete one",
    )

    found = await store.search(vector, 1)
    _require(
        bool(found) and found[0].chunk.id == chunk.id,
        "a search did not find the chunk whose row was adopted. An adopted row has to be "
        "queryable, not merely present: a store that accepted the write and indexed nothing "
        "would report a faithful migration and serve an empty corpus",
    )
    verdict = (await store.stored_vectors([chunk]))[chunk.id]
    _require(
        verdict.state is VectorState.READABLE and verdict.integrity is VectorIntegrity.VERIFIED,
        f"the store read an adopted row back as {verdict.state.value}/"
        f"{verdict.integrity.value}. Its vector, identity and checksum were consistent when "
        f"they were handed over, so anything else means the store altered one of them",
    )

    await store.adopt_rows(
        [
            row(
                identity="not-an-identity-this-store-derives",
                values=vector,
                checksum=vector_checksum(vector),
            )
        ]
    )
    foreign = (await store.stored_vectors([chunk]))[chunk.id]
    _require(
        foreign.state is VectorState.STALE,
        f"a row carrying an embedding identity this store would never derive read back as "
        f"{foreign.state.value!r} rather than stale, so the store recomputed the identity "
        f"instead of carrying the one it was given. That is invisible until an installation "
        f"whose embed_text middleware has changed migrates, and then every reuse lookup misses "
        f"and the corpus it just moved to avoid re-embedding is re-embedded",
    )

    # Rotated rather than rescaled, and that distinction is the test working. A backend whose
    # distance is cosine may normalize on write — Qdrant does — so a vector damaged by scaling
    # one component is a vector the store legitimately restores, and the checksum then matches
    # for an honest reason. A different *direction* of the same length is damage no
    # normalization can undo, which is what makes a store that rehashes fail here.
    rotated = [0.0, 1.0, *([0.0] * 6)]
    await store.adopt_rows(
        [row(identity=recorded, values=rotated, checksum=vector_checksum(vector))]
    )
    damaged = (await store.stored_vectors([chunk]))[chunk.id]
    _require(
        damaged.integrity is not VectorIntegrity.VERIFIED,
        "the store read back a row whose recorded checksum does not describe its vector as "
        "verified. It recomputed the digest over what it was given instead of carrying the one "
        "the source recorded — which certifies the damage rather than preserving the evidence "
        "of it, and is the single failure this capability exists to avoid",
    )


async def assert_vector_store_reuses_by_embedding_input(
    make_store: Callable[[], VectorStore], chunks: Sequence[Chunk]
) -> None:
    """Check that a store answers reuse on the embedding input, not on the chunk id.

    The reuse decision is what stops a corpus-wide re-parse costing a corpus-wide re-embed, and
    it is a *storage* guarantee: the pipeline asks a store what it holds and believes the
    answer. A backend that answered on chunk id alone would preserve a stale vector under
    current chunk text — the one failure this whole path exists to prevent — and it would do it
    invisibly, because every write succeeds and every search returns.

    So this is run against every store manicule ships, and against any store a plugin
    contributes. Six cases, each of which a plausible wrong implementation gets wrong:

    1. **An unchanged chunk is readable**, and comes back with the vector that was stored.
    2. **A chunk whose ``embed_text`` changed while its id did not is stale.** The case an
       id-keyed implementation gets wrong, and the reason the store is asked about chunks
       rather than about ids.
    3. **A chunk that moved position, with neither text nor embedding input changed, is
       readable.** Position is not part of the embedding input and must not invalidate.
    4. **A chunk refiled under a new id, with the same embedding input, is readable.** The
       other direction of the same mistake, and the one a store passes case 3 without having:
       a chunk id carries its position, so inserting one paragraph renames every chunk below
       it. A store that only ever looks a row up by id re-embeds all of them.
    5. **A chunk with no row at all is absent**, rather than missing from the answer. The
       answer is total: one verdict per chunk asked about.
    6. **Every verdict that is not readable carries no vector.** A caller that reads
       ``verdict.vector`` without checking the state must get nothing rather than something.
    """
    fingerprint = _fingerprint(8)
    store = make_store()
    await store.ensure_ready(fingerprint)

    needed = 3
    original = list(chunks[:needed])
    if len(original) < needed:  # pragma: no cover - the caller supplies a fixture with enough
        _fail("this check needs at least three chunks to move one and leave two alone")
    # One-hot, so every vector is already unit length and a store that L2-normalizes on write
    # and one that does not both hand back exactly what they were given. The comparison below
    # is then about reuse rather than about which store normalizes where.
    vectors: list[Vector] = [
        [1.0 if column == row else 0.0 for column in range(8)] for row in range(len(original))
    ]
    await store.upsert(original, vectors)

    unchanged, rewritten, moved = original
    rewritten = rewritten.model_copy(update={"embed_text": f"Somewhere else > {rewritten.text}"})
    moved = moved.model_copy(update={"position": moved.position + 100})
    refiled = moved.model_copy(update={"id": f"{moved.id}-refiled"})
    never_stored = unchanged.model_copy(
        update={
            "id": f"{unchanged.id}-absent",
            "text": "never stored",
            "embed_text": "never stored",
        }
    )

    asked = [unchanged, rewritten, moved, refiled, never_stored]
    verdicts = await store.stored_vectors(asked)
    _require(
        set(verdicts) == {chunk.id for chunk in asked},
        "the store answered about a different set of chunks than it was asked about. The "
        "answer is total — one verdict per chunk — so a caller never has to guess what a "
        "missing key meant",
    )

    _require(
        verdicts[unchanged.id].state is VectorState.READABLE,
        "the store would not reuse the vector of a chunk nothing about which changed. Every "
        "re-parse of an unchanged document then costs a full re-embed of it",
    )
    _require(
        list(verdicts[unchanged.id].vector) == list(vectors[0]),
        "the store returned a vector that is not the one it was given to store. A reused "
        "vector that is not the stored vector is a silently different index",
    )
    _require(
        verdicts[rewritten.id].state is VectorState.STALE,
        "the store offered a stored vector for a chunk whose embed_text had changed. A chunk "
        "id is derived from `text` and the vector is produced from `embed_text`, so an id "
        "surviving is not evidence the embedded string did — this is the reuse that keeps a "
        "stale vector under current chunk text",
    )
    _require(
        verdicts[moved.id].state is VectorState.READABLE,
        "the store refused to reuse the vector of a chunk that only moved position. Position "
        "is not part of the embedding input, so a document whose sections were reordered "
        "would re-embed in full for no change to any embedded string",
    )
    _require(
        verdicts[refiled.id].state is VectorState.READABLE,
        "the store found nothing for a chunk whose embedding input it holds a vector for, "
        "because that vector is filed under the id the chunk used to have. A chunk id carries "
        "its position, so one inserted paragraph renames every chunk below it — and a store "
        "that only looks a row up by id re-embeds a document that moved nothing the model "
        "would see",
    )
    _require(
        verdicts[never_stored.id].state is VectorState.ABSENT,
        "the store claimed to hold something for a chunk it has never been given",
    )
    _require(
        all(
            not verdict.vector
            for verdict in verdicts.values()
            if verdict.state is not VectorState.READABLE
        ),
        "the store returned a vector alongside a verdict that says it must not be used. A "
        "caller that reads the vector without reading the state then embeds nothing and "
        "stores the wrong thing",
    )


def _fingerprint(dimension: int, model_id: str = "test/model") -> EmbedFingerprint:
    return EmbedFingerprint(
        model_id=model_id,
        dimension=dimension,
        pooling=Pooling.MEAN,
        normalized=True,
        tokenizer_id="test/tokenizer",
        max_sequence_length=512,
    )


# --- retrieval stages ------------------------------------------------------------------


async def assert_retrieval_stage_contract(
    stage: RetrievalStage, query: Query, candidates: Sequence[Candidate]
) -> list[Candidate]:
    """Check that a stage is a stage: candidates in, candidates out, input untouched.

    Uniformity is what lets the evaluation harness compare pipelines by configuration. A
    stage that mutates its input makes the pipeline order-dependent, and an order-dependent
    pipeline cannot be compared with another one.
    """
    _require(stage.name, "stage has no name, so configuration cannot select it")

    given = list(candidates)
    before = [candidate.model_copy(deep=True) for candidate in given]
    produced = await stage.run(query, given)

    _require(
        produced is not given,
        f"stage {stage.name!r} returned the very list it was given; a stage produces a new "
        f"list, so that a pipeline can be replayed stage by stage",
    )
    _require(
        given == before,
        f"stage {stage.name!r} mutated the candidates it was given; return new ones instead",
    )
    for candidate in produced:
        _require(candidate.chunk.id, f"stage {stage.name!r} produced a candidate with no chunk id")
    return produced


# --- connectors ------------------------------------------------------------------------


async def assert_connector_contract(connector: Connector) -> None:
    """Check the four things every connector must do, including the two easy to skip.

    ``reconcile`` is part of the protocol because incremental sync cannot detect deletions.
    A connector returning nothing from it is claiming its source has no documents, which
    would delete the lot — so it must yield what exists, and this check makes an omission
    visible rather than catastrophic.

    ``watermark`` is the other one, and its failure is quieter still: see
    :func:`_assert_watermark_survives_abandonment`.
    """
    _require(connector.name, "connector has no name")

    await _assert_watermark_survives_abandonment(connector)

    async with closing(connector.discover(None)) as discovered_iter:
        discovered = [doc async for doc in discovered_iter]
    for doc in discovered:
        _require(doc.ref.source_id, "a discovered document has no source id")
        _require(doc.ref.uri, "a discovered document has no uri")

    if discovered:
        raw = await connector.fetch(discovered[0].ref)
        _require(
            raw.source_id == discovered[0].ref.source_id,
            "fetch() returned a document with a different source id than it was asked for",
        )
        _require(raw.media_type, "the fetched document has no media type")

    async with closing(connector.reconcile()) as reconcile_iter:
        reconciled = {source_id async for source_id in reconcile_iter}
    missing = {doc.ref.source_id for doc in discovered} - reconciled
    _require(
        not missing,
        f"reconcile() omitted {sorted(missing)}, which discover() had just returned. "
        f"Reconciliation drives deletion, so anything it omits is deleted from the index",
    )


async def _assert_watermark_survives_abandonment(connector: Connector) -> None:
    """Check that an abandoned enumeration does not move the watermark.

    The failure this exists to catch is a connector that advances its watermark **as it
    yields** rather than when the enumeration completes. Nothing about that looks wrong: every
    document it produced is correct, the run reports success, and the watermark it offers is a
    real position in the source. But if the run was interrupted — cancellation, an error three
    documents later, a bounded queue that was never drained — that position is *past* documents
    the caller never received. The next sync starts from it, so those documents are never
    enumerated again. Not delayed: permanently invisible, with nothing raised and nothing to
    notice, until somebody searches for something that has been in the source the whole time.

    So: take one document, abandon the stream, and require that the watermark has not moved.
    ``None`` passes, because a connector offering nothing is offering nothing wrong; what fails
    is a watermark that advanced on the strength of a walk that did not finish.

    A source with no documents at all is skipped rather than passed — there is nothing an
    abandoned enumeration could have been abandoned part-way through.

    **This is one of two checks on the same guarantee, and it is not redundant with the other.**
    The ingest pipeline separately refuses to persist a watermark after a run that did not
    finish. That gate fires on a run which has already gone wrong; this one fires on a run where
    nothing went wrong at all, which is the only kind anyone looks at. A connector can pass this
    check and still lose documents through a caller that ignores the other. Deleting either
    restores the same failure — documents in the source, enumerated once, in no index,
    permanently.
    """
    before = connector.watermark

    async with closing(connector.discover(None)) as stream:
        try:
            await anext(stream)
        except StopAsyncIteration:
            return

    after = connector.watermark
    _require(
        after is None or after == before,
        f"the watermark moved to {after!r} after an enumeration that was abandoned after one "
        f"document. A watermark advanced by a walk that did not finish is a position past "
        f"documents nobody received: the next sync starts there and never sees them again, "
        f"with no error and nothing to notice. Advance it when the enumeration completes, and "
        f"leave the caller to decide whether the run was clean",
    )


# --- middleware ------------------------------------------------------------------------


async def assert_middleware_contract(
    middleware: Middleware,
    document: Document,
    chunks: Sequence[Chunk],
    blocks: Sequence[ParsedBlock] | None = None,
) -> list[Chunk]:
    """Check that a middleware leaves ``Chunk.text`` alone, and returns what it produced.

    This is the check no parser suite can perform. :func:`assert_parser_contract` verifies
    that resolving a chunk's anchor returns the text the chunk claims — but it runs against
    the parser, before any middleware exists. A hook that rewrites ``text`` — on a block in
    ``after_parse`` or a chunk in ``after_chunk``, which are the same corruption — breaks that
    correspondence *afterwards*, so every parser in the project still passes while the
    corpus grows citations quoting text no source document contains.

    ``embed_text`` is deliberately not checked for equality: rewriting it is the reason
    ``after_chunk`` exists. What is checked is that a middleware which rewrites it says so,
    because the ingest pipeline folds that declaration into the chunk fingerprint and a
    silent mutation produces a corpus no fingerprint describes.

    Args:
        middleware: The implementation under test.
        document: Passed through to the hook.
        chunks: Input chunks. Give at least one with a non-trivial ``text``.
        blocks: Input blocks for the ``after_parse`` hook. Optional only because a
            middleware may not implement it; pass them whenever it does.

    Returns:
        The chunks the middleware returned, so a caller can make further assertions.
    """
    _require(chunks, "assert_middleware_contract needs at least one chunk to have an opinion")

    if blocks:
        before_blocks = [block.text for block in blocks]
        returned_blocks = await middleware.after_parse(document, list(blocks))
        for index, block in enumerate(returned_blocks):
            if index < len(before_blocks) and block.text != before_blocks[index]:
                _fail(
                    f"middleware {middleware.name!r} rewrote ParsedBlock.text at index "
                    f"{index}. Block text becomes chunk text, so this corrupts a citation "
                    f"exactly as rewriting Chunk.text does — the block's anchor still points "
                    f"at source text that no longer matches what the block claims. Reshape "
                    f"embed_text in after_chunk instead"
                )

    before = {chunk.id: chunk.text for chunk in chunks}
    before_embed = {chunk.id: chunk.embed_text for chunk in chunks}

    returned = await middleware.after_chunk(document, list(chunks))

    for chunk in returned:
        original = before.get(chunk.id)
        if original is None:
            continue
        if chunk.text != original:
            _fail(
                f"middleware {middleware.name!r} rewrote Chunk.text on {chunk.id!r}. "
                f"text is what a citation displays and what resolving an anchor must "
                f"reproduce, so changing it here breaks the round-trip guarantee after "
                f"every parser test has already passed — the corpus stays internally "
                f"consistent while its citations quote text the source does not contain. "
                f"Rewrite embed_text instead and declare mutates_embedded_text"
            )

    mutated_embed = any(
        chunk.embed_text != before_embed.get(chunk.id, chunk.embed_text) for chunk in returned
    )
    if mutated_embed and not middleware.mutates_embedded_text:
        _fail(
            f"middleware {middleware.name!r} rewrote Chunk.embed_text without declaring "
            f"mutates_embedded_text. That changes every vector while both fingerprint "
            f"refusals pass, because neither fingerprint knows middleware exists. Set "
            f"mutates_embedded_text = True so the pipeline can fold it into the chunk "
            f"fingerprint"
        )

    return returned


# --- the workspace boundary --------------------------------------------------------------


async def assert_pipeline_enforces_scope(
    pipeline: Sequence[RetrievalStage],
    docstore: DocStore,
    query: Query,
    *,
    expect_results: bool = True,
) -> list[Candidate]:
    """Check that no stage of a pipeline emits a chunk the query's scope excludes.

    **This is the check that makes one deliberate omission safe.**
    :data:`manicule.storage.vectors.EXEMPT_FILTER_FIELDS` lets the vector store drop
    ``workspace_ids`` — it has no column for tenancy and will not get one, because copying a
    value into a derived store creates a value that can disagree. The boundary moves to the
    hydrating join inside the dense stage (``docs/retrieval.md`` §4.2) rather than
    disappearing, and "it is enforced somewhere else" is a claim, not a guarantee, until
    something fails when it is not.

    Run it against a fixture that holds what a leak would draw from: chunks of a soft-deleted
    document, chunks of one that is not ``indexed``, and chunks belonging to another
    workspace. A dense stage that searched Lance and skipped the join returns them, ranked and
    plausible, and fails here.

    Every stage's output is checked, not just the last. A stage that emits an out-of-scope
    chunk and a later filter that happens to remove it is a pipeline whose safety depends on
    stage order — and the whole point of a uniform stage is that the order can change.

    Visibility is decided by the store rather than by a list passed in, because the store is
    the thing retrieval will actually consult: ``get_document`` returns ``None`` for a
    document in another workspace or soft-deleted, and the status it reports covers the rest.
    Pass the handle for the workspace the query names.

    **Readers are the fourth exclusion.** When the query carries a reader set
    (:attr:`~manicule.core.retrieval.Filter.readers`), every candidate's document must admit
    it through the gates ``get_document`` returns it carrying. Put a document the reader set
    may not read — live, indexed and in-workspace, so that only its readers exclude it — in
    the fixture, and a stage that skipped the reader half of the join fails here.

    Args:
        pipeline: The stages, in the order the runner would call them.
        docstore: The document store scoped to the query's workspace.
        query: The query to run. Its filter carries the scope being enforced.
        expect_results: Require the pipeline to return something. On by default: a pipeline
            that returns nothing satisfies "returned nothing out of scope" without having
            demonstrated anything, so a fixture with no live in-scope chunk is a check that
            cannot fail. Turn it off only where this runs as a runtime assertion, where an
            empty result is an ordinary outcome.

    Returns:
        The final stage's candidates, so a caller can make further assertions.

    Raises:
        AssertionError: A stage emitted a chunk outside the scope, or the pipeline is empty,
            or it returned nothing while ``expect_results`` was set.
    """
    _require(pipeline, "assert_pipeline_enforces_scope needs at least one stage to run")

    candidates: list[Candidate] = []
    for stage in pipeline:
        candidates = await stage.run(query, list(candidates))
        for candidate in candidates:
            document = await docstore.get_document(candidate.chunk.document_id)
            where = (
                f"stage {stage.name!r} returned chunk {candidate.chunk.id!r} of document "
                f"{candidate.chunk.document_id!r}"
            )
            if document is None:
                _fail(
                    f"{where}, which this store cannot see: it belongs to another workspace "
                    f"or has been soft-deleted. The vector table has no column for either, so "
                    f"a stage that searched it without hydrating through the document store "
                    f"has turned a scoped query into an unscoped one that still looks like it "
                    f"worked"
                )
            elif document.status is not DocumentStatus.INDEXED:
                _fail(
                    f"{where}, whose status is {document.status.value!r} rather than "
                    f"'indexed'. Only an indexed document has chunks whose vectors and text "
                    f"are both current; the rest are visible to the store and must not be "
                    f"visible to a search"
                )
            elif not admits(query.filter.readers, document.access):
                _fail(
                    f"{where}, which the query's reader set may not read. Who may read a "
                    f"document is held on the document and its source in the authoritative "
                    f"store, never in the vector table, so a stage that searched it without "
                    f"hydrating through the reader-aware join has handed a restricted reader a "
                    f"passage they were never meant to see"
                )

    if expect_results:
        _require(
            candidates,
            "the pipeline returned no candidates, so this check passed without seeing one. "
            "Give the fixture at least one live, indexed, in-workspace chunk that the query "
            "matches — otherwise a stage that enforces nothing passes too",
        )
    return candidates


# --- organization --------------------------------------------------------------------------
#
# Five suites for five protocols, and every one of them spends most of its length on the same
# two properties, because those are the two that fail silently. **A write that names something
# outside the workspace is refused, and refused whole** — a partially applied batch reports a
# success it did not have, and the id it dropped is the interesting one. **Deleting a grouping
# never deletes what it grouped** — a cascade pointed one table too far takes a corpus with it,
# and the schema alone cannot say which direction was intended.


async def assert_collection_store_contract(
    store: CollectionStore,
    documents: DocStore,
    *,
    document_ids: Sequence[str],
    foreign_document_id: str | None = None,
) -> None:
    """Check a collection store's promises against two live documents.

    Args:
        store: The implementation under test.
        documents: The document store for the *same* workspace — one object usually satisfies
            both. Used to read a document's source, so the rule check restricts on something
            real, and to prove that deleting a collection leaves its members alone.
        document_ids: At least two live, indexed document ids in that workspace.
        foreign_document_id: A document id this handle must not be able to touch — another
            workspace's, or one that does not exist. Optional only because a caller may not
            have one to hand; pass it whenever you do, because the refusal it checks is the
            one that keeps membership inside a tenant.

    Raises:
        AssertionError: Any promise is broken.
    """
    _require(
        len(document_ids) >= _COLLECTION_SAMPLE,
        "assert_collection_store_contract needs at least two live document ids",
    )
    first, second = document_ids[0], document_ids[1]
    subject = await documents.get_document(first)
    _require(subject is not None, f"document {first!r} is not visible to the document store")

    collection = await store.create_collection("conformance", description="made by the suite")
    _require(collection.id, "create_collection returned a collection with no id")

    try:
        await store.create_collection("conformance")
    except ManiculeError:
        pass
    else:
        _fail(
            "a second collection was created under a name already in use. Two collections "
            "with one name merge two people's sets, and every later lookup by name picks "
            "whichever the query planner returned first"
        )

    found = await store.find_collection("  conformance  ")
    _require(
        found is not None and found.id == collection.id,
        "a name with surrounding whitespace did not find the collection it names. Names are "
        "normalized on the way in, so they must be normalized on the way out too — otherwise "
        "a label typed with a trailing space is a second, invisible collection",
    )

    # Measured either side of the two memberships below, so the assertion is about what those
    # memberships changed rather than about a workspace this suite did not create.
    uncollected_before = await store.count_uncollected()
    loose = len([held for held in (first, second) if not await store.collections_for(held)])

    _require(
        await store.add_to_collection(collection.id, [first, second]) == _COLLECTION_SAMPLE,
        "add_to_collection did not report two new memberships",
    )
    _require(
        await store.count_uncollected() == uncollected_before - loose,
        f"count_uncollected did not fall by the {loose} document(s) that belonged to no "
        f"collection until they were just added to one. It is the complement of membership, "
        f"so a second, separate reading of what membership means is one that can disagree "
        f"with the lists — and the number nobody can check is the one that gets believed",
    )
    _require(
        await store.add_to_collection(collection.id, [first]) == 0,
        "adding the same document twice reported a second membership; membership is a set",
    )

    members = {document.id for document in await store.collection_documents(collection.id)}
    _require(
        {first, second} <= members,
        f"collection_documents returned {sorted(members)}, missing what was just added",
    )
    holding = {held.id for held in await store.collections_for(first)}
    _require(collection.id in holding, "collections_for did not report a collection it is in")

    if foreign_document_id is not None:
        try:
            await store.add_to_collection(collection.id, [second, foreign_document_id])
        except ManiculeError:
            pass
        else:
            _fail(
                f"document {foreign_document_id!r} was added to a collection by a handle that "
                f"cannot see it. Collection membership is the join a search resolves into "
                f"document ids, so an out-of-workspace member is a cross-tenant result with a "
                f"perfectly ordinary explanation"
            )

    _require(
        await store.remove_from_collection(collection.id, [second]) == 1,
        "remove_from_collection did not report the membership it removed",
    )
    remaining = {document.id for document in await store.collection_documents(collection.id)}
    _require(second not in remaining, "a removed document is still a member")

    await _assert_rule_membership(store, subject)
    # The document whose membership was just removed, not the one still holding it. A subject a
    # collection already holds cannot show that the count noticed a *rule*, because it was out
    # of the count either way — which is how the first version of this helper passed against a
    # store that counted only the join table.
    await _assert_uncollected_count(store, await documents.get_document(second))

    await store.delete_collection(collection.id)
    _require(
        await store.get_collection(collection.id) is None, "a deleted collection is still there"
    )
    survivor = await documents.get_document(first)
    _require(
        survivor is not None,
        f"deleting a collection deleted document {first!r}. A collection groups documents; "
        f"the cascade runs to the membership rows and stops there",
    )


_COLLECTION_SAMPLE = 2
"""Two documents: one to keep and one to remove, so removal is distinguishable from emptying."""


async def _assert_rule_membership(store: CollectionStore, subject: Document | None) -> None:
    """Check that a rule-driven collection reports what the rule selects, not a snapshot."""
    if subject is None:  # pragma: no cover - the caller has already required it
        return
    ruled = await store.create_collection(
        "conformance-rule", rule=CollectionRule(sources=frozenset({subject.source}))
    )
    try:
        members = {document.id for document in await store.collection_documents(ruled.id)}
        _require(
            subject.id in members,
            f"a collection ruled on source {subject.source!r} did not contain document "
            f"{subject.id!r}, which has that source and was never added by hand. A rule that "
            f"is stored and not evaluated is a saved query that answers about the day it was "
            f"written",
        )
        holding = {held.id for held in await store.collections_for(subject.id)}
        _require(
            ruled.id in holding,
            "collections_for missed a rule-driven collection. Reporting only manual "
            "memberships makes the two kinds of membership disagree about the same document",
        )
    finally:
        await store.delete_collection(ruled.id)
    await _assert_prefix_membership(store, subject)


async def _assert_uncollected_count(store: CollectionStore, loose: Document | None) -> None:
    """Check that the uncollected count counts *rule* membership, and gives it back.

    The assertion a store can fail while passing every other one here: counting the join table
    alone is a count that is right on a corpus organized by hand and wrong on one organized by
    rule — and wrong in the direction that reports documents as unheld when a scoped search
    finds them perfectly well.

    ``loose`` must be a document **no collection holds**, and the suite passes the one it has
    just removed from the only collection it made. Run against a held document the whole check
    is vacuous: it is out of the count before the rule exists and after, so a store that ignores
    rules entirely produces exactly the numbers a correct one does.
    """
    if loose is None:  # pragma: no cover - the caller has already required it
        return
    _require(
        not await store.collections_for(loose.id),
        f"document {loose.id!r} was expected to belong to no collection, and something in this "
        f"workspace holds it. The uncollected assertions below cannot see a rule take effect on "
        f"a document that was already covered, so they would pass without checking anything",
    )
    before = await store.count_uncollected()
    ruled = await store.create_collection(
        "conformance-uncollected",
        rule=CollectionRule(uri_prefixes=frozenset({_containing_directory(loose.uri)})),
    )
    try:
        _require(
            await store.count_uncollected() < before,
            f"document {loose.id!r} belonged to no collection, a rule was created selecting "
            f"everything under {_containing_directory(loose.uri)!r}, and count_uncollected did "
            f"not move. A count that reads only the membership table reports every rule-driven "
            f"corpus as unorganized — which is the exact state this number exists to tell apart "
            f"from a real one",
        )
    finally:
        await store.delete_collection(ruled.id)
    _require(
        await store.count_uncollected() == before,
        "count_uncollected did not return to what it was once the collection was deleted. "
        "Membership is evaluated rather than stored, so removing the rule removes the "
        "membership; a count that does not come back is counting something it materialized",
    )


_SEPARABLE_SEGMENT = 2
"""Characters a final path segment needs before a prefix can be cut to stop inside it."""


def _containing_directory(uri: str) -> str:
    """The directory ``uri`` sits in, as a prefix.

    Split on the *path component* rather than on the raw string, because the last ``/`` of a
    raw ``file:///doc.md`` is structural: cutting there leaves ``file://``, which names an
    empty host rather than the filesystem root and is refused as a prefix. A document at the
    root of its authority has ``/`` for a parent, and that is a real directory.
    """
    scheme, netloc, path, _, _ = urlsplit(uri)
    parent = path.rsplit("/", 1)[0]
    return urlunsplit((scheme, netloc, f"{parent}/", "", ""))


async def _assert_prefix_membership(store: CollectionStore, subject: Document) -> None:
    """Check that a prefix rule selects by location, and stops at the directory it names.

    Held here rather than only against SQLite because the boundary is the part an
    implementation can get wrong while passing every other assertion in this suite: a plain
    string prefix, or a case-folding one, still reports the subject as a member and differs
    only in what *else* it quietly sweeps up. A store that widens here widens silently.
    """
    directory = _containing_directory(subject.uri)
    ruled = await store.create_collection(
        "conformance-prefix", rule=CollectionRule(uri_prefixes=frozenset({directory}))
    )
    try:
        members = {document.id for document in await store.collection_documents(ruled.id)}
        _require(
            subject.id in members,
            f"a collection ruled on the prefix {directory!r} did not contain document "
            f"{subject.id!r}, whose uri {subject.uri!r} sits under it. Membership by location "
            f"is what lets a document join a collection by arriving rather than by being added",
        )
        holding = {held.id for held in await store.collections_for(subject.id)}
        _require(
            ruled.id in holding,
            "collections_for missed a prefix-ruled collection, so the two directions of "
            "membership disagree about the same document",
        )
    finally:
        await store.delete_collection(ruled.id)

    # The subject's own uri with its last character dropped. That is a *string* prefix of the
    # uri and not a *directory* prefix of it — it stops mid-segment — so a store comparing text
    # without a boundary reports the subject here and is wrong in the widening direction.
    #
    # It only stops mid-segment when there are at least two characters after the final
    # separator, and both shorter cases would make this probe name a real ancestor and fail a
    # *correct* store: a uri ending in ``/`` truncates back to the same directory, and a
    # one-character final segment truncates to the parent. There is no prefix that distinguishes
    # the two implementations for such a subject, so the probe is skipped rather than inverted.
    _, _, final = subject.uri.rpartition("/")
    if len(final) < _SEPARABLE_SEGMENT:
        return
    truncated = subject.uri[:-1]
    widened = await store.create_collection(
        "conformance-prefix-boundary", rule=CollectionRule(uri_prefixes=frozenset({truncated}))
    )
    try:
        swept = {document.id for document in await store.collection_documents(widened.id)}
        _require(
            subject.id not in swept,
            f"a collection ruled on {truncated!r} contained {subject.id!r}, whose uri is "
            f"{subject.uri!r}. That prefix stops in the middle of a path segment, so it names "
            f"a neighboring directory rather than a parent: a prefix has to stop on a "
            f"separator or every collection quietly holds its neighbors' documents",
        )
    finally:
        await store.delete_collection(widened.id)


async def assert_tag_store_contract(
    store: TagStore,
    documents: DocStore,
    *,
    document_id: str,
    foreign_document_id: str | None = None,
) -> None:
    """Check a tag store's promises against one live document.

    Raises:
        AssertionError: Any promise is broken.
    """
    tag = await store.ensure_tag("Conformance", color="#123456")
    again = await store.ensure_tag("  Conformance  ", color="#abcdef")
    _require(
        again.id == tag.id,
        "ensure_tag made a second tag for a name that differs only by whitespace. Tags are "
        "how a corpus is filtered, so a split label halves every answer that uses it",
    )
    _require(
        again.color == tag.color,
        "ensure_tag overwrote an existing tag's color. Applying a label is a repeated "
        "operation, and the last person to type the name should not decide how it looks",
    )

    _require(await store.tag_document(document_id, [tag.id]) == 1, "tag_document applied nothing")
    _require(
        await store.tag_document(document_id, [tag.id]) == 0,
        "applying the same tag twice reported a second application",
    )
    _require(
        {applied.id for applied in await store.tags_for(document_id)} == {tag.id},
        "tags_for did not report the tag just applied",
    )
    tagged = {document.id for document in await store.documents_with_tags([tag.id])}
    _require(document_id in tagged, "documents_with_tags missed a document carrying the tag")

    other = await store.ensure_tag("conformance-second")
    both = {
        document.id
        for document in await store.documents_with_tags([tag.id, other.id], match_all=True)
    }
    _require(
        document_id not in both,
        "match_all returned a document carrying only one of the two tags, so it is a union "
        "wearing an intersection's name",
    )

    try:
        await store.rename_tag(other.id, "Conformance")
    except ManiculeError:
        pass
    else:
        _fail(
            "a tag was renamed onto a name already in use. Nothing merges the two, so the "
            "corpus ends up with one label meaning two things or a unique constraint failing "
            "at the write"
        )

    if foreign_document_id is not None:
        try:
            await store.tag_document(foreign_document_id, [tag.id])
        except ManiculeError:
            pass
        else:
            _fail(
                f"document {foreign_document_id!r} was tagged by a handle that cannot see it, "
                f"which puts another workspace's document into this workspace's filters"
            )

    _require(
        await store.untag_document(document_id, [tag.id]) == 1, "untag_document removed nothing"
    )
    _require(not await store.tags_for(document_id), "an untagged document still reports the tag")

    await store.tag_document(document_id, [other.id])
    await store.delete_tag(other.id)
    _require(await store.get_tag(other.id) is None, "a deleted tag is still there")
    _require(
        not await store.tags_for(document_id),
        "deleting a tag left its applications behind, so a document reports a label that no "
        "longer exists",
    )
    survivor = await documents.get_document(document_id)
    _require(
        survivor is not None,
        f"deleting a tag deleted document {document_id!r}. A tag labels documents; the "
        f"cascade runs to the application rows and stops there",
    )
    await store.delete_tag(tag.id)


async def assert_version_store_contract(
    store: VersionStore, documents: DocStore, *, document: Document
) -> None:
    """Check that history is recorded on a change, and that a stale citation says so.

    ``document`` is written twice, the second time with different bytes, so this needs a
    document the caller is content to have superseded, whose id belongs to the workspace both
    handles serve. Nothing in either protocol writes a version: history is recorded by the
    store, inside the transaction that supersedes a document, which is why this suite reaches
    it through ``upsert_document`` rather than through a verb of its own.

    The part worth having is the last check. A citation into a superseded version must not
    resolve to whatever replaced it: chunk ids are derived from their own text, so the old id
    is *gone* rather than re-pointed, and a store that answered with the current chunk at that
    position would be quoting text the source never had at that citation.

    Raises:
        AssertionError: Any promise is broken.
    """
    stored = await documents.upsert_document(document)
    _require(
        await store.current_version(stored.id) == 1,
        "a document that has never been superseded is on version 1; versions count the states "
        "it has left, and there are none",
    )
    _require(not await store.list_versions(stored.id), "a fresh document already has history")

    superseded = await documents.upsert_document(
        stored.model_copy(update={"content_hash": stored.content_hash + "-next"})
    )
    history = await store.list_versions(superseded.id)
    _require(
        len(history) == 1,
        f"re-ingesting with different bytes recorded {len(history)} versions, not one. A "
        f"document's history is the only record of what a citation used to point at",
    )
    _require(
        history[0].content_hash == stored.content_hash,
        "the version records the incoming content hash rather than the outgoing one. A "
        "version row is the state the document *left*; recording the new one makes the "
        "history describe the present twice and the past never",
    )
    _require(
        await store.current_version(superseded.id) == _SECOND_VERSION,
        "current_version did not advance after a supersession",
    )
    _require(
        await store.get_version(superseded.id, 1) is not None,
        "get_version could not fetch the version list_versions had just returned",
    )

    stale = await store.resolve_citation(superseded.id, "a-chunk-id-that-is-not-stored")
    _require(
        stale.state is CitationState.SUPERSEDED,
        f"a citation into a superseded document resolved as {stale.state.value!r}. It must "
        f"resolve to an absence that names itself: the chunk id was derived from text the "
        f"document no longer contains, so there is nothing correct to return and offering the "
        f"passage that replaced it would be a citation quoting text the source never had",
    )
    _require(stale.chunk is None, "a superseded citation came back carrying a chunk")
    _require(stale.reason, "an unresolved citation must say why it did not resolve")

    unknown = await store.resolve_citation("no-such-document", "no-such-chunk")
    _require(
        unknown.state is CitationState.UNKNOWN,
        "a citation into a document this store cannot see must be 'unknown', not "
        "'superseded' — the second sends somebody to read a history that does not exist",
    )


_SECOND_VERSION = 2
"""One supersession recorded, so the state the document is in now is the second one."""


async def assert_trash_store_contract(
    store: TrashStore, documents: DocStore, *, document_id: str
) -> None:
    """Check that the trash hides a document, keeps it, and gives it back.

    Raises:
        AssertionError: Any promise is broken.
    """
    _require(
        await documents.get_document(document_id) is not None,
        f"document {document_id!r} must be live before it can be thrown away",
    )

    await store.soft_delete_document(document_id)
    _require(
        await documents.get_document(document_id) is None,
        "a soft-deleted document is still visible to the document store, so retrieval will "
        "serve it",
    )

    entries = {entry.document.id: entry for entry in await store.list_trash(grace_s=3600.0)}
    entry = entries.get(document_id)
    _require(entry is not None, f"document {document_id!r} is not in the trash after deleting it")
    if entry is None:  # pragma: no cover - the requirement above has already failed
        return
    _require(
        entry.restorable_until is not None and entry.restorable_until > entry.deleted_at,
        "a trashed document inside its grace period must say when that period ends; the sweep "
        "is what acts on it and a caller cannot see the sweep",
    )

    first_deleted_at = entry.deleted_at
    await store.soft_delete_document(document_id)
    again = {item.document.id: item for item in await store.list_trash(grace_s=3600.0)}
    _require(
        again[document_id].deleted_at == first_deleted_at,
        "a second soft delete moved deleted_at. Reconciliation soft-deletes on every pass over "
        "a source that no longer has the document, so restarting the clock means the grace "
        "period never expires and the sweep never reclaims anything",
    )

    restored = await store.restore_document(document_id)
    _require(restored.restored, f"restore_document refused: {restored.reason}")
    _require(
        not restored.needs_reparse,
        "a restore inside the grace period reported that a re-parse is needed. The chunks were "
        "never removed, so the work is a cleared timestamp and nothing else",
    )
    _require(
        await documents.get_document(document_id) is not None,
        "a restored document is still invisible to the document store",
    )

    twice = await store.restore_document(document_id)
    _require(
        not twice.restored and twice.reason,
        "restoring a document that is not in the trash reported success; the caller cannot "
        "then tell a real restore from a no-op",
    )


async def assert_chunk_relation_store_contract(
    store: ChunkRelationStore,
    *,
    chunk_ids: Sequence[str],
    foreign_chunk_id: str | None = None,
) -> None:
    """Check that an edge is written once and readable from both ends.

    Args:
        store: The implementation under test.
        chunk_ids: At least two live chunk ids in this handle's workspace.
        foreign_chunk_id: A chunk id this handle must not be able to touch.

    Raises:
        AssertionError: Any promise is broken.
    """
    _require(
        len(chunk_ids) >= _RELATION_SAMPLE,
        "assert_chunk_relation_store_contract needs at least two live chunk ids",
    )
    child, parent = chunk_ids[0], chunk_ids[1]

    try:
        await store.relate(child, child, ChunkRelationType.SIBLING)
    except (ValueError, ManiculeError):
        pass
    else:
        _fail("a chunk was related to itself, which the schema's CHECK constraint also forbids")

    await store.relate(child, parent, ChunkRelationType.PARENT)
    await store.relate(child, parent, ChunkRelationType.PARENT)

    from_child = await store.related(child)
    _require(
        len(from_child) == 1,
        f"the same edge written twice produced {len(from_child)} rows; relating is idempotent",
    )
    _require(
        from_child[0].other_than(child) == parent and from_child[0].points_away_from(child),
        "an edge read from its source end lost its direction. For a parent link the two "
        "directions mean opposite things, and a set of neighbors cannot recover which",
    )

    from_parent = await store.related(parent)
    _require(
        len(from_parent) == 1 and not from_parent[0].points_away_from(parent),
        "the edge was not found from its target end. It is stored once and the schema carries "
        "an index on target_chunk_id for exactly this lookup; a store that only searches the "
        "source column silently answers half the question",
    )

    _require(
        not await store.related(child, types={ChunkRelationType.SIBLING}),
        "filtering by relation type returned an edge of another type",
    )
    _require(
        len(await store.related(child, types=frozenset())) == 1,
        "an empty `types` matched nothing. Empty restricts nothing, the same as every "
        "set-valued field on Filter — one spelling of 'no restriction', so a caller that "
        "computed an empty set gets every edge rather than the exact opposite of what it asked "
        "for",
    )

    if foreign_chunk_id is not None:
        try:
            await store.relate(child, foreign_chunk_id, ChunkRelationType.SIBLING)
        except ManiculeError:
            pass
        else:
            _fail(
                f"an edge was written to chunk {foreign_chunk_id!r}, which this handle cannot "
                f"see. chunk_relations has no workspace column, so a lookup from this side "
                f"would hand back an identifier from a corpus the caller has no access to"
            )

    await store.unrelate(child, parent, ChunkRelationType.PARENT)
    _require(not await store.related(child), "an unrelated edge is still there")
    await store.unrelate(child, parent, ChunkRelationType.PARENT)


_RELATION_SAMPLE = 2
"""Two chunks: an edge needs two ends, and a self-edge is the thing being refused."""


# --- configuration -------------------------------------------------------------------------


def assert_local_only_policy_is_enforced(settings: Settings) -> None:
    """Check that a local-only configuration is admitted exactly when nothing leaves.

    ``security.data_policy.cloud_allowed = false`` is a promise about where document content
    goes. It was once kept by consulting the provider's *name*, which meant an ``ollama``
    pointed at another host satisfied it while every prompt and every retrieved passage
    crossed the network — the policy reporting itself satisfied by the configuration it exists
    to forbid.

    Both directions are checked, and the second is not a formality: a predicate that refuses
    an endpoint on ``127.0.0.1`` because the provider is spelled ``openai`` is not a policy,
    it is a ban, and it teaches people to turn the policy off.

    Args:
        settings: A configuration whose data policy is local-only.

    Raises:
        AssertionError: An endpoint that leaves the machine was admitted, an endpoint on this
            machine was refused, or a refusal did not name the endpoint responsible.
    """
    _require(
        not settings.security.data_policy.cloud_allowed,
        "assert_local_only_policy_is_enforced needs a configuration with "
        "security.data_policy.cloud_allowed set to false; there is no policy to enforce "
        "otherwise",
    )

    problems = _problems_attributable_to_the_policy(settings)
    for endpoint in settings.selected_endpoints:
        blamed = [problem for problem in problems if endpoint.describe() in problem]
        if endpoint.leaves_machine:
            _require(
                blamed,
                f"the {endpoint.describe()} is not on this machine, and the configuration "
                f"was admitted anyway. Every prompt and every retrieved passage would cross "
                f"the network under a policy that forbids exactly that, and nothing would "
                f"report it. Problems reported: {problems or 'none'}",
            )
        else:
            _require(
                not blamed,
                f"the {endpoint.describe()} is on this machine and was refused: "
                f"{blamed}. A local-only policy that rejects a genuinely local endpoint is "
                f"not a policy, it is a ban, and the way round it is to switch the policy off",
            )


def _problems_attributable_to_the_policy(settings: Settings) -> list[str]:
    """The problems this configuration has *because* cloud processing is forbidden.

    Computed as the difference against the same configuration with ``cloud_allowed`` on,
    rather than by matching on the text of a message. A configuration has problems for
    several reasons at once — a missing credential, a stray ``base_url`` on an in-process
    provider — and several of them name an endpoint too. Blaming an endpoint for one of those
    would report a local endpoint as refused when nothing refused it, which is a false alarm
    on the branch that exists to catch over-strictness.
    """
    permissive = settings.model_copy(deep=True)
    permissive.security.data_policy.cloud_allowed = True
    unrelated = permissive.policy_problems()
    return [problem for problem in settings.policy_problems() if problem not in unrelated]


__all__ = [
    "assert_chunk_relation_store_contract",
    "assert_chunker_contract",
    "assert_collection_store_contract",
    "assert_connector_contract",
    "assert_embedder_contract",
    "assert_local_only_policy_is_enforced",
    "assert_middleware_contract",
    "assert_parser_contract",
    "assert_pipeline_enforces_scope",
    "assert_protocol_signatures",
    "assert_refuses_oversized_chunks",
    "assert_retrieval_stage_contract",
    "assert_tag_store_contract",
    "assert_trash_store_contract",
    "assert_vector_store_adopts_rows_verbatim",
    "assert_vector_store_is_dimension_agnostic",
    "assert_vector_store_ranks_best_first",
    "assert_vector_store_records_vector_checksums",
    "assert_vector_store_rejects_foreign_vectors",
    "assert_version_store_contract",
    "closing",
]
