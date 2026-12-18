"""The result vocabulary, which is also the ``--json`` contract.

Every operation returns one of the payload models here, and both surfaces wrap it in the same
:class:`Envelope`. That is the whole reason the models exist: a shape defined once and dumped
by one function cannot drift between the command line and the MCP tool that runs the same
service call, and a consumer that parses one has parsed both.

The envelope carries four things before any payload:

``op``
    The operation's name, identical to the MCP tool's name. A log line, a shell pipeline and a
    tool call all name the same operation the same way.

``ok``
    Whether the operation completed successfully. Most failures carry only ``error``; an
    incomplete ingest also retains its partial counters in ``data`` so retry automation does
    not have to choose between the failure signal and the work already committed.

``workspace``
    Which tenant the operation ran in. Present on **every** envelope, including failures,
    because identity here is workspace-scoped and an answer whose scope is invisible cannot be
    audited.

``version``
    The contract version, which is manicule's own. A consumer that has to branch on shape has
    something to branch on that is not a guess about field presence.

``docs/surfaces.md`` is the reference; this module is the definition it describes.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from manicule.core.version import CORE_VERSION
from manicule.core.write_timing import WriteTiming

CONTRACT_VERSION = CORE_VERSION
"""What ``version`` reports. The surfaces version with the core, not separately."""


class Payload(BaseModel):
    """Base for every operation's result.

    Frozen and closed. A payload that accepted extras would let a field appear in output
    without appearing in this file, and the contract would then be whatever the code happened
    to do.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")


type LifecyclePhase = Literal[
    "acquiring",
    "verifying",
    "rebuilding",
    "takeover_replay",
    "validation",
    "retrying",
    "operator_required",
    "reembedding",
    "resetting",
    "deleting",
    "complete",
    "failed",
    "canceled",
]
type LifecycleOutcome = Literal[
    "running",
    "complete",
    "bounded",
    "deferred",
    "incomplete",
    "operator_required",
    "refused",
    "failed",
    "canceled",
]
type InventoryRecovery = Literal["", "reenumeration_required", "reenumerating", "reconciled"]
type FullInventoryAuthority = Literal["", "search", "direct_current_content"]
type EnumerationFailureCode = Literal[
    "", "source_timeout", "cursor_expired", "authentication", "needs_auth"
]
type LifecycleRefusalCode = Literal[
    "capacity",
    "snapshot_not_promoted",
    "snapshot_changed",
    "workspace_scope_changed",
    "incomplete_source_inventory",
    "missing_local_input",
    "memory_bound",
    "temp_disk_bound",
    "invalid_replacement",
    "derivation_failed",
    "storage_failed",
    "publication_conflict",
    "confirmation_required",
    "retention_policy",
    "shared_reference",
]
type LifecycleResource = Literal[
    "",
    "journal_records",
    "journal_metadata_bytes",
    "acquired_blob_backlog_bytes",
    "disk_headroom_bytes",
]


class LifecycleRefusal(Payload):
    """Typed, aggregate-only reason lifecycle work cannot proceed.

    Values are deliberately counts and resource names. Source identifiers, paths, URIs,
    exception messages and content have no place in a status object that is returned by every
    automation surface and may be retained by a scheduler.
    """

    code: LifecycleRefusalCode
    count: int = Field(default=0, ge=0)
    resource: LifecycleResource = ""
    limit: int | None = Field(default=None, ge=0)
    used: int | None = Field(default=None, ge=0)
    requested: int | None = Field(default=None, ge=0)


class LifecycleProgress(Payload):
    """One aggregate status vocabulary shared by snapshot and derived operations.

    Every field is safe to serialize, log and persist. Identities are opaque durable ids or
    fingerprints, never source ids. Optional values mean the operation cannot know the fact;
    they are not silently replaced with a plausible-looking zero or ``False``.
    """

    phase: LifecyclePhase
    outcome: LifecycleOutcome
    dry_run: bool = False

    enumerated_items: int = Field(default=0, ge=0)
    acquired_items: int = Field(default=0, ge=0)
    reused_items: int = Field(default=0, ge=0)
    omitted_items: int = Field(default=0, ge=0)
    failed_items: int = Field(default=0, ge=0)
    pending_items: int = Field(default=0, ge=0)

    snapshot_completeness: Literal["", "complete", "partial"] = ""
    reproducibility_policy: str = ""
    snapshot_identity: str = ""
    snapshot_promoted: bool | None = None
    source_generation_identity: str = ""
    derived_generation_identity: str = ""
    candidate_watermark_present: bool | None = None
    committed_watermark_present: bool | None = None

    backlog_items: int = Field(default=0, ge=0)
    backlog_bytes: int = Field(default=0, ge=0)
    oldest_backlog_age_seconds: float | None = Field(default=None, ge=0)
    can_continue_offline: bool = False

    rate_items_per_second: float = Field(default=0, ge=0)
    estimated_remaining_items: int = Field(default=0, ge=0)
    estimated_remaining_seconds: float = Field(default=0, ge=0)
    refusal: LifecycleRefusal | None = None
    inventory_recovery: InventoryRecovery = ""
    reconciled_deleted_items: int = Field(default=0, ge=0)
    full_inventory_authority: FullInventoryAuthority = ""

    enumeration_offset: int | None = Field(
        default=None,
        ge=0,
        description="The enumeration's current explicit offset, as a count of rows already "
        "admitted in its current stream — never a source identity.",
    )
    enumeration_page_size: int | None = Field(
        default=None,
        ge=1,
        description="The effective requested page size after any timeout adaptation. ``None`` "
        "means the connector made no adaptive claim.",
    )
    enumeration_timeout_retries: int = Field(default=0, ge=0)
    enumeration_page_size_reduced: bool = False
    enumeration_reached_empty_page: bool | None = Field(
        default=None,
        description="Whether the authoritative walk ended at a validated explicit empty page. "
        "``None`` when the enumeration does not prove its end that way; ``False`` while it "
        "has not; ``True`` only at the true end.",
    )
    enumeration_failure_code: EnumerationFailureCode = ""
    """The typed terminal category an enumeration failure earned — ``source_timeout`` when
    the bounded adaptive page-size policy was exhausted. Together these six fields let a
    status reader tell active progress, retryable source latency, exhausted timeout and
    terminal completion apart without a single private value."""

    @model_validator(mode="after")
    def terminal_and_refusal_are_consistent(self) -> Self:
        if self.outcome == "refused" and self.refusal is None:
            raise ValueError("a refused lifecycle outcome requires a typed refusal")
        if self.outcome != "refused" and self.refusal is not None:
            raise ValueError("a lifecycle refusal requires the refused outcome")
        if self.outcome in {"complete", "failed", "canceled"} and self.pending_items:
            raise ValueError("a terminal lifecycle outcome cannot retain pending items")
        return self


class ErrorInfo(Payload):
    """What went wrong, in the shape a caller can act on."""

    type: str = Field(description="The exception class name, e.g. ``PolicyError``.")
    message: str
    hint: str = Field(
        default="",
        description="What to do about it, when there is something specific to say.",
    )


class Envelope(BaseModel):
    """One operation's outcome, as it is serialized by both surfaces."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = CONTRACT_VERSION
    op: str = Field(min_length=1)
    ok: bool
    workspace: str = Field(min_length=1)
    data: dict[str, JsonValue] | None = None
    error: ErrorInfo | None = None

    @model_validator(mode="after")
    def one_outcome_shape(self) -> Self:
        """Hold the data/error invariant at every constructor, not only in the helpers.

        **A few operations may fail and still carry data**, and they are enumerated rather than
        permitted in general. A failure with a payload beside it is a shape a consumer has to be
        told about — it reads ``ok`` first and then finds ``data`` populated — so it is worth
        exactly as much scrutiny as the success shape, and an operation that started retaining
        partial results without anybody deciding to is the drift this validator exists against.
        """
        if self.ok:
            if self.data is None or self.error is not None:
                msg = "a successful envelope requires data and forbids error"
                raise ValueError(msg)
            return self
        if self.error is None:
            msg = "a failed envelope requires error"
            raise ValueError(msg)
        if self.data is None:
            return self
        if self.op == "document_create":
            self._retained_authoring()
            return self
        if self.op == "document_move":
            self._retained_move()
            return self
        if self.op in {"connector_reconcile", "connector_reconcile_resolve"}:
            self._retained_reconciliation()
            return self
        self._retained_ingest()
        return self

    def _retained_reconciliation(self) -> None:
        """A reconciliation that did not conclude keeps its counts, and only those.

        A refused pass has recorded a proposal and a blocked or failed one has recorded nothing,
        and in every case the counts are what the operator's next move depends on. They are
        counts: no source id, title or URI is in this payload to retain.

        Raises:
            ValueError: The data is not a ``ConnectorReconciled`` whose outcome is one of the
                unsuccessful ones, or its own reason does not match the error beside it.
        """
        partial = ConnectorReconciled.model_validate(self.data)
        if partial.outcome not in UNSUCCESSFUL_RECONCILIATIONS or (
            partial.error_type != (self.error.type if self.error else "")
        ):
            msg = (
                "a failed reconciliation envelope may retain data only for an unsuccessful "
                "ConnectorReconciled whose error type matches error"
            )
            raise ValueError(msg)

    def _retained_ingest(self) -> None:
        """An incomplete ingest keeps its counters, and only then.

        Raises:
            ValueError: The data is not a retry-required incomplete report whose own reason is
                the error beside it.
        """
        partial = IngestReport.model_validate(self.data)
        if (
            self.op not in {"index_path", "index_changes", "connector_sync", "import"}
            or partial.outcome != "incomplete"
            or not partial.retry_required
            or partial.incomplete_reason != self.error
        ):
            msg = (
                "a failed envelope may retain data only for a retry-required incomplete "
                "IngestReport whose reason matches error"
            )
            raise ValueError(msg)

    def _retained_authoring(self) -> None:
        """A written document the index declined keeps the path it was written to.

        The condition is ``indexed`` being false rather than the error's type, because the
        payload is the thing that decides: a result saying the document *is* indexed alongside a
        failure would be two answers to one question, and the path is only worth retaining for
        the case where there is a file nothing else knows about.

        Raises:
            ValueError: The data is not a ``DocumentCreated`` that reports itself unindexed.
        """
        written = DocumentCreated.model_validate(self.data)
        if written.indexed:
            msg = (
                "a failed document_create envelope may retain data only for a document that "
                "was written and not indexed; this one reports itself indexed"
            )
            raise ValueError(msg)
        if written.path not in (self.error.message if self.error else ""):
            msg = (
                "a failed document_create envelope retains the path so a caller can find the "
                "file that was kept; the error beside it must name the same path"
            )
            raise ValueError(msg)

    def _retained_move(self) -> None:
        """A move that wrote its destination and did not finish keeps where the document is.

        Two ways not to finish, each with the destination path on the error: the destination
        was not indexed, or the original could not be removed.

        Raises:
            ValueError: The data is not a ``DocumentMoved`` that reports itself unfinished, or
                the error does not name the destination path.
        """
        moved = DocumentMoved.model_validate(self.data)
        if moved.moved.indexed and moved.removed is not None:
            msg = (
                "a failed document_move envelope may retain data only for a move whose "
                "destination is not indexed or whose original was not removed"
            )
            raise ValueError(msg)
        if moved.moved.path not in (self.error.message if self.error else ""):
            msg = (
                "a failed document_move envelope retains the destination path; the error beside "
                "it must name the same path"
            )
            raise ValueError(msg)

    def as_json(self) -> dict[str, Any]:
        """The envelope as plain JSON-safe data.

        ``exclude_none`` is deliberately **off**: a consumer checking ``ok`` then reading
        ``data`` should find the other key present and null rather than absent, because
        "absent" and "null" are the same thing in a shell pipeline and different things in a
        typed client.
        """
        return self.model_dump(mode="json")


def succeeded(op: str, workspace: str, payload: Payload) -> Envelope:
    """Wrap a payload. The only way a successful result is built."""
    return Envelope(op=op, ok=True, workspace=workspace, data=payload.model_dump(mode="json"))


def failed(
    op: str,
    workspace: str,
    error: ErrorInfo,
    *,
    payload: IngestReport | DocumentCreated | DocumentMoved | ConnectorReconciled | None = None,
) -> Envelope:
    """Wrap a failure, retaining a partial result when the operation produced one.

    Four payload types reach here, and each is an operation that did part of what was asked and
    must say which part. An ingest run that has to be retried names its watermark; an authored
    or moved document that could not be indexed names the file it left on disk; a reconciliation the
    ceiling refused names how many documents it would have deleted. In every case the
    alternative — an error with no data — would leave a caller unable to find the work that
    was in fact done.
    """
    return Envelope(
        op=op,
        ok=False,
        workspace=workspace,
        data=payload.model_dump(mode="json") if payload is not None else None,
        error=error,
    )


type CheckState = Literal["ok", "degraded", "failing", "unknown"]
"""How a diagnostic came out.

``unknown`` is not a fourth severity — it is the honest answer for a check that could
not run, and is deliberately distinct from ``ok``, which claims something was measured.

Declared here, above every payload that uses it, rather than beside :class:`Check`. Pydantic
resolves an annotation against the module namespace as the model class is built, so a payload
defined earlier in the file than its own type alias fails at import — loudly, but at import,
which is a poor place to discover an ordering rule.

These four names are the **only** status vocabulary manicule has. ``doctor --json`` reports
exactly the words the terminal prints, because a machine-readable contract whose statuses are
spelled differently from the human output is a trap for whoever automates against it: they read
the screen, write ``error``, and match nothing forever. ``docs/surfaces.md`` §5 records the
translation to the conventional ``ok``/``warning``/``error`` triple for consumers that need one.
"""

DOCTOR_SCHEMA_VERSION = 1
"""The shape of :class:`Diagnosis`, versioned separately from manicule itself.

Distinct from ``Envelope.version`` on purpose. That one moves with every release whether or not
any shape changed; this one moves only when the diagnosis payload gains, loses or repurposes a
field. A consumer pinning behavior wants the second, and giving it only the first forces it to
diff release notes.
"""


def redacted_path(path: str | Path) -> str:
    """A filesystem path with the account's home directory replaced by ``~``.

    ``doctor``'s output is the thing an operator pastes into an issue, a support thread or a
    chat window, and the paths in it run through ``$HOME`` — cache directories, the data
    directory, the configuration file. The home directory's *name* is the account name, which
    is a credential's worth of a hint on a shared or corporate machine and is never the part
    anybody needed.

    ``~`` rather than a fixed token, because the requirement is redaction that stays
    *diagnosable*: an operator reading their own output can still ``cd`` to what it names, and
    ``chmod 0700 ~/…`` is a command they can paste back. A path outside the home directory is
    returned unchanged — ``/srv/manicule`` names no account and hiding it would cost the reader
    the only location in the message.
    """
    text = str(path)
    try:
        home = str(Path.home())
    except (OSError, RuntimeError):  # pragma: no cover - a platform with no home to resolve
        return text
    # A home of "/" would turn every absolute path into a tilde, which is redaction that has
    # eaten the message rather than the account name.
    if not home or home == os.sep:
        return text
    if text == home:
        return "~"
    if text.startswith(home + os.sep):
        return "~" + text[len(home) :]
    return text


# --- retrieval and answers -----------------------------------------------------------------


class SourceReference(Payload):
    """Where a cited document was published, and where this installation keeps its copy.

    Present only for a document that carries authoritative source metadata — a locally mirrored
    page with a sidecar manifest, or any connector that supplies the same record. ``None``
    everywhere else, which is the honest answer for an ordinary file: there is no canonical
    address to report, and an empty string would read as one that had been looked for and found
    blank.

    **Both identities are here, and neither is presented as the other.** ``title``,
    ``canonical_uri``, ``source_id``, ``version`` and ``modified_at`` describe the *publication*.
    ``snapshot_path``, ``snapshot_checksum`` and ``retrieved_at`` describe *this machine's copy*.
    ``indexed_at`` is neither — it is when manicule indexed the copy. A consumer that wants to
    show a reader where to go uses the first group; an audit that wants to know what was actually
    read uses the second; and reproducing a result months later needs both, which is why the
    citation carries both rather than choosing.

    The flat shape is deliberate over nesting the two groups. These fields are rendered into
    one-line citations by three surfaces and a template, and a consumer reaching
    ``provenance.snapshot.path`` through two optional levels has two places to get a null check
    wrong.

    Carried as ``provenance`` on every payload that has one — **not** as ``source``, which is
    already taken on :class:`DocumentSummary` and means the name of the connector that owns the
    document. Two different senses of one word on one model is a field somebody reads wrong once
    and then relies on.
    """

    title: str = Field(default="", description="The document's own title, as its source has it.")
    canonical_uri: str = Field(
        default="", description="Where a reader goes to see the published document."
    )
    source_id: str = Field(
        default="", description="The identifier the publisher assigns and does not recycle."
    )
    version: str = Field(default="", description="The source's own version, compared as a string.")
    content_type: str = Field(
        default="",
        description="The media type the **source** published, which is not always the media "
        "type this installation stored. A page served as one thing and mirrored to a file "
        "whose suffix says another has two answers, and the document's own ``media_type`` is "
        "the local one; this is the publisher's.",
    )
    modified_at: str | None = Field(
        default=None,
        description="When the document was last edited **at its source**. Never this "
        "installation's ingestion time; see ``indexed_at``, which is that and is separate.",
    )
    section_path: tuple[str, ...] = Field(
        default=(),
        description="Where the document sits in its source's hierarchy, coarsest first. The "
        "passage's own position within the document is ``heading_path`` on the citation, and the "
        "two are not concatenated here — a consumer that wants a full section path joins them, "
        "and one that wants to say which manual a page came from does not have to unpick it.",
    )
    snapshot_path: str = Field(
        default="",
        description="Where the local copy sits, relative to the ingestion root. Relative so a "
        "citation reproduces elsewhere and does not publish this machine's directory layout.",
    )
    snapshot_checksum: str = Field(
        default="",
        description="Digest of the local copy's bytes — the same value as the document's "
        "``content_hash``, reported here so an audit reading a citation has it in hand.",
    )
    retrieved_at: str | None = Field(
        default=None, description="When the local copy was taken, as whoever took it declared."
    )
    indexed_at: str | None = Field(
        default=None, description="When this installation last indexed the copy."
    )
    unavailable_reason: str = Field(
        default="",
        description="Why there is no authoritative record, when one was attempted and refused — "
        "a malformed manifest, an unusable canonical URI. Reported rather than swallowed: the "
        "symptom of a silently ignored manifest is a citation that names a file, which is "
        "indistinguishable from having written no manifest at all.",
    )


class EvidenceReference(Payload):
    """One place a memory's claim was said, as a hit reports it.

    **Attested, never verified.** Manicule cannot open a permalink; every field here is what the
    memory's author recorded, and ``quote`` is the words they said the source used. It is *not*
    the document-level ``Verification`` an answer citation carries, which means a quotation
    resolved against the text it cites. Two meanings of one word on one payload is how a reader
    comes to treat a Slack message as checked.
    """

    kind: str = Field(description="What sort of place: slack, jira, confluence, email, ...")
    locator: str = Field(
        description="Where a reader goes to see it. An http or https address, or a local locator "
        "(claude-session:<session-uuid>#<message-uuid> or git:<repo>@<commit>:<path>#L<a>-L<b>) "
        "the operator enabled in authoring.local_evidence. Shown as text, never a link."
    )
    said_at: str = Field(
        description="When the **source** said it. Never when the memory was written or indexed."
    )
    quote: str = Field(description="What the source said, as the author recorded it.")
    author: str = Field(default="", description="Who said it, as the source names them.")


class RelationshipReference(Payload):
    """A typed pointer from one memory to another, by slug.

    Reported as declared. The target is not looked up: whether it exists, and what it says now,
    is a second read that a consumer asks for by searching the slug.
    """

    relation: str = Field(
        description="supersedes, superseded_by, contradicts, depends_on or relates_to."
    )
    target: str = Field(description="The other memory's slug.")


class KnowledgeReference(Payload):
    """What a structured memory claims to be and what it rests on.

    Present only for a document whose front matter declares a ``knowledge_type``; ``None``
    everywhere else, which is the honest answer for an ordinary document and not an empty
    object that reads as one that was looked for and found blank.

    **Not a second ``provenance``.** ``provenance`` says a document *is a copy of* something
    published elsewhere; this says a document is a claim *about* the world and cites where it
    was said. The two are independent, and reporting a memory's evidence there would assert that
    the memory is the Slack message.
    """

    knowledge_type: str = Field(
        default="",
        description="procedure, constraint, fact, decision, known_issue or ownership — what "
        "sort of knowledge this is, and so how to act on it.",
    )
    evidence_status: str = Field(
        default="",
        description="single_source, corroborated, disputed or superseded: how well the sources "
        "support it, as the author found them. A statement about the sources; nothing here "
        "was checked by this installation.",
    )
    evidence: tuple[EvidenceReference, ...] = Field(
        default=(), description="Every source cited, in the order the memory lists them."
    )
    oldest_said_at: str | None = Field(
        default=None, description="When the earliest source said it."
    )
    newest_said_at: str | None = Field(
        default=None,
        description="When the latest source said it — the age to weigh the memory by. It dates "
        "the **evidence**: a memory written last week from a message sent three years ago is "
        "three years old, and ``indexed_at`` would say last week.",
    )
    relationships: tuple[RelationshipReference, ...] = Field(
        default=(), description="How this memory stands to others, as declared."
    )
    unavailable_reason: str = Field(
        default="",
        description="Why there is no usable record, when the document declared one and it was "
        "refused. Reported rather than swallowed: a memory whose evidence was refused looks, "
        "in every hit, like one nobody cited.",
    )


class Anchored(Payload):
    """A location in a document, as a citation or a search hit reports it."""

    document_id: str
    chunk_id: str
    uri: str
    title: str
    heading_path: tuple[str, ...] = ()
    kind: str = ""
    anchor: dict[str, JsonValue] = Field(
        default_factory=dict,
        description="The anchor, dumped as it is stored. Never reformatted for display: a "
        "citation's value is that it resolves, and a prettied location is one nobody can "
        "resolve back.",
    )
    provenance: SourceReference | None = Field(
        default=None,
        description="The document's authoritative source metadata, when it has any. ``title`` "
        "and ``uri`` above are already the canonical ones where a record exists — this is the "
        "structured form, for a consumer that needs the version it cited or the snapshot it "
        "was read from rather than a line to display.",
    )
    knowledge: KnowledgeReference | None = Field(
        default=None,
        description="What the document claims and what it rests on, when it is a structured "
        "memory. A different thing from ``provenance``, and independent of it: that is "
        "a copy of something published elsewhere, this is a claim that cites where it was said.",
    )


class SearchHit(Anchored):
    """One ranked passage."""

    workspace: str = Field(
        default="",
        description="The workspace this passage came from. The serving workspace on an ordinary "
        "search; on one spanning several, the workspace whose own scoped search returned it — "
        "which is what an administrator reading a merged ranking needs in order to act on any "
        "line of it, and what the identity check proved before the hit was returned. Every "
        "search sets it; the empty default is what a payload recorded before the field existed "
        "parses to, and it makes no claim.",
    )
    score: float
    scores: dict[str, float] = Field(
        default_factory=dict,
        description="Score per pipeline stage, in the order the stages ran. Kept because "
        "'reranking helped' is only checkable while the pre-rerank score survives.",
    )
    text: str
    token_count: int = 0


class GlossaryExpansion(Payload):
    """A glossary term the query named, expanded, with where the definition came from.

    **The provenance fields have no defaults**, and that is the requirement rather than a
    style choice. ``bugs/bug2.md`` §3 forbids presenting an expansion without citation
    provenance, so the payload is built so there is no shape of it that omits the source: a
    surface cannot forget to include the document, because pydantic will not construct one
    without it.

    :attr:`provenance` is the exception to that and is nullable for the reason
    :class:`SourceReference` gives: most documents have no authoritative record, and ``null``
    says so where an empty object would read as one that was looked for and found blank. It is
    a *second* identity for the same document, never a substitute for the four above.

    Not an :class:`Anchored`. An anchor describes a *quotation*, and this is not one — nothing
    here is a passage of text, so an anchor on it would be a location for a span that is never
    shown. :attr:`chunk_id` is the citation, and it resolves through exactly the machinery every
    other citation resolves through.
    """

    document_id: str
    chunk_id: str
    uri: str
    title: str
    provenance: SourceReference | None = Field(
        default=None,
        description="The defining document's authoritative source metadata, when it has any, "
        "in the same shape a search hit and an answer citation report it. Here rather than left "
        "to be joined from a hit, because an expansion is reportable on results that contain no "
        "hit for it at all — a term whose definition was found and then kept out of the context "
        "is exactly that case — and the source identity of the document a definition was read "
        "from should not depend on whether the passage happened to survive.",
    )

    acronym: str
    """The normalized key that fired — ``NOW``."""

    display: str
    """The term as the source document writes it. Shown in preference to the normalized key,
    so a reader sees the document's own words rather than ours."""

    expansion: str
    matched: str = Field(
        default="", description="The token as the query wrote it, which may differ in case."
    )
    reason: str = Field(
        default="",
        description="Which rule admitted the occurrence: an exact-case match, a definitional "
        "question, or a term that is not an ordinary English word. Surfaced because these are "
        "the rules that stop the feature rewriting every use of a common word, and a rule "
        "nobody can see fire is a rule nobody can check.",
    )
    form: str = Field(default="", description="The written form the definition was read in.")
    detection_confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="How strongly the source text reads as a definition. Never a claim about "
        "whether the definition is correct.",
    )
    location: str = Field(default="", description="Where in the document, in its own terms.")


class GlossaryConflict(Payload):
    """One term with more than one definition in scope, and every candidate.

    Reported instead of an expansion, never alongside one. A surface that showed a conflict and
    an expansion for the same term would be presenting a choice it had already made.
    """

    acronym: str
    matched: str = ""
    candidates: tuple[GlossaryExpansion, ...] = Field(
        default=(),
        min_length=2,
        description="Every definition in scope, each with its own provenance. At least two, "
        "because one is not a conflict — and the whole value of this field is that a reader "
        "can go and look at both documents.",
    )


class Glossed(Payload):
    """A result the glossary was consulted for, and what it had to say about the query.

    Carried by ``search`` and by ``ask``, and defined once rather than per payload because the
    three fields are one contract: :attr:`explicit_definition` is a claim *about*
    :attr:`expansions`, and a copy of the rule below in each payload is a rule that holds in
    one of them after somebody edits the other.

    **This is a stable public contract.** ``docs/surfaces.md`` §5 documents it as such: the
    boolean is flat and defaults to ``false``, so a client written before it existed parses a
    payload carrying it, and a client written after it parses one that does not.
    """

    expansions: tuple[GlossaryExpansion, ...] = Field(
        default=(),
        description="Glossary terms the query named, each with the document and passage its "
        "definition was read out of. A result that was retrieved through an expansion has to "
        "be able to say so: the reader is entitled to know that the search ran on words they "
        "did not type, and which document put them there.",
    )
    conflicts: tuple[GlossaryConflict, ...] = ()
    explicit_definition: bool = Field(
        default=False,
        description="Whether this result answers a question about a term by showing that "
        "term's definition. **A classification, not a quantity**: it is copied from "
        "``Confidence.explicit_definition`` and enters no arithmetic, so ``confidence``, its "
        "band and its components are byte-for-byte what they were before this field existed. "
        "It is machine-readable on purpose — ``confidence_reason`` says the same thing in "
        "English, and a client that parsed prose to find it would be reading a sentence "
        "written for a person. ``false`` for an ordinary use of a defined token, for a "
        "contested term, when the defining passage did not survive into the delivered "
        "context, and whenever the corpus was not consulted at all.",
    )

    @model_validator(mode="after")
    def _a_cited_definition_is_one_the_reader_can_open(self) -> Self:
        """Refuse the one combination that would be a claim without a citation.

        Requirement 9 of the specification says an explicit definition must resolve to a
        document, a chunk, a title and a URI. Every one of those lives on
        :class:`GlossaryExpansion`, which cannot be built without them — so the whole of the
        requirement reduces to *there is at least one expansion here*, and that is checkable by
        the model rather than by whichever test remembered to look.

        It has teeth because the empty case is reachable. A glossary entry whose document this
        workspace can no longer see is **dropped** from :attr:`expansions` rather than shown
        with a blank source, and retrieval classified the query before that drop happened. So
        the state this refuses is one a race really can produce, and the service resolves it by
        withdrawing the claim rather than by shipping an uncitable one.

        What it does not check, said plainly: *which* expansion was the defining one. With two
        terms named, one of them definitional, this passes on the presence of either. The
        narrower fact is not on the payload, and inventing a second opinion about it here —
        from the query text, or by re-reading the context — would be exactly the derived
        classification requirement 3 forbids.
        """
        if self.explicit_definition and not self.expansions:
            msg = (
                "explicit_definition is true and no glossary expansion is reported, so the "
                "result claims a definition was cited and names no document, chunk, title or "
                "URI for it. A claim a reader cannot go and check is worse than no claim: "
                "report false instead."
            )
            raise ValueError(msg)
        return self


class SearchResult(Glossed):
    """What ``search`` produced."""

    query: str
    profile: str
    count: int = Field(ge=0)
    hits: tuple[SearchHit, ...] = ()
    confidence: float | None = None
    confidence_band: str | None = None
    confidence_reason: str = ""
    expanded_query: str = Field(
        default="",
        description="The second query form glossary lookup produced, or empty when none did. "
        "The original is :attr:`query` and is never replaced.",
    )
    route: str = ""
    cached: bool = False
    truncated: bool = False
    elapsed_ms: int = Field(default=0, ge=0)

    collections: tuple[str, ...] = ()
    """The collections this search was restricted to, named as the caller named them.

    Empty means the search was not restricted to any, which is a different claim from a
    restriction that matched nothing — that one comes back as zero hits with the scope still
    reported here. Without it a scoped search and a workspace-wide search that happened to
    return the same passages are indistinguishable in a log.
    """

    workspaces: tuple[str, ...] = Field(
        default=(),
        description="The workspaces this search ran over, in the order the caller named them: "
        "the serving workspace alone on an ordinary search, and every named one on an "
        "administrator's search spanning several. Echoed for the reason ``collections`` is — a "
        "caller reads the scope that actually ran rather than assuming its argument arrived — "
        "and never widened beyond what was named. Every search sets it; empty is what a payload "
        "recorded before the field existed parses to.",
    )


class AnswerCitation(Anchored):
    """A citation the answer carries, after verification."""

    slot: int = Field(ge=1)
    quote: str = ""
    verification: str = ""


class AnswerResultPayload(Glossed):
    """What ``ask`` produced.

    ``confidence`` is absent rather than zero when the corpus was not consulted, and
    ``ungrounded`` means "the context was non-empty and nothing survived verification". The
    two are separate fields because they are separate claims.
    """

    question: str
    text: str
    citations: tuple[AnswerCitation, ...] = ()
    dropped: int = Field(default=0, ge=0)
    confidence: float | None = None
    confidence_band: str | None = None
    confidence_reason: str = ""
    corpus_consulted: bool = True
    ungrounded: bool = False
    context_truncated: bool = False
    redacted: bool = False
    finish_reason: str | None = None
    error: str | None = None
    conversation_id: str | None = None
    message_id: str | None = None
    model: str = ""
    elapsed_ms: int = Field(default=0, ge=0)


class ResearchSubQuestion(Payload):
    """One search a research run ran, and what it returned.

    Counts and identifiers, never passage text. ``fresh`` is what this search added that no
    earlier one had found, which is the number that says whether a cycle earned its latency.
    """

    question: str
    cycle: int = Field(ge=1)
    retrieved: int = Field(default=0, ge=0)
    fresh: int = Field(default=0, ge=0)
    confidence: float | None = None
    confidence_band: str | None = None
    routed_away: bool = False


class ResearchReportPayload(Payload):
    """What ``research`` produced.

    Everything ``ask`` reports about citations means the same thing here, because the report is
    produced by the same answer path over a wider context — ``dropped`` still counts markers
    that failed verification and were deleted, and ``ungrounded`` still means the context was
    non-empty and nothing survived.

    **Deliberately not** :class:`Glossed`. A run makes several retrievals, so it has several
    glossary stories rather than one, and ``explicit_definition`` is a claim about *the* query
    that cannot be made about a set of them. Extending ``Glossed`` published the three fields
    and populated none, which is worse than omitting them: an empty ``expansions`` is a positive
    assertion that no term fired, and it was made on every report including the ones whose
    sub-questions were expanded. Carrying the union is a real thing to want and it is deferred
    in ``docs/research.md`` §9 rather than faked here.

    Three numbers describe the *run* rather than the answer, and none of them is folded into
    ``confidence``: :attr:`passages_found` is what the searches turned up, :attr:`passages_cited`
    is how many of those the report was able to number, and :attr:`corroborated` is how many
    more than one sub-question found. Confidence describes one retrieval's ranking and is
    reported per sub-question; a mean across several would describe none of them.
    """

    question: str
    text: str
    citations: tuple[AnswerCitation, ...] = ()
    dropped: int = Field(default=0, ge=0)
    sub_questions: tuple[ResearchSubQuestion, ...] = ()
    planned: int = Field(default=0, ge=0)
    model_planned: bool = Field(
        default=True,
        description="False when planning returned nothing usable and the run searched the "
        "question as asked. Reported because a run that degraded to one search looks, in its "
        "output, exactly like a question with one facet.",
    )
    cycles_run: int = Field(default=0, ge=0)
    cycles_allowed: int = Field(default=0, ge=0)
    stopped_early: str = Field(
        default="",
        description="Why the loop stopped before its cycle budget, or empty. Reaching a bound "
        "and running out of things to ask are different facts about a run.",
    )
    passages_found: int = Field(default=0, ge=0)
    passages_cited: int = Field(default=0, ge=0)
    corroborated: int = Field(
        default=0,
        ge=0,
        description="Cited passages that more than one sub-question retrieved. Reported on its "
        "own rather than blended into confidence: it measures agreement between searches, and "
        "confidence measures one search's ranking.",
    )
    model_calls: int = Field(
        default=0,
        ge=0,
        description="Planning calls the loop made. The report's own generation is not counted "
        "here, so this and the answer never double-count one model call.",
    )
    policy_withheld: int = Field(
        default=0,
        ge=0,
        description="Passages the searches found and the data policy would not let leave this "
        "machine. Counted separately from ``passages_found`` and ``passages_cited`` because "
        "'we did not find it' and 'we found it and did not send it' are different facts, and "
        "the second one is the operator's own configuration working.",
    )
    redactions: int = Field(
        default=0,
        ge=0,
        description="Detector matches removed from the planning prompts before they were sent. "
        "A count, never what matched.",
    )
    corpus_consulted: bool = True
    ungrounded: bool = False
    context_truncated: bool = False
    redacted: bool = False
    finish_reason: str | None = None
    error: str | None = None
    model: str = ""
    elapsed_ms: int = Field(default=0, ge=0)


# --- documents -----------------------------------------------------------------------------


class DocumentSummary(Payload):
    """One document, without its text."""

    id: str
    source: str
    source_id: str
    uri: str
    title: str = ""
    media_type: str = ""
    status: str = ""
    status_detail: str | None = None
    failed_stage: str | None = None
    content_hash: str = ""
    chunk_count: int | None = Field(default=None, ge=0)
    provenance: SourceReference | None = Field(
        default=None,
        description="The document's authoritative source metadata, when it has any. On the "
        "summary as well as on a citation, because ``document list`` is where an operator looks "
        "to find out whether a manifest was honored — and a refused one says so here.",
    )
    knowledge: KnowledgeReference | None = Field(
        default=None,
        description="What the document claims and what it rests on, when it is a structured "
        "memory. On the summary for the reason ``provenance`` is: a record that was declared "
        "and refused says so here, where somebody listing documents will look.",
    )


class DocumentList(Payload):
    """A page of documents."""

    count: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
    documents: tuple[DocumentSummary, ...] = ()


class DocumentChunk(Payload):
    """One stored chunk, as ``document_get`` returns it."""

    id: str
    position: int = Field(ge=0)
    kind: str
    heading_path: tuple[str, ...] = ()
    token_count: int = Field(ge=0)
    text: str
    anchor: dict[str, JsonValue] = Field(default_factory=dict)


type ResolvedBy = Literal["document_id", "source_id", "uri"]
"""Which handle actually resolved a document.

Reported rather than inferred, because a caller that passed a URI and got an answer needs to
know it was matched as display data rather than as identity — see
:meth:`~manicule.app.ports.DocumentSurface.find_documents_by_uri`.
"""


class DocumentResolved(Payload):
    """One cached document, named by any of its handles and served from retained bytes.

    **The bytes are the ones the connector delivered, byte for byte.** Not the chunks, which
    carry the chunker's 64-token overlap on prose and lists and therefore do not concatenate
    back into a document; and not a re-rendering, which would be a derivation this installation
    would then have to version. ``docs/storage.md`` §1 makes the retained snapshot the source
    of authority, and this is the surface that hands it over.

    **Freshness is reported, never asserted.** Nothing here contacts the source, so nothing
    here can know whether the source has moved on. :attr:`indexed_at` and :attr:`version_token`
    are facts about this installation's copy, and :attr:`stale` answers only the question the
    caller actually asked — whether the copy is older than the ``max_age`` it named. With no
    ``max_age`` it is ``None``, which is "not asked" rather than "no".
    """

    document: DocumentSummary
    resolved_by: ResolvedBy

    content: str | None = Field(
        default=None,
        description="The retained source bytes, decoded per ``encoding``. ``None`` when the "
        "installation does not hold them, and then ``unavailable_reason`` says which of the "
        "two reasons applies.",
    )
    encoding: Literal["utf-8", "base64"] | None = Field(
        default=None,
        description="How ``content`` carries the bytes. ``base64`` whenever they are not valid "
        "UTF-8 — a PDF or an image attachment — so that a caller never has to guess whether a "
        "string is text or a transport encoding of something else.",
    )
    byte_count: int | None = Field(
        default=None, ge=0, description="Length of the retained bytes, before any encoding."
    )
    unavailable_reason: str | None = Field(
        default=None,
        description="Why there is no content. 'never retained' and 'retained and since "
        "reclaimed' are different facts about the installation and are reported as different "
        "strings, on the same principle as ``documents.original_omitted_reason``.",
    )

    indexed_at: datetime | None = Field(
        default=None,
        description="When this copy last reached ``indexed``. A fact about this installation, "
        "and deliberately not the source's own modification time — the two are the timestamps "
        "``docs/storage.md`` warns are easiest to conflate.",
    )
    version_token: str | None = Field(
        default=None,
        description="The connector's opaque change token for this copy — a Confluence version "
        "number, a Git blob SHA. Compared for equality by the caller and interpreted by nobody.",
    )
    age_seconds: float | None = Field(
        default=None,
        ge=0,
        description="How long ago this copy was indexed. ``None`` when it never was.",
    )
    stale: bool | None = Field(
        default=None,
        description="Whether the copy is older than the ``max_age`` the caller named. ``None`` "
        "when no ``max_age`` was given, or when the copy has no ``indexed_at`` to measure. "
        "Never a claim that the source has changed; this installation has not asked it.",
    )


class DocumentDetail(Payload):
    """One document, optionally with its chunks."""

    document: DocumentSummary
    chunks: tuple[DocumentChunk, ...] = ()


class DocumentDeleted(Payload):
    """The outcome of a delete."""

    document_id: str
    deleted: bool
    mode: Literal["soft", "hard"]


class SourceDocumentsDeleted(Payload):
    """The outcome of a hard delete of every document one source holds in this workspace."""

    source: str
    deleted: int


class AuthoringAdmission(Payload):
    """Aggregate in-flight and completed authoring timings in this serving process."""

    timings: list[WriteTiming]


class DocumentAuthoringStatus(Payload):
    """The current durable file and index state of an authorable slug."""

    in_progress: bool
    file_present: bool
    matches_expected_body: bool | None
    index_present: bool
    index_path_unverified: bool = False
    indexed_current_file: bool
    member: bool


class DocumentCreated(Payload):
    """One authored document: where its file is, and whether the index has it yet.

    **The path is on this payload whether or not the operation succeeded**, and that is the
    whole of the partial-failure contract in one field. A file is written and then indexed;
    when indexing fails the file is kept, because the file is the record and the index is
    derived from it. A caller told only that something went wrong would have no way to find
    the content it just sent, and deleting it to keep the two in step would destroy the
    durable half to tidy the disposable one.

    ``indexed`` is therefore the field to read, not the envelope alone — though the two agree:
    :func:`~manicule.app.dispatch.run_op` turns ``indexed: false`` into ``ok: false`` with this
    payload still attached, the same way it reports an ingest run that must be retried.
    """

    document_id: str
    """Derived from ``(workspace, source, path)``, so it is known before ingestion runs.

    Reported even on the failure path for that reason: it is the handle a later sync will
    index the kept file under, so a caller can watch for it rather than guess at it.
    """

    path: str
    """The absolute path of the file that was written. Beneath the configured source's root."""

    slug: str
    collection: str
    collection_id: str
    source: str
    """The configured connector instance the document was recorded under."""

    indexed: bool
    """Whether the document is published and searchable now, rather than merely written."""

    member: bool
    """Whether collection membership was written.

    Distinct from ``indexed`` because it is a second write with its own way of not happening,
    and a caller that found the document in search but not in its collection would otherwise
    have nothing in the result that said so.
    """

    overwritten: bool
    """Whether an existing document was replaced rather than a new one created."""

    collection_created: bool = False
    """Whether this write created its collection, under ``collections_from_directories``.

    True for the first document in a directory that was not a collection yet: the collection
    and its rule were made by this call. Always false for a configured list of collections,
    which this operation never creates.
    """

    chunks: int = Field(default=0, ge=0)
    detail: str = ""
    """Why this result is not the complete one, in the words of whatever declined.

    Two shapes reach it: why the document is not indexed, and — for a document that *is* — why it
    was not added to its collection. Empty when both writes happened, which is the ordinary case.
    """

    elapsed_ms: int = Field(default=0, ge=0)


class DocumentRemoved(Payload):
    """One authored document removed: its file, and its index entry.

    Two booleans because the two halves can each already be gone — a file deleted by hand and
    not yet reconciled, or an entry a failed ingest never wrote — and the caller is told which
    of them this call actually removed.
    """

    document_id: str
    path: str
    """The file's absolute path beneath the authoring source's root."""

    slug: str
    collection: str
    source: str
    file_removed: bool
    """Whether this call deleted the file. False when it was already gone."""

    index_removed: bool
    """Whether this call moved a live index entry to the trash. False when there was none."""


class DocumentMoved(Payload):
    """An authored document written into another collection, and the original removed.

    ``moved`` is the destination write, with the new ``document_id`` — identity follows the
    path, so it differs from ``removed.document_id``. When the destination could not be indexed
    the file is still written, the original still removed, and the envelope reports
    ``ok: false`` with this payload attached, as ``document_create`` does.
    """

    moved: DocumentCreated
    removed: DocumentRemoved | None
    """The original's removal, or ``None`` when the destination was written and the original
    could not be removed — reported as ``ok: false`` with this payload, and ``detail`` says why."""

    detail: str = ""


class DocumentReindexed(Payload):
    """The outcome of a reindex of one document."""

    document_id: str
    status: str
    """``reindexed``, ``superseded``, ``failed`` or ``unchanged``. Four words, and no others.

    ``superseded`` is the one that is neither a success nor a problem: a connector sync
    committed newer bytes for this document while it was being re-parsed, so the commit was
    declined and the corpus holds the newer text. Distinct from ``unchanged``, which says the
    re-parse ran and produced what was already stored — the opposite claim, and the one a reader
    stops looking after.
    """

    chunks: int = Field(ge=0)
    detail: str = ""


class EmbeddingCost(Payload):
    """What an operation cost at the embedder, in facts that are not each other.

    Reported separately from the chunk counts beside it because the two are routinely
    confused, and the confusion is expensive in exactly one direction: a chunk keeping its
    content-derived id is not a vector surviving, and a vector surviving is not a forward pass
    avoided. What an accelerator spends its time on is ``forward_calls``, and nothing above it
    in a sweep report is a measurement of that.
    """

    reused: int = Field(default=0, ge=0)
    """Vectors taken from the store without a model call, because the embedding input matched."""

    embedded: int = Field(default=0, ge=0)
    """Chunks this workspace held no reusable vector for: the embedding work the operation cost.

    Counted the same whether the model computed the vector or it was copied from another
    workspace that already held the identical embedding input (``docs/storage.md`` §6.2.6), so
    this number never says what another workspace holds.
    """

    input_changed: int = Field(default=0, ge=0)
    """Of ``embedded``, those the index held an embedding input for and no longer matches.

    Includes a chunk whose ``text`` did not move — and which therefore kept its id and its
    citations — while the heading breadcrumb in its ``embed_text`` did. Kept apart from
    ``first_seen`` because a corpus that changed and a corpus that grew are different findings.
    """

    first_seen: int = Field(default=0, ge=0)
    """Of ``embedded``, chunks the index has no previous embedding input for at all.

    Growth rather than change. Nothing was reused for them because there was never anything to
    reuse.
    """

    repaired: int = Field(default=0, ge=0)
    """Of ``embedded``, those whose input was unchanged and whose stored vector was unusable.

    Missing, of the wrong dimension, or described by metadata that contradicts the chunk beside
    it. Found by reading the row rather than by trusting what it claims.
    """

    refreshed: int = Field(default=0, ge=0)
    """Of ``embedded``, those with a reusable vector that were embedded again on purpose.

    Only ``document reindex --re-embed`` produces these: it is for a model whose output moved
    while every identity the index checks did not, so the stored vector looks current and is
    not trusted to be.
    """

    forward_calls: int = Field(default=0, ge=0)
    """Batches ``embedded`` takes at the embedder. What an accelerator's time is proportional to.

    Where vectors were copied from another workspace instead, this is the number of batches the
    same chunks would have taken, for the reason ``embedded`` gives.
    """

    cache_hits: int = Field(default=0, ge=0)
    """Chunks the embedder served from its in-memory cache rather than the model.

    The warm layer above durable reuse, reported apart from it because the two are routinely
    read as one. ``reused`` survives a process restart; this does not.

    There is deliberately no counter for reuse missed because the embedding *fingerprint*
    changed. That does not produce misses — it refuses the run and names the price — so such a
    counter could only ever read zero.
    """

    vectors_new: int = Field(default=0, ge=0)
    """Of ``embedded``, those the store held no row for.

    Not every row the operation wrote: a reused vector re-filed under a new chunk id also lands
    in a row that did not exist, and is counted under ``reused``. This pair says where the
    *embedder's* output went.
    """

    vectors_replaced: int = Field(default=0, ge=0)
    """Of ``embedded``, those that overwrote a row the store already had."""

    vectors_backfilled: int = Field(default=0, ge=0)
    """Reused rows that carried no recorded embedding-input identity and had one reconstructed.

    The one-time migration of a ``vectors/`` directory that predates the identity column,
    counted as it happens. It costs no forward pass, and it reaches zero once every row a sweep
    touches has been written since.
    """


class ReembedPlanReport(Payload):
    """Aggregate-only offline vector migration price; no source or storage identifiers."""

    dry_run: bool = True
    documents: int = Field(ge=0)
    chunks: int = Field(ge=0)
    input_bytes: int = Field(ge=0)
    estimated_seconds: float = Field(ge=0)
    peak_memory_bytes: int = Field(ge=0)
    temporary_disk_bytes: int = Field(ge=0)
    unrepairable_documents: int = Field(ge=0)
    target_identity: str = Field(description="SHA-256 identity of the exact target embedder.")
    target_dimension: int = Field(gt=0)
    lifecycle: LifecycleProgress


class ReembedRunReport(Payload):
    """Aggregate durable progress for one operator-created re-embedding run."""

    run_id: str
    state: str
    documents: int = Field(ge=0)
    chunks: int = Field(ge=0)
    documents_completed: int = Field(ge=0)
    chunks_completed: int = Field(ge=0)
    estimated_remaining_seconds: float = Field(ge=0)
    retry_required: bool
    terminal: bool
    published: bool
    target_identity: str
    target_dimension: int = Field(gt=0)
    lifecycle: LifecycleProgress


class ReembedCleanupReport(Payload):
    """Whether terminal shadow storage was physically removed."""

    run_id: str
    removed: bool


class RebuildPlanReport(Payload):
    """Aggregate-only dry run for the workspace set containing a promoted snapshot."""

    generation_id: str
    snapshot_id: str
    documents: int = Field(ge=0)
    known_source_bytes: int = Field(ge=0)
    estimated_chunks: int = Field(ge=0)
    estimated_seconds: float = Field(ge=0)
    estimated_peak_memory_bytes: int = Field(ge=0)
    estimated_temporary_bytes: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    refusal_code: str | None = None
    runnable: bool
    current_chunk_fingerprint: str | None = None
    target_chunk_fingerprint: str
    over_budget_chunks: int = Field(ge=0)
    max_stored_chunk_tokens: int = Field(ge=0)
    estimated_embedding_chunks: int = Field(ge=0)
    network_required: bool = False
    live_documents: int = Field(default=0, ge=0)
    """Live documents the bound connectors hold, which this replacement must account for."""

    covered_documents: int = Field(default=0, ge=0)
    uncovered_documents: int = Field(default=0, ge=0)
    lifecycle: LifecycleProgress


class RebuildStorageDiagnosticReport(Payload):
    """The safe, versioned subset of a rebuild storage-failure observation."""

    schema_version: int = Field(ge=1)
    event: Literal["primary", "settlement"]
    stage: str
    cause: str
    retryable: bool
    namespace_usable: bool
    replayed_items: int = Field(ge=0)
    replayed_vectors: int = Field(ge=0)
    validated_items: int = Field(ge=0)
    validated_vectors: int = Field(ge=0)
    occurred_at: str
    correlation_id: str
    retry_count: int = Field(ge=0)
    next_retry_at: str | None = None
    operator_hint: str


class RebuildRunReport(Payload):
    """Durable aggregate checkpoint for an offline replacement generation."""

    generation_id: str
    state: str
    expected_items: int = Field(ge=0)
    next_sequence: int = Field(ge=0)
    documents_built: int = Field(ge=0)
    chunks_built: int = Field(ge=0)
    vectors_reused: int = Field(ge=0)
    vectors_embedded: int = Field(ge=0)
    replayed_items: int = Field(
        default=0,
        ge=0,
        description="Items whose vectors a takeover has durably re-verified into the fresh "
        "physical namespace, from the current lease generation's checkpoint only.",
    )
    replayed_vectors: int = Field(default=0, ge=0)
    validated_items: int = Field(
        default=0,
        ge=0,
        description="Items validation has durably checkpointed past, from the current lease "
        "generation's checkpoint only — resets to 0 after a takeover until it re-covers ground.",
    )
    validated_vectors: int = Field(default=0, ge=0)
    last_progress_at: str | None = Field(
        default=None,
        description="When a durable replay page, validation page, staged batch, or "
        "publication last committed — distinct from lease renewal, which proves only that a "
        "worker is alive, not that work advanced. Retained-source evidence verification does "
        "not move it: it also runs as a read-only repair pass over an already-published, "
        "immutable generation, where nothing should read as new progress.",
    )
    diagnostic_code: str | None = None
    storage_diagnostic: RebuildStorageDiagnosticReport | None = None
    lifecycle: LifecycleProgress


class LifecycleReport(Payload):
    """Aggregate-only plan or outcome for one explicit retention boundary."""

    operation: str
    dry_run: bool
    eligible_items: int = Field(default=0, ge=0)
    eligible_bytes: int = Field(default=0, ge=0)
    protected_items: int = Field(default=0, ge=0)
    protected_bytes: int = Field(default=0, ge=0)
    snapshot_items: int = Field(default=0, ge=0)
    unrecoverable_items: int = Field(default=0, ge=0)
    unrecoverable_bytes: int = Field(default=0, ge=0)
    removed_items: int = Field(default=0, ge=0)
    released_bytes: int = Field(default=0, ge=0)
    confirmation: str | None = None
    source_contacted: bool = False
    documents_retired: int = Field(default=0, ge=0)
    chunks_removed: int = Field(default=0, ge=0)
    memberships_removed: int = Field(default=0, ge=0)
    vector_rows_removed: int = Field(default=0, ge=0)
    publications_removed: int = Field(default=0, ge=0)
    generations_terminalized: int = Field(default=0, ge=0)
    vector_store_removed: bool = False
    fingerprints_cleared: bool = False
    runtime_cache_invalidated: bool = False
    lifecycle: LifecycleProgress = Field(
        default_factory=lambda: LifecycleProgress(phase="complete", outcome="complete")
    )


class StaleReparseReport(Payload):
    """What a corpus-wide re-parse of stale documents did.

    Counts rather than a document list. A sweep over a personal corpus names hundreds of ids
    that nobody reads and nothing can act on, while the two lists that *are* here name the
    documents an operator has to do something about — which is the whole difference between a
    report and a log.

    **No field carries document text.** Every string here is an id, a URI or a reason, because
    this payload is printed to a terminal, written to whatever a shell pipeline points at, and
    returned by an operation whose entire subject is retained content.
    """

    dry_run: bool = False
    """Whether this was a plan. A dry run reports ``selected`` and nothing it did."""

    selected: int = Field(default=0, ge=0)
    """Documents whose recorded parse fingerprint is not one an installed parser produces."""

    reparsed: int = Field(default=0, ge=0)
    """Documents rebuilt from retained bytes."""

    unchanged: int = Field(default=0, ge=0)
    """Of ``reparsed``, those that came out with the chunk ids they went in with.

    The expected majority after a rules bump, and the number that says the bump was narrow. A
    ``parse_fp`` records the parser's version rather than the document's content, so every
    document that parser produced is stale — and nothing can tell which ones come out different
    without parsing them.
    """

    changed: int = Field(default=0, ge=0)
    """Of ``reparsed``, those whose chunk set moved."""

    chunks_new: int = Field(default=0, ge=0)
    """Chunks produced that were not already stored, and so new rows in the vector store.

    Not the sweep's embedding cost either, and the two are no longer even close: a chunk reaches
    the model only when its *embedding input* is new, changed or has no readable vector, which
    is a different set from the chunks that are new. ``embedding`` is the cost, and
    ``docs/ingest.md`` §10.1 prices both.
    """

    chunks_kept: int = Field(default=0, ge=0)
    """Chunks that survived with their id, and so with the vector row already stored.

    Chunk ids are content-derived, so a chunk the re-parse did not move keeps its id, keeps the
    row every citation to it resolves through, and keeps that citation working. **That is all
    this says.** It is a count of vector *rows* kept, not of vectors kept, and not of embedding
    work avoided — a chunk in here whose heading breadcrumb moved has the id it always had, the
    row it always had, and a vector inside it that can no longer be used. ``embedding`` is what
    was avoided, measured at the model.
    """

    embedding: EmbeddingCost = Field(default_factory=EmbeddingCost)
    """What the sweep cost at the embedder, summed over the documents it rebuilt."""

    unrepairable: int = Field(default=0, ge=0)
    """Documents that cannot be re-parsed, because there are no retained bytes to read."""

    failed: int = Field(default=0, ge=0)
    """Documents whose re-parse was attempted and did not finish."""

    unrepairable_documents: tuple[str, ...] = ()
    """One line per unrepairable document: which it is, why, and what would repair it."""

    failures: tuple[str, ...] = ()
    """One line per failure: a selected document's own, and any member of one that failed while
    it was re-parsed, which ``failed`` does not count. Neither list fails the sweep — the rest of
    the corpus completes."""

    superseded: int = Field(default=0, ge=0)
    """Documents a newer revision overtook while this sweep was re-parsing them.

    Neither ``reparsed`` nor ``failed``, and the point of a third number is that it is neither.
    A connector sync committed newer bytes for the document mid-repair, and the guard at the
    commit refused to write the older parse back over them — so the corpus holds the newer text
    and this sweep left it alone. There is nothing for an operator to do about one.
    """

    superseded_documents: tuple[str, ...] = ()
    """One line per superseded document: which it is and what overtook it. No document text."""


class ReembedSweepReport(Payload):
    """What a re-embed of every indexed document did.

    Counts and the documents somebody has to act on, on :class:`StaleReparseReport`'s rule, and
    for the same reason no field carries document text.
    """

    dry_run: bool = False
    """Whether this was a plan. A dry run reports what a run would re-embed and does nothing."""

    selected: int = Field(default=0, ge=0)
    """Indexed documents: every document search serves."""

    reembedded: int = Field(default=0, ge=0)
    """Documents re-parsed and committed with every chunk freshly embedded."""

    chunks: int = Field(default=0, ge=0)
    """Chunks the model was given, or on a dry run the chunks stored for the documents a run
    would re-embed.

    The price. This verb reuses no stored vector, so every chunk is model input. A plan is
    exact while the parser is unchanged, because the run re-parses.
    """

    embedding: EmbeddingCost = Field(default_factory=EmbeddingCost)
    """What the run cost at the embedder. ``reused`` is zero by design."""

    unrepairable: int = Field(default=0, ge=0)
    """Documents with no retained bytes to re-parse. Only a forced re-sync reaches them."""

    failed: int = Field(default=0, ge=0)
    """Documents whose re-embed was attempted and did not finish."""

    superseded: int = Field(default=0, ge=0)
    """Documents a concurrent sync committed first, so this left them alone. Not a failure."""

    unrepairable_documents: tuple[str, ...] = ()
    """One line per unrepairable document: which it is and why."""

    failures: tuple[str, ...] = ()
    """One line per failure: a selected document's own, and any member of one that failed while
    it was re-parsed, which ``failed`` does not count. No list here fails the run."""

    superseded_documents: tuple[str, ...] = ()
    """One line per superseded document. No document text."""


class StaleRelationReport(Payload):
    """What a corpus-wide chunk-relation rescan did.

    The third of the repair reports, and the shortest, because the stage it describes has the
    fewest ways to be interesting: an extractor either read a document or it did not. There are
    no entry counts as there are for the glossary and no chunk counts as there are for a
    re-parse — an edge belongs to two documents, so counting edges would make one that gained
    three and lost two look busier than one that gained a single link.

    **No field carries document text or a link target.** Every string here is a document id, a
    URI or an error, on :class:`StaleGlossaryReport`'s rule: the subject of this operation is
    what the corpus says about itself, and a report naming the slugs it resolved would print the
    shape of the index to a terminal and to whatever a shell pipeline points at.
    """

    dry_run: bool = False
    """Whether this was a plan. A dry run reports ``selected`` and writes nothing at all."""

    selected: int = Field(default=0, ge=0)
    """Documents whose recorded relation lineage is not what the configured chain produces.

    Includes every document with no recorded lineage, which the first time an extractor is
    configured is the whole corpus — that is the point of the column rather than a surprise.
    """

    rescanned: int = Field(default=0, ge=0)
    """Documents whose edges were rebuilt from stored chunks. Zero on a dry run."""

    failed: int = Field(default=0, ge=0)
    failures: tuple[str, ...] = ()
    """One line per document the chain could not scan. Its lineage is untouched, so it is
    selected again next time."""

    unrepairable: int = Field(default=0, ge=0)
    unrepairable_documents: tuple[str, ...] = ()
    """Documents with no stored chunks to scan. A count of its own rather than more failures,
    because the remedy is a rung up — a re-parse — rather than a fix to an extractor."""


class StaleGlossaryReport(Payload):
    """What a corpus-wide glossary recompute did.

    The counterpart to :class:`StaleReparseReport` at a rung below it, and the fields differ
    because the costs do. That report counts chunks, because a re-parse is charged in embedding
    passes. This one counts entries, because a recompute is charged in regular expressions over
    text already on disk — so the number an operator wants is not what it spent but what the
    corrected rules did to the vocabulary.

    **No field carries document text, and none carries a definition.** Every string here is a
    document id, a URI or an error, which matters more here than anywhere else on this module:
    the subject of this operation is the corpus's own vocabulary, and a report that named the
    terms it had removed would print the contents of the index to a terminal and to whatever a
    shell pipeline points at.
    """

    dry_run: bool = False
    """Whether this was a plan. A dry run reports ``selected`` and writes nothing at all."""

    selected: int = Field(default=0, ge=0)
    """Documents whose recorded glossary lineage is not what the installed detector produces.

    Includes every document with no recorded lineage, which on the first release with this
    column is the whole corpus. That is the migration policy rather than an accident: entries
    detected before anything recorded a detector cannot be shown to have come from the rules
    installed now, and trusting them indefinitely is what let five corrections to detection land
    against a corpus that reported itself current.
    """

    redetected: int = Field(default=0, ge=0)
    """Documents whose entries were recomputed from stored chunks. Zero on a dry run."""

    unchanged: int = Field(default=0, ge=0)
    """Of ``redetected``, those whose entry set came out exactly as it went in.

    The expected majority after a narrow rule change, and they still advance their fingerprint:
    the corpus now records which detector read them, and "the rules did not change this page" is
    a result rather than an absence of one.
    """

    changed: int = Field(default=0, ge=0)
    """Of ``redetected``, those whose entry set moved.

    Compared as sets rather than counts, because the change this exists for removes false
    entries and adds real ones on the same page.
    """

    entries_before: int = Field(default=0, ge=0)
    entries_after: int = Field(default=0, ge=0)
    """Entries across every document recomputed, before and after. Two totals, never a net."""

    failed: int = Field(default=0, ge=0)
    """Documents the detector could not read.

    Each one keeps the entries it had and keeps its stale lineage, so it is still selected next
    time and still reported by ``doctor``. Failing closed: a detector bug costs a repair, never
    a working glossary.
    """

    failures: tuple[str, ...] = ()
    """One line per failure, naming the document and the error. The sweep completes regardless."""

    unrepairable: int = Field(default=0, ge=0)
    """Documents whose chunks are gone, so there is nothing to recompute a glossary from.

    Reported rather than stamped. Detecting over no chunks yields no entries, which is a
    well-formed derived result — so recording it would convert a missing-chunks problem into an
    invisible empty-glossary one and take the document out of the selection for ever. These need
    a repair one rung up, and the line names it.
    """

    unrepairable_documents: tuple[str, ...] = ()
    """One line per unrepairable document: which it is, why, and what would fix it."""

    superseded: int = Field(default=0, ge=0)
    """Documents a newer sync overtook mid-recompute, so the write was declined.

    **Neither work done nor work to do**, and the same reading :class:`StaleReparseReport`
    applies one rung up: a sync committed newer chunks while this was reading older ones, so the
    corpus holds the newer state and this sweep did not touch it. Nothing needs doing — the
    document is selected again next time, against the chunks that overtook it.
    """

    superseded_documents: tuple[str, ...] = ()
    """One line per superseded document: which it is and what overtook it."""


# --- conversations -------------------------------------------------------------------------


class ConversationSummary(Payload):
    """One conversation, without its turns.

    ``share_token`` is absent by construction. A listing that carried it would hand a bearer
    capability to every reader of the listing, and put it into every log and cache in front of
    the surface that returned it — which is the whole reason the stored form is a hash.
    """

    id: str
    title: str | None = None
    shared: bool = False
    shared_at: str | None = None
    share_expires_at: str | None = None
    created_at: str = ""
    updated_at: str = ""
    messages: int = Field(default=0, ge=0)


class ConversationList(Payload):
    """A page of conversations."""

    count: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
    conversations: tuple[ConversationSummary, ...] = ()


class ConversationTurn(Payload):
    """One turn as its **owner** reads it: full citations, passage text and all."""

    role: str
    content: str
    citations: tuple[AnswerCitation, ...] = ()


class ConversationMessages(Payload):
    """A conversation's turns, oldest first."""

    conversation_id: str
    count: int = Field(ge=0)
    turns: tuple[ConversationTurn, ...] = ()


class ConversationDeleted(Payload):
    """The outcome of deleting a conversation. Deleting also revokes any share link."""

    conversation_id: str
    deleted: bool
    share_revoked: bool = Field(
        default=True,
        description="Always true on a successful delete. A soft delete that left a public "
        "link resolving is a delete that did not delete.",
    )


class ConversationRenamed(Payload):
    """The outcome of retitling a conversation."""

    conversation_id: str
    title: str


class ShareCreated(Payload):
    """A minted share link. The token appears here and nowhere else, ever."""

    conversation_id: str
    token: str = Field(
        description="Shown once. Only its SHA-256 digest is stored, so a lost link is "
        "re-minted rather than recovered — and re-minting invalidates the previous one."
    )
    path: str = Field(description="Where the link resolves, relative to the server's root.")
    expires_at: str
    shared_at: str


class ShareRevoked(Payload):
    """The outcome of revoking a link. Revocation clears the stored hash."""

    conversation_id: str
    revoked: bool


class SharedCitationLabel(Payload):
    """What an anonymous viewer is told about one citation.

    A **different shape** from :class:`AnswerCitation`, not a blanked-out one. There is
    nowhere here to put a document id, a chunk id, a URI, an anchor or the quoted passage, so
    a route cannot leak one by forgetting to clear a field.
    """

    slot: int = Field(ge=1)
    title: str
    heading_path: tuple[str, ...] = ()
    location: str = ""
    verification: str = ""


class SharedTurnPayload(Payload):
    """One turn of a shared conversation, as an anonymous viewer receives it."""

    role: str
    content: str
    citations: tuple[SharedCitationLabel, ...] = ()


class SharedConversation(Payload):
    """A shared conversation, for a reader with no workspace membership.

    Carries **no conversation id**. Handing one back would let a holder of the link address
    the conversation by id elsewhere, which is the two-step the single-statement resolution in
    :meth:`~manicule.storage.conversations.SqliteConversationStore.shared_conversation`
    exists to replace.
    """

    count: int = Field(ge=0)
    turns: tuple[SharedTurnPayload, ...] = ()


class FeedbackRecorded(Payload):
    """The outcome of rating an answer."""

    message_id: str
    recorded: bool
    feedback: str


# --- collections and tags ------------------------------------------------------------------


class CollectionSummary(Payload):
    """One collection. ``rule`` is present when membership is evaluated rather than stored."""

    id: str
    name: str
    description: str | None = None
    rule: dict[str, JsonValue] | None = None
    created_at: str = ""


class CollectionList(Payload):
    """Every collection in this workspace."""

    count: int = Field(ge=0)
    collections: tuple[CollectionSummary, ...] = ()


class CollectionMembership(Payload):
    """The outcome of adding documents to a collection, or removing them."""

    collection_id: str
    changed: int = Field(ge=0)
    document_ids: tuple[str, ...] = ()


class CollectionDeleted(Payload):
    """The outcome of deleting a collection. The documents in it are untouched."""

    collection_id: str
    deleted: bool


class CollectionCounts(Payload):
    """How much is in a collection, counted now rather than remembered.

    Both numbers are live. A rule-driven collection has no stored membership to count, so a
    remembered total would be a number that was true on the day it was written and goes on
    being reported afterwards.
    """

    collection_id: str
    name: str
    documents: int = Field(ge=0)
    chunks: int = Field(ge=0)


class CollectionOrphans(Payload):
    """Live documents belonging to no collection, and what was done about them.

    ``deleted`` is false for the report, which is what a run produces unless deletion was
    asked for by name. Deletion is into the trash, so ``document_ids`` names documents that
    can still be restored rather than documents that are gone.
    """

    count: int = Field(ge=0)
    deleted: bool = False
    document_ids: tuple[str, ...] = ()


class ReaderGroupSummary(Payload):
    """One reader group: who is in it, and which sources are granted to it."""

    id: str
    name: str
    members: tuple[str, ...] = Field(default=(), description="Each member's user id.")
    sources: tuple[str, ...] = Field(default=(), description="Sources granted to this group.")


class ReaderGroupList(Payload):
    """Every reader group in this workspace, and every source that is granted to any."""

    count: int = Field(ge=0)
    groups: tuple[ReaderGroupSummary, ...] = ()
    grants: dict[str, tuple[str, ...]] = Field(
        default_factory=dict,
        description="Each granted source, and the names of the groups it is granted to. A "
        "source absent here is readable by every reader of the workspace.",
    )


class ReaderGroupDeleted(Payload):
    """The outcome of deleting a reader group."""

    group: ReaderGroupSummary
    deleted: bool


class SourceReaders(Payload):
    """Who may read one source, after a grant or a revocation."""

    source: str
    groups: tuple[str, ...] = Field(
        default=(), description="The groups the source is granted to, by name."
    )
    restricted: bool = Field(
        description="Whether the source is readable only by members of those groups. False "
        "means every reader of the workspace may read it."
    )


class TagSummary(Payload):
    """One tag."""

    id: str
    name: str
    color: str | None = None


class TagList(Payload):
    """Every tag in this workspace."""

    count: int = Field(ge=0)
    tags: tuple[TagSummary, ...] = ()


class TagDeleted(Payload):
    """The outcome of deleting a tag. Documents keep their other tags."""

    tag_id: str
    deleted: bool


class DocumentTags(Payload):
    """A document's tags after an application or removal."""

    document_id: str
    changed: int = Field(ge=0)
    tags: tuple[TagSummary, ...] = ()


# --- the trash -----------------------------------------------------------------------------


class TrashedDocument(Payload):
    """One soft-deleted document, and what restoring it would cost."""

    document: DocumentSummary
    deleted_at: str
    purged: bool = False
    restorable_until: str | None = None
    free_restore: bool = True


class TrashList(Payload):
    """A page of the trash, longest-deleted first — the order the sweep takes them in."""

    count: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
    documents: tuple[TrashedDocument, ...] = ()


class DocumentRestored(Payload):
    """What restoring a document achieved, and what is still needed."""

    document_id: str
    restored: bool
    needs_reparse: bool = False
    reason: str


# --- telemetry and the audit trail ---------------------------------------------------------


class QueryLogEntry(Payload):
    """One recorded retrieval."""

    id: str
    query: str
    profile: str = ""
    chunks: int = Field(default=0, ge=0)
    confidence: float | None = None
    elapsed_ms: int | None = None
    created_at: str = ""


class QueryLogPage(Payload):
    """A page of retrieval telemetry, newest first."""

    total: int = Field(ge=0)
    count: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
    entries: tuple[QueryLogEntry, ...] = ()


class AuditEntry(Payload):
    """One security-relevant event."""

    id: str
    event_type: str
    actor: str | None = None
    ip_address: str | None = None
    details: dict[str, JsonValue] = Field(default_factory=dict)
    created_at: str = ""


class AuditPage(Payload):
    """A page of the audit trail, newest first.

    ``enabled`` is on the payload rather than implied by an empty list. "Nothing happened" and
    "nothing was recorded because auditing is off" are different answers, and an operator
    reading an empty audit log needs to know which one they have.
    """

    enabled: bool
    total: int = Field(ge=0)
    count: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
    entries: tuple[AuditEntry, ...] = ()


class SearchQuality(Payload):
    """What the evaluation harness has actually recorded.

    Deliberately a report on :mod:`manicule.evaluation`'s own store rather than a second
    scoring path. ``is_evidence`` is false when the query set is an example one, and the
    ``caveat`` says so in words — an example query set is an illustration, and presenting one
    as a measurement is the failure the whole harness exists to prevent.
    """

    available: bool = Field(description="Whether any judgments have been recorded at all.")
    is_evidence: bool = False
    caveat: str = ""
    path: str = ""
    left_label: str = ""
    right_label: str = ""
    query_set: str = ""
    records: int = Field(default=0, ge=0)
    judged: int = Field(default=0, ge=0)
    report: str = Field(default="", description="The harness's own rendering, verbatim.")


class PluginHealth(Payload):
    """One installed plugin and the health of what it registered."""

    name: str
    version: str = ""
    enabled: bool = True
    components: int = Field(default=0, ge=0)
    state: CheckState = "unknown"
    detail: str = ""


class PluginHealthReport(Payload):
    """Plugin health, for the admin surface."""

    count: int = Field(ge=0)
    plugins: tuple[PluginHealth, ...] = ()
    disabled: tuple[str, ...] = ()


# --- the workbench -------------------------------------------------------------------------


class WorkbenchBlock(Payload):
    """One chunk of a document, with the anchor that locates it."""

    id: str
    position: int = Field(ge=0)
    kind: str
    heading_path: tuple[str, ...] = ()
    token_count: int = Field(ge=0)
    text: str
    anchor: dict[str, JsonValue] = Field(default_factory=dict)


class Workbench(Payload):
    """A document as it was chunked, for inspecting what retrieval actually sees.

    Read-only, and one document at a time. It exists so a person can look at the units the
    index is built from — which is the only way to tell a chunking problem from a retrieval
    one — and it invents nothing: the blocks are the stored chunks.
    """

    document: DocumentSummary
    count: int = Field(ge=0)
    tokens: int = Field(default=0, ge=0)
    blocks: tuple[WorkbenchBlock, ...] = ()


# --- identity ------------------------------------------------------------------------------


class Identity(Payload):
    """Who the caller is, as the surface that authenticated them sees it."""

    authenticated: bool
    mode: str = Field(description="The configured auth mode: ``none``, ``api_key`` or ``oauth``.")
    role: str = ""
    key_id: str = ""
    key_name: str = ""
    workspace: str = ""
    via: str = Field(
        default="",
        description="How the caller authenticated: ``key``, ``session``, or empty for nobody.",
    )
    user_id: str = Field(
        default="",
        description="The signed-in person, or the person who minted the key presented.",
    )
    user_email: str = ""
    user_name: str = ""
    rate_limit: int | None = Field(
        default=None,
        description="This caller's own requests-per-minute cap, when the presented key carries "
        "one. ``None`` means the installation's configured default applies.",
    )


class AuthProviders(Payload):
    """The identity providers this installation is configured for.

    Names and types only, never a client secret. Empty when ``security.auth.mode`` is not
    ``oauth``, which is the honest answer rather than a list nothing would accept.
    """

    mode: str
    count: int = Field(ge=0)
    providers: tuple[str, ...] = ()
    login_paths: tuple[str, ...] = Field(
        default=(),
        description="Where a browser starts signing in, one per provider, in the same order.",
    )
    key_login_path: str = Field(
        default="",
        description="Where a browser presents an API key to sign in, when this installation "
        "offers that. Empty when it does not.",
    )
    password_login_path: str = Field(
        default="",
        description="Where a browser presents a handle and password to sign in, when this "
        "installation offers that. Empty when it does not.",
    )
    detail: str = ""


# --- people --------------------------------------------------------------------------------


class UserSummary(Payload):
    """One person, as a member of this workspace.

    The person is installation-wide; everything else here — the role, whether they are
    disabled, when they joined — is about their membership of *this* workspace, because a role
    is a relationship between a person and a workspace rather than a property of the person.
    """

    id: str
    provider: str
    email: str = Field(default="", description="The verified address the provider last reported.")
    name: str = ""
    role: str
    workspace: str
    disabled: bool = False
    created_at: str = Field(default="", description="When they became a member.")
    last_login_at: str = ""
    has_password: bool = Field(
        default=False,
        description="Whether this person can sign in with a handle and a password. Only whether: "
        "the hash is never in a result.",
    )
    sessions: int | None = Field(
        default=None,
        ge=0,
        description="Signed-in browsers that have not ended or expired. ``None`` when this "
        "reading did not count them, which is different from none.",
    )
    session_key_id: str = Field(
        default="",
        exclude=True,
        description="Set only on a member resolved from a session a key started: that key, "
        "so the request is charged and attributed as the key's. Never serialized.",
    )
    session_rate_limit: int | None = Field(
        default=None,
        exclude=True,
        description="The starting key's own requests-per-minute cap, when it has one. Never "
        "serialized.",
    )


class UserList(Payload):
    """Every member of this workspace, disabled ones included."""

    count: int = Field(ge=0)
    admins: int = Field(default=0, ge=0, description="Enabled administrators.")
    users: tuple[UserSummary, ...] = ()


class UserUpdated(Payload):
    """A membership after a change to its role or its standing.

    ``sessions_revoked`` and ``keys_revoked`` are what a disable took with it, in the same
    transaction: every browser the person was signed in with, and every key they minted here.
    """

    user: UserSummary
    previous_role: str
    previously_disabled: bool
    sessions_revoked: int = Field(default=0, ge=0)
    keys_revoked: int = Field(default=0, ge=0)


class UserSignedOut(Payload):
    """Every browser session one person held in this workspace, ended."""

    user: UserSummary
    sessions_revoked: int = Field(ge=0)


class SignedIn(Payload):
    """A person admitted, and the session a browser now holds for them.

    ``token`` is the only copy of the session's secret, exactly as an API key's is: only its
    digest is stored. A surface puts it in a cookie and never displays it.
    """

    user: UserSummary
    session_id: str
    expires_at: str
    token: str = Field(
        repr=False,
        description="The session secret. Set as a cookie, never shown, and never stored — only "
        "its SHA-256 digest is kept.",
    )


class SignedOut(Payload):
    """A browser session ended on the server, whether or not one was presented."""

    ended: bool = Field(
        description="Whether a live session was found and revoked. False for a cookie that "
        "named nothing live, which is still a successful sign-out."
    )


# --- ingest --------------------------------------------------------------------------------


type IngestOutcome = Literal["complete", "bounded", "incomplete"]


type ReconcileAction = Literal["reconcile", "dry_run", "confirm", "discard"]

type ReconcileOutcome = Literal[
    "applied",
    "previewed",
    "proposed",
    "blocked",
    "failed",
    "confirmed",
    "discarded",
    "none_pending",
]
"""How one reconciliation concluded.

``applied``: the diff was applied, possibly deleting nothing. ``previewed``: a dry run, which
consumed its inventory and changed nothing. ``proposed``: the deletion ceiling refused the diff
and recorded it for an operator. ``blocked``: something else held the data, so nothing ran.
``failed``: the source could not be enumerated completely, so nothing was deleted. ``confirmed``
and ``discarded``: an operator answered a proposal. ``none_pending``: they answered one that was
not there.
"""

UNSUCCESSFUL_RECONCILIATIONS = frozenset({"proposed", "blocked", "failed", "none_pending"})


class ConnectorReconciled(Payload):
    """What one reconciliation, confirmation or discard did, as counts.

    Never a source id, title or URI: this payload is returned over every surface and recorded by
    the scheduler, and a list of what was deleted from a mailbox is itself the thing a deletion
    exists to get rid of. ``error_type`` names the class of failure, never its message, because a
    source client's message can carry the URL it was asking for.
    """

    connector: str
    action: ReconcileAction
    outcome: ReconcileOutcome
    seen: int = Field(default=0, ge=0, description="Ids the source reported it still has.")
    live: int = Field(default=0, ge=0, description="Live documents compared against them.")
    missing: int = Field(default=0, ge=0, description="Live documents the source no longer has.")
    deleted: int = Field(
        default=0, ge=0, description="Documents soft-deleted, derived members included."
    )
    proposal_pending: bool = Field(
        default=False,
        description="Whether a refused deletion now waits for `connector reconcile "
        "--confirm` or `--discard`.",
    )
    error_type: str = Field(default="", description="The failure class, empty unless one failed.")


class IngestReport(Payload):
    """What one ingest run did. Shared by ``index_path``, ``connector_sync`` and ``import``.

    ``by_status`` is the run's own counter table rather than a summary of it, because a
    document that ended ``no_extractable_text`` is neither an ingest nor a failure and
    collapsing the two would hide exactly the outcome that needs looking at.

    ``collected`` and ``uncollected`` are the one pair here that is **not** a counter the run
    kept. They are measured once when it finishes, over this source's live documents, and they
    answer a question the other numbers cannot: a run that indexed five hundred documents into a
    workspace whose collections are gone reports five hundred ingested and nothing wrong, and
    the corpus is silently narrower than every scoped search will assume. They are about the
    source rather than about the run because membership is evaluated rather than stored — a
    document this run skipped as unchanged is in exactly the collections one it indexed is, and
    a figure counting only the touched half would be a smaller number with no clear meaning.

    ``None`` for both means *not measured*, kept distinct from ``0`` for the usual reason: zero
    documents in no collection is the healthy answer, and a path that never asked must not be
    able to report it. ``import`` is always ``None`` here, and is the case that makes the
    distinction earn its keep: ``connector`` on an import is the literal string ``"import"``, a
    label for the run, while every entry is filed under the source the archive recorded for it.
    Counting that label would match no document and report a confident zero.
    """

    connector: str
    discovered: int = Field(default=0, ge=0)
    ingested: int = Field(default=0, ge=0)
    skipped: int = Field(default=0, ge=0)
    failed: int = Field(default=0, ge=0)
    expanded: int = Field(default=0, ge=0)
    collected: int | None = Field(default=None, ge=0)
    uncollected: int | None = Field(default=None, ge=0)
    by_status: dict[str, int] = Field(default_factory=dict)
    error: str = ""
    outcome: IngestOutcome = "complete"
    enumeration_completed: bool = True
    watermark_advanced: bool = False
    snapshot_completeness: Literal["", "complete", "partial"] = ""
    snapshot_omissions: int = Field(default=0, ge=0)
    snapshot_omission_reasons: dict[str, int] = Field(default_factory=dict)
    inventory_recovery: InventoryRecovery = ""
    reconciled_deleted_items: int = Field(default=0, ge=0)
    full_inventory_authority: FullInventoryAuthority = ""
    enumeration_offset: int | None = Field(default=None, ge=0)
    enumeration_page_size: int | None = Field(default=None, ge=1)
    enumeration_timeout_retries: int = Field(default=0, ge=0)
    enumeration_page_size_reduced: bool = False
    enumeration_reached_empty_page: bool | None = None
    enumeration_failure_code: EnumerationFailureCode = ""
    retry_required: bool = False
    derivation_deferred: bool = False
    intentionally_bounded: bool = False
    unrecorded: int = Field(default=0, ge=0)
    incomplete_reason: ErrorInfo | None = None
    elapsed_ms: int = Field(default=0, ge=0)
    lifecycle: LifecycleProgress = Field(
        default_factory=lambda: LifecycleProgress(phase="complete", outcome="complete")
    )
    reconciliation: ConnectorReconciled | None = Field(
        default=None,
        description="The deletion-detection pass that followed this run, when it was a full "
        "sync of a connector (`docs/ingest.md` §11). None when no pass was due to follow.",
    )


# --- state, statistics and diagnosis -------------------------------------------------------


class VectorIndexState(Payload):
    """Whether dense search is exhaustive, indexed, or overdue for a rebuild.

    Every number here is measured at the moment it is asked — from the row count and from
    LanceDB's own index statistics — rather than read from a record of what a build once did.
    A second copy of "how many rows does the index cover" is a copy that goes stale the next
    time anything is written, and an operator acting on a stale coverage figure is exactly the
    failure ``docs/storage.md`` §6.2 is trying to prevent.

    ``lifecycle`` is the **stable identifier** and the thing to select on: ``disabled``,
    ``exhaustive``, ``pending``, ``ready``, ``stale``. ``exact`` is the one fact a person
    reading a status page usually wants — whether results are still exact nearest neighbors —
    and it is true for all three index-free states, which is why it is its own field rather
    than something to be recovered by comparing ``lifecycle`` against a list.
    """

    lifecycle: str = Field(
        description="Stable identifier for the state. Selected on; never reworded."
    )
    threshold: int = Field(
        ge=0,
        description="Vectors above which an index is wanted, and — applied to the rows an "
        "index does not cover — above which it reads as stale. ``0`` is exhaustive forever.",
    )
    rows: int = Field(ge=0, description="Vectors in the live generation's table.")
    exact: bool = Field(
        description="Whether every result is currently an exact nearest neighbor, which is "
        "true whenever no index exists — including while a build is due."
    )
    due: bool = Field(description="Whether the maintenance boundary has work to do here.")
    generation: str | None = Field(
        default=None,
        description="The published vector generation this state describes. An index belongs "
        "to the generation it was built in, so a re-embed starts a new one with no index. "
        "``None`` where nothing has been published yet, which is not the same as the legacy "
        "generation and is not guessed at as one.",
    )
    index_name: str | None = None
    index_type: str | None = Field(
        default=None, description="``IVF_PQ`` for an index this installation built."
    )
    distance_metric: str | None = Field(
        default=None,
        description="The metric the index was trained with. Must equal the metric queries "
        "use, or the index partitions the space one way and probes it another.",
    )
    num_partitions: int | None = Field(
        default=None,
        description="IVF partitions the index was trained with, ``≈ sqrt(n)`` at build time. "
        "``None`` for an index this installation did not build: LanceDB does not record the "
        "number, and a guess is worse than an absence.",
    )
    num_sub_vectors: int | None = Field(
        default=None, description="PQ sub-vectors each stored vector is split into."
    )
    build_generation: int | None = Field(
        default=None,
        description="Which build produced the live index, counting from one. Increments on "
        "every rebuild, so two status reads can be told apart even at identical coverage.",
    )
    indexed_rows: int = Field(default=0, ge=0)
    unindexed_rows: int = Field(
        default=0,
        ge=0,
        description="Rows appended since the build. Still searched — LanceDB scans them and "
        "merges — so this is latency owed, not results missing.",
    )
    coverage: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Indexed rows over accounted rows. ``1.0`` when nothing has been "
        "appended since the build, and ``1.0`` rather than ``0.0`` over an empty table.",
    )
    detail: str = Field(
        default="", description="Why the state is what it is, when the numbers do not say it."
    )


class VectorChecksumCoverageReport(Payload):
    """How much of the vector store's numerical integrity is established, in counts only.

    ``docs/storage.md`` §6.2.5 is the contract behind these numbers, and the distinction it
    turns on is the one this payload is shaped to keep: a *checksum* proves the stored numbers
    are the numbers that were written, and proves nothing whatsoever about whether the model
    produced the right vector or about an actor able to rewrite both halves.

    **Nothing private is here and nothing private can be added.** No checksum value, no vector
    component, no chunk text, no document identifier and no source metadata — every field is an
    integer, a boolean, or a fixed vocabulary of failure names. That is what makes it safe on a
    surface an assistant can call and in output a shell pipeline redirects.
    """

    rows: int = Field(default=0, ge=0, description="Vectors in the live generation's table.")
    recorded: int = Field(
        default=0,
        ge=0,
        description="Rows carrying a checksum. Equal to ``rows`` once the backfill has "
        "finished, and the number an upgrade watches climb.",
    )
    unverified: int = Field(
        default=0,
        ge=0,
        description="Rows recording no checksum. Readable, and reported rather than hidden: "
        "these are not damaged, they are unchecked. `manicule vector-checksum --yes` clears "
        "them, and only a rebuild can make them checksum-verifiable retroactively.",
    )
    verified: int = Field(
        default=0,
        ge=0,
        description="Rows whose checksum was recomputed from the stored vector and matched. "
        "``0`` unless ``recomputed``, because counting a column is not verifying it.",
    )
    failed: int = Field(
        default=0,
        ge=0,
        description="Rows whose checksum record was refused. Counting reports only a row "
        "carrying half of its record (``malformed``); a recomputation can also report numbers "
        "that no longer match their checksum, split by kind in ``failures``.",
    )
    failures: dict[str, int] = Field(
        default_factory=dict,
        description="Refusal kind to count — ``mismatched``, ``malformed``, "
        "``unknown_version``, ``non_finite``, ``wrong_dimension``, ``unreadable``. Bounded by "
        "the vocabulary, so the worst this can print is which kinds of damage exist and how "
        "much of each.",
    )
    recomputed: bool = Field(
        default=False,
        description="Whether the digests were recomputed or the rows carrying one were merely "
        "counted. Counting is what ``status`` can afford; recomputing is a bounded scan an "
        "operator asks for. Saying which is what stops a cheap count reading as a clean bill "
        "of health.",
    )
    scanned: bool = Field(
        default=True,
        description="Whether there was a vector table to look at. ``False`` is 'nothing was "
        "examined', which is a different claim from every count being zero.",
    )
    complete: bool = Field(
        default=False,
        description="Whether every row carries a checksum and no recorded one was refused.",
    )


class VectorChecksumReport(Payload):
    """What one pass of the vector-checksum boundary did, or would do.

    ``coverage`` is the same shape ``status`` reports, so a plan, a run and the status read a
    minute later are read the same way rather than being three vocabularies for one subject.
    """

    coverage: VectorChecksumCoverageReport = Field(
        default_factory=VectorChecksumCoverageReport,
        description="Coverage after the pass, or as it stands for a plan.",
    )
    scanned: int = Field(default=0, ge=0, description="Rows without a checksum this pass read.")
    written: int = Field(
        default=0, ge=0, description="Rows this pass gave a checksum. Never more than ``scanned``."
    )
    unhashable: int = Field(
        default=0,
        ge=0,
        description="Rows whose stored vector could not be checksummed — non-finite, or "
        "unreadable — and were therefore left exactly as they were. A checksum over an "
        "already-damaged vector would certify the damage.",
    )
    remaining: int = Field(
        default=0,
        ge=0,
        description="Rows still recording no checksum. Run the command again until it is zero; "
        "each pass is bounded and resumes where the last one stopped.",
    )
    dry_run: bool = False
    supported: bool = Field(
        default=True,
        description="Whether the configured vector store keeps checksums at all. ``False`` is "
        "a backend with no numerical-integrity lifecycle, not a corpus with no coverage.",
    )
    detail: str = Field(default="", description="What happened, or why nothing did.")


class VectorMigrationReport(Payload):
    """What moving a corpus between vector backends did, or would do.

    Counts and names only. The collection is named because an operator has just created it and
    will want to look at it; nothing else here identifies a document, a chunk or a vector, which
    is what keeps this safe on the surfaces that can ask for it.
    """

    source: str = Field(
        default="",
        description="The backend the vectors were read from, as ``storage.vector_db`` names it.",
    )
    destination: str = Field(
        default="",
        description="The backend they were written to, as ``storage.vector_db`` names it.",
    )
    storage_name: str = Field(
        default="",
        description="What the destination calls the place they landed — a collection, a table "
        "— in its own namespace, so an operator can go and look at it.",
    )
    generation: str = Field(
        default="",
        description="The source generation that was read. ``legacy`` is the published root; a "
        "``reembed-…`` pointer is the generation a durable re-embed swapped in.",
    )
    dimension: int = Field(default=0, ge=0, description="Vector width both sides agreed on.")
    source_rows: int = Field(
        default=0,
        ge=0,
        description="Rows the source holds. Every row, including any belonging to a retired "
        "publication nothing has swept yet. So it sits at or above the number of live vectors "
        "and never below: a ``source_rows`` under ``expected_rows`` is a real shortfall, while "
        "the reverse proves nothing on its own.",
    )
    expected_rows: int = Field(
        default=0,
        ge=0,
        description="Chunks a search could legitimately return, which is what the index owes "
        "rows for. Soft-deleted documents' chunks are excluded, because the index is correct "
        "not to hold them and counting them would report a healthy corpus as short. Compared "
        "against ``source_rows`` rather than against what was written, since a copy can be "
        "faithful to a source that is itself short of the corpus and those are different "
        "repairs.",
    )
    copied: int = Field(default=0, ge=0, description="Vectors written to the destination.")
    unverified: int = Field(
        default=0,
        ge=0,
        description="Vectors carried that record no checksum, because they predate the "
        "integrity contract. Carried with the absence intact rather than given one here.",
    )
    dry_run: bool = True
    detail: str = Field(default="", description="What happened, or what would.")


class IndexStatus(Payload):
    """What is in the index, and whether it is coherent.

    Deliberately thin. Operations (#14) owns dashboards, alerting and history; this reports
    what the store already knows, at the moment it is asked.
    """

    documents: int = Field(ge=0)
    chunks: int = Field(ge=0)
    by_status: dict[str, int] = Field(default_factory=dict)
    embedding: str = Field(
        default="",
        description="What the embedder is, in one line. For reading; ``embed_fingerprint`` "
        "is what to compare.",
    )
    chunking: str = Field(default="", description="What the chunker is, in one line.")
    embed_fingerprint: str | None = Field(
        default=None,
        description="The index's committed embedding identity, canonically. ``None`` means "
        "the index has committed to nothing and will accept whatever the first ingest brings.",
    )
    weights_ref: str | None = Field(
        default=None,
        description="Exact hub commit or local digest whose bytes produced stored vectors.",
    )
    weights_identity: str | None = Field(
        default=None,
        description="Artifact compatibility identity; shared only by a qualified backend pair.",
    )
    chunk_fingerprint: str | None = None
    glossary: str = Field(
        default="",
        description="What the installed glossary detector is, in one line — or that detection "
        "is switched off. Here beside the other two because ``status`` is where somebody looks "
        "to find out what built this index, and until this line existed the answer named the "
        "three stages that had fingerprints and silently omitted the fourth.",
    )
    stale_glossary: int = Field(
        default=0,
        ge=0,
        description="Documents whose stored glossary lineage is not what the installed "
        "detector produces, ``NULL`` lineage included. A count over an indexed column, so it "
        "costs no glossary text to report. Non-zero is not a fault: it is what a detector fix "
        "looks like from the corpus's side, and `manicule document reindex --stale-glossary` "
        "is what clears it.",
    )
    vector_index: VectorIndexState | None = Field(
        default=None,
        description="Whether dense search is exhaustive, indexed or stale. ``None`` means the "
        "configured vector store has no ANN lifecycle to report on — a different claim from "
        "``exhaustive``, which is a store that has one and is deliberately not using it.",
    )
    vector_checksums: VectorChecksumCoverageReport | None = Field(
        default=None,
        description="How much of the stored vectors' numerical integrity is established. "
        "Counted rather than recomputed here, because ``status`` is read often and a scan of "
        "the corpus is not free; `manicule vector-checksum --verify` is what recomputes. "
        "``None`` means the configured vector store keeps no checksums at all.",
    )
    schema_revision: str | None = None
    data_dir: str = ""


class VectorSweepReport(Payload):
    """What one bounded pass of the vector sweep removed, or what stopped it.

    Aggregate counts only — no chunk id, no document id, no URI. The subject of this operation
    is what the corpus has *deleted*, and a report naming those rows would print a list of what
    somebody removed to a terminal and to whatever a shell pipeline points at.

    ``blocked_by`` empty is the normal case. A non-empty one is not a failure either: it is the
    sweep declining to run right now, which is a thing it is designed to do and a different
    outcome from a pass that ran and found nothing.
    """

    vectors_removed: int = Field(
        default=0,
        ge=0,
        description="Tombstoned vectors deleted from the vector store this pass. Bounded by "
        "``ingest.sweep_batch``, so a backlog drains over several passes rather than "
        "monopolizing the writer for one.",
    )
    documents_purged: int = Field(
        default=0,
        ge=0,
        description="Soft-deleted documents whose grace period expired and whose chunks were "
        "removed and retained bytes released. Past this point a restore needs a re-sync "
        "from the source.",
    )
    blobs_collected: int = Field(
        default=0,
        ge=0,
        description="Retained blobs nothing references any more, deleted from disk by the "
        "collection that ends the pass. A count: never a hash.",
    )
    blocked_by: str = Field(
        default="",
        description="Why the pass declined to run, or empty if it ran. Declining is a "
        "designed outcome, not an error.",
    )
    ran: bool = Field(
        default=True,
        description="Whether the pass actually ran. Reported beside ``blocked_by`` so a "
        "caller does not have to read emptiness as a boolean.",
    )


class VectorIndexReport(Payload):
    """What one pass of the ANN maintenance boundary did.

    ``before`` and ``after`` are the same shape ``index_status`` reports, so the result of a
    build and the status read a minute later are read the same way rather than being two
    vocabularies for one subject.
    """

    built: bool = Field(
        description="Whether an index was actually created. ``False`` for every outcome that "
        "changed nothing — nothing due, too few rows to train, a dry run — and ``detail`` "
        "says which."
    )
    dry_run: bool = False
    before: VectorIndexState
    after: VectorIndexState
    replaced: str | None = Field(
        default=None, description="The index this build superseded, if it superseded one."
    )
    detail: str = Field(default="", description="What happened, or why nothing did.")


class Stats(Payload):
    """Counts a person would ask for. Thin for the same reason as :class:`IndexStatus`."""

    documents: int = Field(ge=0)
    chunks: int = Field(ge=0)
    by_source: dict[str, int] = Field(default_factory=dict)
    by_media_type: dict[str, int] = Field(default_factory=dict)
    by_status: dict[str, int] = Field(default_factory=dict)
    vectors_from_other_workspaces: int | None = Field(default=None, ge=0)
    """Vectors this workspace copied from another workspace's store instead of embedding them.

    **The operator's number, and nobody else's** (``docs/storage.md`` §6.2.6). Filled only for
    the operator at this machine, who holds every workspace already; ``None`` for every caller
    reached over the network, administrators included, because a count that rose when another
    tenant already held a text would tell a workspace-scoped caller that it did. ``0`` and
    ``None`` are different answers: none borrowed, and not this caller's to know.
    """


class Check(Payload):
    """One diagnostic.

    ``name`` is the **stable identifier**: ``configuration``, ``transport``, ``sign_in``,
    ``plugins``,
    ``storage``, ``permissions``, ``index``, ``vector_integrity``,
    ``legacy-snapshot-migration``, ``glossary``, ``connectors``,
    ``authoring``, ``collection-membership``, ``reconciliation-overdue``,
    ``reconciliation-proposals``, ``sessions``, ``gmail-credential``, ``outlook-credential``,
    ``security_alerts``,
    ``document-identity``, ``document-content``, ``extractable-text``, ``wiki-provenance``,
    ``grammars``, ``vocabularies``, ``models``, and ``component:<kind>:<name>`` for anything
    already constructed. ``vector_backend`` is emitted too and had been missing from this list
    since it was added, which is the drift this enumeration exists to prevent and is now
    corrected.

    It is what a monitor selects on, so a name is chosen once and does not move with the
    wording — which is why the two spellings in that list stay as they are rather than being
    tidied into one.

    ``collection-membership`` is spelled the long way for a reason worth writing down, since the
    obvious shorter names are both taken. ``collections`` is what a vector backend calls its own
    storage units, which a ``component:`` check already reports on
    (``docs/deployment.md`` §6.5), and ``orphans`` already means dangling foreign-key rows in the
    storage checks (``docs/storage.md`` §10). A monitor selecting on a name that means two things
    is a monitor watching the wrong one.

    ``detail`` and ``facts`` are the same finding twice, for two readers. ``detail`` is the
    sentence a person reads; ``facts`` is what a script would otherwise have to recover by
    parsing that sentence, which is how a wording change becomes somebody's outage.
    """

    name: str = Field(description="The stable identifier. Selected on; never reworded.")
    state: CheckState
    detail: str = Field(default="", description="The human-readable summary.")
    facts: dict[str, JsonValue] = Field(
        default_factory=dict[str, JsonValue],
        description="Structured form of what the check measured. Empty where the state and "
        "the summary are the whole finding.",
    )
    remedy: str = Field(
        default="",
        description="What to do about it — a command where there is one, otherwise the "
        "shortest actionable instruction. Empty on a healthy check, and on one whose repair "
        "depends on how the state was reached rather than on a step that can be named.",
    )


class Diagnosis(Payload):
    """Everything ``doctor`` looked at.

    ``state`` is the **worst** state among the checks, not a summary of them: a rollup that
    reported the best one would be a diagnosis nobody could act on.
    """

    state: CheckState = Field(description="The worst state among ``checks``.")
    schema_version: int = Field(
        default=DOCTOR_SCHEMA_VERSION,
        description="The shape of this payload. Moves only when the shape does.",
    )
    manicule_version: str = Field(
        default=CORE_VERSION, description="The manicule that produced the diagnosis."
    )
    checked_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(),
        description="When the diagnosis was taken, ISO 8601 in UTC. A health record with no "
        "time on it cannot be told from a stale one somebody pasted.",
    )
    checks: tuple[Check, ...] = ()


# --- connectors ----------------------------------------------------------------------------


class ConnectorSummary(Payload):
    """One configured source."""

    name: str
    type: str
    enabled: bool = True
    installed: bool = True
    retain_source_bytes: bool | None = Field(
        default=None, description="Configured override; None inherits the storage default."
    )
    effective_retain_source_bytes: bool = True
    last_synced_at: str | None = None
    status: str = ""
    documents: int | None = Field(default=None, ge=0)
    last_outcome: IngestOutcome | None = None
    retry_required: bool = False
    last_error_type: str = ""
    last_enumeration_completed: bool | None = None
    last_watermark_advanced: bool | None = None
    last_lifecycle: LifecycleProgress | None = None
    full_inventory_authority: FullInventoryAuthority = ""
    reconcile_interval_s: float | None = Field(
        default=None,
        description="Seconds between deletion-detection passes; the connector's own value "
        "when configured, else ingest.reconcile_interval_s. None for a disabled connector, "
        "which is never reconciled.",
    )
    last_reconciled_at: str | None = Field(
        default=None, description="When a pass last completed cleanly; None if none has."
    )
    reconcile_overdue: bool = Field(
        default=False,
        description="Whether reconciliation is later than twice its interval. Said of an "
        "enabled connector that holds documents and has no proposal waiting.",
    )
    reconcile_proposal_pending: bool = Field(
        default=False, description="Whether a refused deletion waits for an operator."
    )
    reconcile_proposal_missing: int = Field(
        default=0, ge=0, description="Documents the waiting proposal would soft-delete."
    )
    reconcile_proposal_live: int = Field(
        default=0, ge=0, description="Live documents that proposal was measured against."
    )


class ConnectorList(Payload):
    """Every configured source."""

    count: int = Field(ge=0)
    connectors: tuple[ConnectorSummary, ...] = ()


class SnapshotStatusReport(Payload):
    """Aggregate identity, integrity and progress for one durable source snapshot."""

    connector: str
    snapshot_id: str
    state: str
    verified: bool
    verification_performed: bool = False
    full_inventory_authority: FullInventoryAuthority = ""
    lifecycle: LifecycleProgress


class SidecarSkip(Payload):
    """One page that produced no manifest, and why."""

    path: str
    reason: str
    outcome: str = Field(
        default="",
        description="The machine-readable half of ``reason``: one of the adapter's outcome "
        "names. A surface counting refusals by kind should not have to match on prose, which "
        "is the half that gets rewritten.",
    )


class SidecarReport(Payload):
    """What one sidecar-generation run did.

    :attr:`skipped` carries every page that produced nothing, with its reason, rather than a
    count. A run over a directory whose files all lack a metadata section would otherwise report
    ``written: 0`` and look like a clean conversion of nothing — and the operator's next move
    depends entirely on whether the answer is "wrong directory", "wrong exporter" or "already
    done".
    """

    root: str
    source: str = Field(
        default="",
        description="The configured connector instance the root and profiles came from, or "
        "empty for a one-off conversion of a directory named directly.",
    )
    profiles: tuple[str, ...] = Field(
        default=(),
        description="The enriched-document profiles this run recognized, in the precedence "
        "order they were applied in.",
    )
    """Reported because it is the answer to the question a disappointing run raises.

    ``no_profile`` for every page means "none of these matched what I was looking for", and the
    operator's next move depends entirely on *what it was looking for* — the built-in default, or
    the two profiles their source declares. Leaving that to be inferred from whether ``--source``
    was typed is how a conversion run under the wrong profile set looks identical to a directory
    of ordinary HTML.
    """

    considered: int = Field(default=0, ge=0)
    written: int = Field(default=0, ge=0)
    skipped: tuple[SidecarSkip, ...] = ()
    by_outcome: dict[str, int] = Field(
        default_factory=dict[str, int],
        description="How many files reached each outcome, adapted ones included. Every "
        "considered file appears in exactly one bucket, so the counts sum to ``considered`` and "
        "a run that adapted nothing says which kind of nothing it was.",
    )
    """The counters, keyed by outcome, and they are not a summary of :attr:`skipped`.

    A caller that wanted "how many files matched no profile" would otherwise have to group the
    skip list by parsing its reasons. That is the failure ``detail``/``facts`` exists to prevent
    one layer up: the sentence is for a person and the bucket is for a program, and deriving the
    second from the first makes a wording change into somebody's broken dashboard.
    """


class MessagingHostInstalled(Payload):
    """Where the browser extension's native messaging host manifest was written.

    Paths rather than a count, because the operator's next question when the extension cannot
    reach manicule is *which browsers were set up* — and a browser they had not started before
    running this is skipped rather than invented, so the answer is not always all of them.

    Carries no credential and could not: installing the manifest grants no access to any site.
    The extension asks Chrome for that itself, per origin, and Chrome's own dialog approves it.
    """

    installed: tuple[str, ...] = Field(
        default=(), description="Host manifest paths written, one per browser."
    )
    extension_id: str = Field(
        default="", description="The extension permitted to start the host. No other one can."
    )
    extension_dir: str = Field(
        default="",
        description="The directory to load at chrome://extensions, resolved on this machine.",
    )


class ConnectorSignedIn(Payload):
    """A browser session captured for a source, proved against it, and stored.

    Carries no part of the credential and never will. The session itself is the sync account's
    whole identity at that company, so what is reported is what the instance said about it —
    who it belongs to and when it was taken — and where it now lives.
    """

    name: str = Field(description="The configured source the session was captured for.")
    base_url: str
    account: str = Field(description="Who the instance said the session belongs to.")
    captured_at: str
    expires_at: str = Field(
        description="When manicule will stop using it without a fresh sign-in. Its own ceiling "
        "(``session_max_age_hours``) rather than the instance's, which no cookie states."
    )
    stored_in: str = Field(description="Where the session was put.")
    forgotten: bool = Field(
        default=False, description="Whether this removed a stored session instead of taking one."
    )


class ConnectorTokenIssued(Payload):
    """A Gmail or Outlook refresh token minted for a source, verified against its mailbox, and put.

    Carries no part of the token and never will: it is a secret the caller has just been handed
    by another route (a file, a pipe), and a result that echoed any of it would put it in a
    second place — a terminal's scrollback, a JSON log — for no purpose at all. It carries no
    address Google reported either; ``account`` is the instance's own configured value, which
    the verification has just shown is the mailbox the token reads.
    """

    name: str = Field(description="The configured source the token was minted for.")
    account: str = Field(description="The mailbox the source indexes, confirmed to be the token's.")
    scope: str = Field(description="The scope or scopes the token carries.")
    written_to: str = Field(description="Where the token was put, in words. Never the token.")


# --- configuration -------------------------------------------------------------------------


class ConfigValue(Payload):
    """One configuration key, or the whole tree when no key was named.

    Always the **redacted** view. Returning the live object would hand out every API key,
    OAuth client secret and webhook signing key to anyone allowed to read configuration.
    """

    key: str = ""
    value: JsonValue = None
    source: str = Field(default="", description="Where the effective value came from.")


class ConfigChange(Payload):
    """One configuration key, changed."""

    key: str
    previous: JsonValue = None
    value: JsonValue = None
    path: str = Field(description="The file that was written.")


# --- workspaces ----------------------------------------------------------------------------


class WorkspaceSummary(Payload):
    """One workspace."""

    id: str
    name: str = ""
    mode: str = ""
    active: bool = False
    documents: int | None = Field(default=None, ge=0)


class WorkspaceList(Payload):
    """Every workspace this installation knows about."""

    active: str
    count: int = Field(ge=0)
    workspaces: tuple[WorkspaceSummary, ...] = ()


class WorkspaceSwitched(Payload):
    """The outcome of a switch."""

    previous: str
    active: str
    path: str = Field(description="The file that recorded it.")
    mode: str = Field(
        default="",
        description="The mode recorded beside it, when one was asked for; empty otherwise.",
    )
    detail: str = ""


# --- plugins -------------------------------------------------------------------------------


class ComponentSummary(Payload):
    """One registered component."""

    kind: str
    name: str
    plugin: str
    summary: str = ""


class PluginSummary(Payload):
    """One installed plugin."""

    name: str
    version: str = ""
    core_version: str = ""
    summary: str = ""
    enabled: bool = True
    components: tuple[ComponentSummary, ...] = ()


class AvailablePlugin(Payload):
    """One plugin offered by the community registry."""

    name: str
    version: str = ""
    core_version: str = ""
    summary: str = ""
    package: str = ""
    url: str = ""
    installed: bool = False
    compatible: bool = True
    incompatible_reason: str = ""


class PluginList(Payload):
    """What is installed, and what the registry offers."""

    count: int = Field(ge=0)
    plugins: tuple[PluginSummary, ...] = ()
    disabled: tuple[str, ...] = ()
    available: tuple[AvailablePlugin, ...] = ()
    registry_url: str = ""
    registry_error: str = ""


class PluginChanged(Payload):
    """The outcome of enabling or disabling a plugin."""

    name: str
    enabled: bool
    installed: bool
    path: str = ""
    detail: str = ""


# --- operations the command line owns ------------------------------------------------------


class BackupReport(Payload):
    """Where a backup went, and what it contains."""

    path: str
    created_at: str = ""
    files: int = Field(default=0, ge=0)
    bytes: int = Field(default=0, ge=0)
    schema_revision: str | None = None
    counts: dict[str, int] = Field(default_factory=dict)


class RestoreReport(Payload):
    """What a restore put back."""

    path: str
    data_dir: str
    files: int = Field(default=0, ge=0)


class ExportReport(Payload):
    """A corpus export."""

    path: str
    documents: int = Field(default=0, ge=0)
    chunks: int = Field(default=0, ge=0)


class ImportReport(Payload):
    """A corpus import."""

    path: str
    documents: int = Field(default=0, ge=0)
    chunks: int = Field(default=0, ge=0)
    skipped: int = Field(default=0, ge=0)


class ResetReport(Payload):
    """What ``reset-index`` rebuilt while retaining authoritative source state."""

    documents: int = Field(default=0, ge=0)
    chunks: int = Field(default=0, ge=0)
    vectors_removed: bool = False
    vector_rows_removed: int = Field(default=0, ge=0)
    publications_removed: int = Field(default=0, ge=0)
    memberships_removed: int = Field(default=0, ge=0)
    generations_terminalized: int = Field(default=0, ge=0)
    vector_store_removed: bool = False
    fingerprints_cleared: bool = False
    runtime_cache_invalidated: bool = False
    snapshots_retained: int = Field(default=0, ge=0)


class InitReport(Payload):
    """What ``init`` decided and wrote."""

    path: str
    data_dir: str
    embedding_provider: str
    embedding_model: str
    llm_provider: str
    llm_model: str
    hardware: dict[str, JsonValue] = Field(default_factory=dict)
    notes: tuple[str, ...] = ()
    weights_pending: bool = Field(
        default=False,
        description="Whether the embedding weights are still to be downloaded, so the first "
        "`index` spends minutes fetching before it indexes anything. A field rather than a "
        "sentence a renderer finds in `notes`: it is the one fact that changes what the next "
        "command feels like, and every surface should be able to say so in its own voice. "
        "`False` also covers 'could not be determined' — a backend manicule knows no artifact "
        "route for is not one it may announce a download on behalf of.",
    )


class ServerAddress(Payload):
    """Where a server is listening, and whether that is loopback."""

    transport: str
    host: str = ""
    port: int | None = None
    loopback: bool = True
    tools: int = Field(default=0, ge=0)


class UpgradeReport(Payload):
    """What an upgrade would do, or did."""

    current: str
    target: str = ""
    latest: str | None = None
    backup: str | None = None
    performed: bool = False
    detail: str = ""


class CompletionScript(Payload):
    """A shell completion script."""

    shell: str
    script: str


class ApiKeySummary(Payload):
    """One API key. The secret itself appears exactly once, at creation."""

    id: str
    name: str
    prefix: str
    role: str
    workspace: str
    created_at: str = ""
    expires_at: str | None = None
    revoked: bool = False
    user_id: str | None = Field(
        default=None,
        description="The person who minted it, or ``None`` for a key minted by an "
        "administrator or the local operator on behalf of the installation.",
    )
    user_email: str | None = Field(
        default=None,
        description="The owner's address, when this summary was built from a resolved "
        "authentication rather than a listing — populated there because the join is already "
        "being paid for, and not on every row of a listing where it would not be.",
    )
    user_name: str | None = None
    allowed_ips: tuple[str, ...] = Field(
        default=(), description="CIDR ranges the key may be presented from. Empty means anywhere."
    )
    rate_limit: int | None = Field(
        default=None,
        description="Requests per minute for this key, replacing the installation's default "
        "when set.",
    )


class ApiKeyIssued(Payload):
    """A freshly minted key, with the only copy of its secret."""

    key: ApiKeySummary
    secret: str = Field(
        description="Shown once and never stored. Only its SHA-256 digest is kept, so a lost "
        "key is reissued rather than recovered."
    )


class UserCreated(Payload):
    """A person created here: with a password they chose or were given, or with a first key.

    Created with a password, they have no key yet and mint their own after signing in; created
    without one, they have the key this carries. ``secret`` is the only copy of that key, shown
    once exactly as an API key's is.
    """

    user: UserSummary
    key: ApiKeySummary | None = Field(
        default=None, description="The first key, when no password was given."
    )
    secret: str = Field(
        default="",
        repr=False,
        description="Shown once and never stored. Only its SHA-256 digest is kept, so a lost "
        "key is revoked and replaced rather than recovered. Empty when a password was given.",
    )


class PasswordSet(Payload):
    """A local person's password set by an administrator, with every browser they held ended."""

    user: UserSummary


class ApiKeyList(Payload):
    """Every key in this workspace."""

    count: int = Field(ge=0)
    keys: tuple[ApiKeySummary, ...] = ()


class ApiKeyRevoked(Payload):
    """The outcome of a revocation."""

    id: str
    name: str
    revoked: bool


class SecurityAlert(Payload):
    """One recorded pattern: brute force, key abuse, or export volume.

    ``details`` carries only counts and window lengths — see
    :class:`~manicule.app.alerts.AlertEvent` — never a credential, an address history or
    document text.
    """

    id: str
    kind: str
    subject: str
    details: dict[str, JsonValue] = Field(default_factory=dict)
    created_at: str = ""
    acknowledged_at: str | None = None
    acknowledged_by: str | None = None


class SecurityAlertList(Payload):
    """A page of the alert list, newest first."""

    total: int = Field(ge=0)
    count: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
    unacknowledged_only: bool = False
    alerts: tuple[SecurityAlert, ...] = ()


class SecurityAlertAcknowledged(Payload):
    """The outcome of acknowledging one alert."""

    id: str
    acknowledged: bool
    acknowledged_by: str = ""


__all__ = [
    "CONTRACT_VERSION",
    "DOCTOR_SCHEMA_VERSION",
    "UNSUCCESSFUL_RECONCILIATIONS",
    "Anchored",
    "AnswerCitation",
    "AnswerResultPayload",
    "ApiKeyIssued",
    "ApiKeyList",
    "ApiKeyRevoked",
    "ApiKeySummary",
    "AuditEntry",
    "AuditPage",
    "AuthProviders",
    "AuthoringAdmission",
    "AvailablePlugin",
    "BackupReport",
    "Check",
    "CheckState",
    "CollectionDeleted",
    "CollectionList",
    "CollectionMembership",
    "CollectionSummary",
    "CompletionScript",
    "ComponentSummary",
    "ConfigChange",
    "ConfigValue",
    "ConnectorList",
    "ConnectorReconciled",
    "ConnectorSummary",
    "ConversationDeleted",
    "ConversationList",
    "ConversationMessages",
    "ConversationRenamed",
    "ConversationSummary",
    "ConversationTurn",
    "Diagnosis",
    "DocumentAuthoringStatus",
    "DocumentChunk",
    "DocumentCreated",
    "DocumentDeleted",
    "DocumentDetail",
    "DocumentList",
    "DocumentReindexed",
    "DocumentResolved",
    "DocumentRestored",
    "DocumentSummary",
    "DocumentTags",
    "Envelope",
    "ErrorInfo",
    "EvidenceReference",
    "ExportReport",
    "FeedbackRecorded",
    "GlossaryConflict",
    "GlossaryExpansion",
    "Glossed",
    "Identity",
    "ImportReport",
    "IndexStatus",
    "IngestOutcome",
    "IngestReport",
    "InitReport",
    "KnowledgeReference",
    "Payload",
    "PluginChanged",
    "PluginHealth",
    "PluginHealthReport",
    "PluginList",
    "PluginSummary",
    "QueryLogEntry",
    "QueryLogPage",
    "ReaderGroupDeleted",
    "ReaderGroupList",
    "ReaderGroupSummary",
    "ReconcileAction",
    "ReconcileOutcome",
    "ReembedCleanupReport",
    "ReembedPlanReport",
    "ReembedRunReport",
    "ReembedSweepReport",
    "RelationshipReference",
    "ResearchReportPayload",
    "ResearchSubQuestion",
    "ResetReport",
    "ResolvedBy",
    "RestoreReport",
    "SearchHit",
    "SearchQuality",
    "SearchResult",
    "SecurityAlert",
    "SecurityAlertAcknowledged",
    "SecurityAlertList",
    "ServerAddress",
    "ShareCreated",
    "ShareRevoked",
    "SharedCitationLabel",
    "SharedConversation",
    "SharedTurnPayload",
    "SignedIn",
    "SignedOut",
    "SourceDocumentsDeleted",
    "SourceReaders",
    "SourceReference",
    # `StaleReparseReport` is listed here for the first time, and it is not this change's.
    # #113 added the class and not the name, so `from manicule.app.results import *` produced a
    # module missing one of the two sweep reports — which nothing failed on, because the CLI
    # imports the module rather than its star. Adding one name beside it and leaving the gap
    # would make the omission look deliberate.
    "StaleGlossaryReport",
    "StaleRelationReport",
    "StaleReparseReport",
    "Stats",
    "TagDeleted",
    "TagList",
    "TagSummary",
    "TrashList",
    "TrashedDocument",
    "UpgradeReport",
    "UserCreated",
    "UserList",
    "UserSignedOut",
    "UserSummary",
    "UserUpdated",
    "VectorIndexReport",
    "VectorIndexState",
    "VectorSweepReport",
    "Workbench",
    "WorkbenchBlock",
    "WorkspaceList",
    "WorkspaceSummary",
    "WorkspaceSwitched",
    "failed",
    "redacted_path",
    "succeeded",
]
