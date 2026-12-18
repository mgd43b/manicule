"""The application service: every operation manicule offers, once.

Both surfaces are adapters over this class and neither contains any behavior of its own.
That is not tidiness — it is the only way the two can be checked against each other. A rule
that lives in the CLI is a rule the MCP tool does not have, and the tool is the one an
assistant reaches for unattended.

Three properties hold for every method here:

**Every operation is workspace-scoped, and says so.** The filter carries the workspace, and
what comes back is checked again on the way out (:mod:`manicule.app.tenancy`) against an
identity that could only have been minted for this tenant.

**Nothing expensive is built until it is needed.** The backend's accessors are async and
lazy, so ``doctor`` does not load a model runtime and ``stats`` does not load a tokenizer.

**Results are payload models, never dictionaries.** The shape is defined in
:mod:`manicule.app.results` and dumped by one function, so ``--json`` and an MCP tool's
structured content are the same bytes.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import platform
import secrets
import shlex
import time
import tomllib
import unicodedata
from base64 import b64encode
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import urlsplit, urlunsplit

import tomli_w
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError
from sqlalchemy.exc import SQLAlchemyError

from manicule.app import passwords
from manicule.app import results as r
from manicule.app.alerts import AlertMonitor
from manicule.app.bind import is_loopback
from manicule.app.caller import RANK, current
from manicule.app.people import (
    HANDLE,
    KEY_SIGN_IN_PATH,
    LAST_ADMIN,
    LOCAL,
    LOGIN_PATH,
    MIN_SESSION_SECRET,
    PASSWORD_SIGN_IN_PATH,
    REFUSALS,
    Profile,
    Refusal,
    admission,
    applicable_providers,
    honors_sessions,
    key_sign_in_enabled,
    provider_for,
    serving_problems,
)
from manicule.app.ports import (
    CountsDocumentChunks,
    CountsVectorReuse,
    ReaderStore,
    RetrievingAcross,
    SpansWorkspaces,
)
from manicule.app.sensitive import UnreadableDatabaseError, sensitive_exposure
from manicule.app.tenancy import (
    CrossWorkspaceError,
    UnreadableDocumentError,
    require_owned,
    require_owns,
    require_readable,
)
from manicule.app.throttle import RateDecision, RateLimiter
from manicule.config.loader import load_settings
from manicule.config.profiles import profile_config
from manicule.config.settings import (
    AuthMode,
    AuthoringSettings,
    BrowserProvider,
    ConnectorSettings,
    Mode,
    Role,
    Settings,
    config_file,
    secret_setting,
)
from manicule.connectors.enriched import ENRICHED_KEY, AdapterOutcome
from manicule.container import keys
from manicule.core.content import PREVIOUS_IDENTITY, DocumentStatus
from manicule.core.errors import (
    AmbiguousHandleError,
    ConfigError,
    ManiculeError,
    NameInUseError,
    PolicyError,
    RateLimitedError,
    SignInRefusedError,
    StorageBusyError,
    UnknownComponentError,
    UnknownEntityError,
)
from manicule.core.fingerprints import identity_differences
from manicule.core.glossary import GlossaryEntry, QueryExpansion
from manicule.core.ids import content_hash, file_content_hash
from manicule.core.ids import document_id as document_id_of
from manicule.core.organization import CollectionRule, directory_prefix
from manicule.core.provenance import Provenance
from manicule.core.readers import ReaderGroup, admits
from manicule.core.rebuild import (
    RebuildLeaseConflictError,
    RebuildLeaseError,
    RebuildOperationError,
    RebuildPublicationValidationError,
    RebuildRefusalCode,
    RebuildStorageError,
    RebuildTerminalError,
    RebuildTerminalGenerationError,
    RebuildValidationError,
)
from manicule.core.retrieval import (
    Candidate,
    Context,
    Filter,
    Query,
    RetrievalProfile,
    SupportsGeneration,
)
from manicule.core.source_lifecycle import LifecycleOutcome, LifecyclePlan
from manicule.core.sources import SyncScope, sync_scope
from manicule.core.version import CORE_VERSION
from manicule.core.write_timing import WriteTimings, timed_write_stage
from manicule.ingest.knowledge import check as check_knowledge
from manicule.ingest.reconcile import standing
from manicule.ingest.reindex import DEFAULT_SWEEP_BATCH
from manicule.ingest.sweeps import PURGE_DETAIL
from manicule.parsers.front_matter import FRONT_MATTER_FENCE, front_matter_end
from manicule.research.config import ResearchLimits

# Two names, no engine: `storage.config` imports nothing heavier than pydantic, so the service
# can say which backend it read from without acquiring a database to ask.
from manicule.storage.config import VECTOR_STORE_NAME
from manicule.storage.history import RESTORED_AFTER_PURGE_DETAIL

if TYPE_CHECKING:
    from collections.abc import (
        AsyncGenerator,
        AsyncIterator,
        Callable,
        Coroutine,
        Generator,
        Iterable,
        Mapping,
        Sequence,
    )

    import httpx
    from pydantic import SecretStr

    from manicule.app.alerts import AlertEvent
    from manicule.app.caller import Caller
    from manicule.app.ports import Backend, Conversing, DocumentSurface, OpenedWorkspace
    from manicule.config.settings import OAuthProvider
    from manicule.connectors.browser import BrowserSessionProvider
    from manicule.connectors.config import ConfluenceConfig, GmailConfig
    from manicule.connectors.enriched import EnrichedProfile
    from manicule.connectors.filesystem import FilesystemConnector
    from manicule.connectors.gmail_login import TokenSink
    from manicule.connectors.outlook_config import OutlookConfig
    from manicule.connectors.sessions import SessionStore
    from manicule.core.acquisition import AcquisitionRun
    from manicule.core.ann import AnnIndexState
    from manicule.core.content import Chunk, Document
    from manicule.core.embedding import VectorChecksumBackfill, VectorChecksumCoverage
    from manicule.core.fingerprints import Fingerprint
    from manicule.core.organization import Collection, Tag, TrashEntry
    from manicule.core.rebuild import RebuildCheckpoint, RebuildEstimate
    from manicule.core.retrieval import Confidence
    from manicule.embedding.artifacts import WeightsPlan
    from manicule.generation.answers import AnswerEnvelope, AnswerEvent, Citation
    from manicule.generation.history import Turn
    from manicule.generation.ports import ConversationRecord
    from manicule.ingest.embedding import EmbeddingWork
    from manicule.ingest.pipeline import RunReport, Watching
    from manicule.ingest.reconcile import Reconciliation, ReconciliationStanding
    from manicule.ingest.reembed import ReembedRecovery, ReembedRun
    from manicule.parsers.config import SourceCodeConfig
    from manicule.plugins.registry import Discovery
    from manicule.retrieval.retriever import RetrievalResult
    from manicule.storage.legacy_snapshots import LegacySnapshotMigration
    from manicule.storage.vector_migration import VectorMigration


class _Unresolved:
    """The reader set of an operation that has not resolved it yet: distinct from ``None``."""


UNRESOLVED = _Unresolved()

_log = logging.getLogger("manicule.app")
"""For the one thing here that is reported rather than raised: a telemetry write that failed.

A module logger rather than a print or a swallowed exception, so an operator who has configured
logging sees it and one who has not is not spammed by a library.
"""

LANGUAGES_NAMED = 6
"""How many missing grammars the ``doctor`` check names before it starts counting.

Public because the test that holds this check's message to its claim derives its arithmetic from
it. Written down there instead, declaring a language failed that test with a puzzle rather than a
defect."""
"""How many missing grammars ``doctor`` names before it counts the rest.

Named at all because "seed the grammars" without saying which is a fix nobody can check;
bounded because all twenty-four of them is a paragraph, and the sentence that says what to do
was being lost inside it.
"""

_IMMUTABLE_COMMIT_LENGTH = 40

_COUNT_PAGE = 500
"""How many documents a counting or sweeping walk reads per round trip.

A page size, deliberately not a limit: both callers loop until the corpus ends, so this
changes how many statements a count costs and never what it reports. A cap here would make
``collection_counts`` report a floor and ``collection_orphans`` claim a cleanup it had only
partly done.
"""

DEFAULT_SOURCE = "local"
"""The source name ``index_path`` uses when none is given.

A constant rather than something derived from the directory, because a document's identity is
``(workspace, source, source_id)``: a source name that changed with the working directory
would re-index the same file as a new document every time it was indexed from somewhere else.
"""

_CONFLICTING = 2
"""How many readable definitions make a disagreement.

Named rather than written as a literal because the number *is* the definition of the word: one
definition is a definition, and a "conflict" reported with a single candidate is a warning a
reader cannot act on.
"""


def _embedding_cost(work: EmbeddingWork) -> r.EmbeddingCost:
    """A sweep's embed-stage accounting, as the payload every surface renders.

    Written once for the two sweeps that report it, so they cannot map it two ways. Field by
    field rather than reflectively, because ``EmbeddingWork`` also counts the chunks it was
    handed, and that is not a cost.
    """
    return r.EmbeddingCost(
        reused=work.reused,
        embedded=work.embedded,
        input_changed=work.input_changed,
        first_seen=work.first_seen,
        repaired=work.repaired,
        refreshed=work.refreshed,
        forward_calls=work.forward_calls,
        cache_hits=work.cache_hits,
        vectors_new=work.vectors_new,
        vectors_replaced=work.vectors_replaced,
        vectors_backfilled=work.vectors_backfilled,
    )


def _reembed_run_report(run: ReembedRun) -> r.ReembedRunReport:
    """Public aggregate projection of a private durable re-embedding commitment."""
    from manicule.ingest.reembed import ReembedState  # noqa: PLC0415

    plan = run.commitment.plan
    remaining_chunks = max(0, plan.chunks - run.workspace_chunks_completed)
    seconds_per_chunk = plan.estimated_seconds / plan.chunks if plan.chunks else 0.0
    terminal = run.state in {
        ReembedState.PUBLISHED,
        ReembedState.SUPERSEDED,
        ReembedState.FAILED,
    }
    target_identity = hashlib.sha256(run.commitment.target_fingerprint.encode("utf-8")).hexdigest()
    failed = run.state in {ReembedState.SUPERSEDED, ReembedState.FAILED}
    lifecycle_outcome: r.LifecycleOutcome = (
        "complete" if run.state is ReembedState.PUBLISHED else "failed" if failed else "running"
    )
    lifecycle_phase: r.LifecyclePhase = (
        "complete" if run.state is ReembedState.PUBLISHED else "failed" if failed else "reembedding"
    )
    return r.ReembedRunReport(
        run_id=run.id,
        state=run.state.value,
        documents=plan.documents,
        chunks=plan.chunks,
        documents_completed=run.workspace_documents_completed,
        chunks_completed=run.workspace_chunks_completed,
        estimated_remaining_seconds=remaining_chunks * seconds_per_chunk,
        retry_required=not terminal,
        terminal=terminal,
        published=run.state is ReembedState.PUBLISHED,
        target_identity=target_identity,
        target_dimension=run.commitment.target_dimension,
        lifecycle=r.LifecycleProgress(
            phase=lifecycle_phase,
            outcome=lifecycle_outcome,
            enumerated_items=plan.chunks,
            acquired_items=run.workspace_chunks_completed,
            pending_items=0 if terminal else remaining_chunks,
            source_generation_identity=hashlib.sha256(
                run.commitment.snapshot.live.generation_id.encode("utf-8")
            ).hexdigest(),
            derived_generation_identity=target_identity,
            can_continue_offline=True,
            estimated_remaining_items=0 if terminal else remaining_chunks,
            estimated_remaining_seconds=(0 if terminal else remaining_chunks * seconds_per_chunk),
        ),
    )


def _snapshot_status_report(
    run: AcquisitionRun, verified: bool, *, verification_performed: bool
) -> r.SnapshotStatusReport:
    """Project a private manifest onto the aggregate surface contract."""
    from manicule.core.acquisition import AcquisitionRunState  # noqa: PLC0415

    derivation_pending = max(0, run.acquired_count - run.indexed_count)
    omission_pending = (
        run.omission_count
        if run.completeness is not None and run.completeness.value == "partial"
        else 0
    )
    pending = derivation_pending + omission_pending
    corrupt = verification_performed and run.acquisition_completed_at is not None and not verified
    terminal = run.state is AcquisitionRunState.SETTLED and omission_pending == 0
    phase: r.LifecyclePhase = (
        "failed"
        if corrupt
        else "complete"
        if terminal
        else "acquiring"
        if omission_pending
        else "rebuilding"
        if run.state is AcquisitionRunState.INDEXING
        else "acquiring"
    )
    now = datetime.now(UTC)
    # "Running" is a claim about a live worker, so it is read off the lease rather than off
    # the absence of bad news.
    #
    # A worker that lost its run does not get to update the row on its way out — that is what
    # losing it means — so an unfinished run with no diagnostic used to project ``running``
    # whether a process was working on it or nothing had touched it for an hour. The two look
    # identical from here and are opposite operationally: one is progress, the other is
    # resumable work that nobody has resumed. An operator who cannot tell them apart waits.
    #
    # The lease answers it directly. It is renewed at a third of its lifetime for exactly as
    # long as a worker is alive, so an expired or unheld one is a run with no owner — which is
    # ``incomplete``: unfinished, inactive, and resumable from what is already committed. That
    # is also true of a cleanly released lease after a canceled run, which is the same
    # situation arrived at politely.
    held = (
        run.lease_owner is not None
        and run.lease_expires_at is not None
        and run.lease_expires_at > now
    )
    outcome: r.LifecycleOutcome = (
        "failed"
        if corrupt
        else "complete"
        if terminal
        else "incomplete"
        if run.diagnostic is not None or omission_pending or not held
        else "running"
    )
    age = (
        float(max(0, int((now - run.updated_at).total_seconds())))
        if pending and not terminal and not corrupt
        else None
    )
    return r.SnapshotStatusReport(
        connector=run.connector,
        snapshot_id=run.id,
        state=run.state.value,
        verified=verified,
        verification_performed=verification_performed,
        full_inventory_authority=_public_full_inventory_authority(run.full_inventory_authority),
        lifecycle=r.LifecycleProgress(
            phase=phase,
            outcome=outcome,
            enumerated_items=run.discovered_count,
            acquired_items=run.acquired_count,
            reused_items=run.reused_count,
            omitted_items=run.omission_count,
            failed_items=run.retry_count,
            pending_items=0 if terminal or corrupt else pending,
            snapshot_completeness=run.completeness.value if run.completeness else "",
            reproducibility_policy=run.promotion_policy.value,
            snapshot_identity=run.id,
            snapshot_promoted=run.promoted_at is not None,
            source_generation_identity=run.membership_hash or "",
            candidate_watermark_present=run.candidate_watermark is not None,
            committed_watermark_present=run.watermark_committed_at is not None,
            backlog_items=0 if terminal or corrupt else pending,
            backlog_bytes=0 if terminal or corrupt else run.acquired_blob_bytes,
            oldest_backlog_age_seconds=age,
            can_continue_offline=(
                run.promoted_at is not None
                and bool(run.membership_hash)
                and (verified or not verification_performed)
                and omission_pending == 0
            ),
            estimated_remaining_items=0 if terminal or corrupt else pending,
            inventory_recovery=(
                "" if run.inventory_state.value == "current" else run.inventory_state.value
            ),
            reconciled_deleted_items=run.reconciled_deleted_count,
            full_inventory_authority=_public_full_inventory_authority(run.full_inventory_authority),
            enumeration_offset=run.enumeration_offset,
            enumeration_page_size=run.enumeration_page_size,
            enumeration_timeout_retries=run.enumeration_timeout_retries,
            enumeration_page_size_reduced=run.enumeration_page_size_reduced,
            enumeration_reached_empty_page=run.enumeration_reached_empty_page,
            enumeration_failure_code=(
                _public_enumeration_failure_code(run.diagnostic.code.value)
                if run.diagnostic is not None and run.diagnostic.stage.value == "enumeration"
                else ""
            ),
        ),
    )


def _lifecycle_plan_report(plan: LifecyclePlan) -> r.LifecycleReport:
    phase: r.LifecyclePhase = (
        "resetting"
        if plan.operation.value == "reset_derived"
        else "deleting"
        if plan.operation.value in {"release_source_history", "delete_snapshot"}
        else "rebuilding"
    )
    return r.LifecycleReport(
        operation=plan.operation.value,
        dry_run=True,
        eligible_items=plan.eligible_items,
        eligible_bytes=plan.eligible_bytes,
        protected_items=plan.protected_items,
        protected_bytes=plan.protected_bytes,
        snapshot_items=plan.snapshot_items,
        unrecoverable_items=plan.unrecoverable_items,
        unrecoverable_bytes=plan.unrecoverable_bytes,
        confirmation=plan.confirmation,
        lifecycle=r.LifecycleProgress(
            phase=phase,
            outcome="deferred",
            dry_run=True,
            enumerated_items=plan.eligible_items + plan.protected_items,
            pending_items=plan.eligible_items,
            snapshot_completeness="complete" if plan.snapshot_items else "",
            snapshot_promoted=True if plan.snapshot_items else None,
            backlog_items=plan.eligible_items,
            backlog_bytes=plan.eligible_bytes,
            can_continue_offline=plan.snapshot_items > 0,
            estimated_remaining_items=plan.eligible_items,
        ),
    )


def _lifecycle_outcome_report(outcome: LifecycleOutcome) -> r.LifecycleReport:
    phase: r.LifecyclePhase = (
        "resetting"
        if outcome.operation.value == "reset_derived"
        else "deleting"
        if outcome.operation.value in {"release_source_history", "delete_snapshot"}
        else "rebuilding"
    )
    return r.LifecycleReport(
        operation=outcome.operation.value,
        dry_run=False,
        removed_items=outcome.removed_items,
        released_bytes=outcome.released_bytes,
        snapshot_items=outcome.snapshot_items,
        source_contacted=outcome.source_contacted,
        documents_retired=outcome.documents_retired,
        chunks_removed=outcome.chunks_removed,
        memberships_removed=outcome.memberships_removed,
        vector_rows_removed=outcome.vector_rows_removed,
        publications_removed=outcome.publications_removed,
        generations_terminalized=outcome.generations_terminalized,
        vector_store_removed=outcome.vector_store_removed,
        fingerprints_cleared=outcome.fingerprints_cleared,
        runtime_cache_invalidated=outcome.runtime_cache_invalidated,
        lifecycle=r.LifecycleProgress(
            phase=phase,
            outcome="complete",
            acquired_items=outcome.removed_items,
            snapshot_completeness="complete" if outcome.snapshot_items else "",
            snapshot_promoted=True if outcome.snapshot_items else None,
            can_continue_offline=outcome.snapshot_items > 0,
        ),
    )


def _unwritable_index_check(
    *,
    documents: int,
    vector_table: str | None,
    embedding: tuple[Fingerprint | None, str] | None,
    chunking: tuple[Fingerprint | None, str] | None,
) -> r.Check:
    """A populated index this installation can no longer write to, said before ingest says it.

    ``doctor`` computed exactly this comparison and acted on it only for an *empty* index, so a
    populated one whose recorded identity no longer matched the installed configuration was
    reported ``ok`` — while every ingest into it was refused before reading a document. That is
    the state an upgrade leaves behind when it moves anything the fingerprints record, and it
    went unseen until a write failed: 0.2.9 moved the grammar pack, and ``doctor`` said "index
    ok" over an index that had stopped accepting documents.

    **Failing, not degraded.** Search still serves what the index holds, and that is the trap:
    every answer is from before the upgrade and nothing says so. A connector sync, a
    ``document_create`` and an ``index`` all refuse, so the part of the system that keeps the
    corpus current has stopped.

    The differences are spelled by
    :func:`~manicule.core.fingerprints.identity_differences`, which is what the ingest refusal
    prints, so this check and the refusal an operator meets next name the same fields and the
    same values.
    """
    facts: dict[str, JsonValue] = {
        "documents": documents,
        "vector_table": vector_table,
        "writable": False,
    }
    halves: list[str] = []
    for label, pair in (("embedding", embedding), ("chunking", chunking)):
        if pair is None:
            continue
        recorded, installed = pair
        moved = identity_differences(
            recorded.identity() if recorded is not None else {},
            cast("dict[str, JsonValue]", json.loads(installed)),
        )
        halves.append(f"{label} {'; '.join(moved)}")
        facts[f"{label}_differences"] = list(moved)
    repair = (
        "Both differ, and re-embedding does not re-chunk: `manicule reset-index --yes` and a "
        "connector sync re-derive chunks and vectors together, and search is empty until the "
        "sync finishes."
        if embedding is not None and chunking is not None
        else "Re-embed into the installed model's space: `manicule reembed start` on the built-in "
        "LanceDB store; on any other store, `manicule reset-index --yes` and a connector sync."
        if embedding is not None
        else "Re-derive it under the installed configuration: `manicule reset-index --yes` and a "
        "connector sync re-read every source, and search is empty until the sync finishes; "
        "`manicule rebuild plan` and `rebuild execute` publish a replacement from retained "
        "snapshots without interrupting search, but only from a plan that covers every live "
        "document."
    )
    return r.Check(
        name="index",
        state="failing",
        detail=(
            f"{documents} document(s) are indexed under an identity this installation no longer "
            f"produces, so every ingest into this index is refused before it reads a document: "
            f"search still answers from what the index holds, and nothing new reaches it. What "
            f"differs, index -> installed: {' | '.join(halves)}. {repair}"
        ),
        facts=facts,
    )


def _rebuild_plan_report(estimate: RebuildEstimate) -> r.RebuildPlanReport:
    refusal = (
        r.LifecycleRefusal(
            code=cast("r.LifecycleRefusalCode", estimate.refusal.value),
            # The count a refusal carries is the size of the problem it names, and for an
            # incomplete inventory that is the live documents no bound manifest can rebuild,
            # not the retained bytes that went missing.
            count=(
                estimate.uncovered_documents
                if estimate.refusal is RebuildRefusalCode.INCOMPLETE_SOURCE_INVENTORY
                else estimate.missing_count
            ),
        )
        if estimate.refusal is not None
        else None
    )
    return r.RebuildPlanReport(
        generation_id=estimate.generation_id,
        snapshot_id=estimate.snapshot_run_id,
        documents=estimate.documents,
        known_source_bytes=estimate.known_source_bytes,
        estimated_chunks=estimate.estimated_chunks,
        estimated_seconds=estimate.estimated_seconds,
        estimated_peak_memory_bytes=estimate.estimated_peak_memory_bytes,
        estimated_temporary_bytes=estimate.estimated_temporary_bytes,
        missing_count=estimate.missing_count,
        refusal_code=estimate.refusal.value if estimate.refusal else None,
        runnable=estimate.runnable,
        current_chunk_fingerprint=estimate.current_chunk_fingerprint,
        target_chunk_fingerprint=estimate.target_chunk_fingerprint,
        over_budget_chunks=estimate.over_budget_chunks,
        max_stored_chunk_tokens=estimate.max_stored_chunk_tokens,
        estimated_embedding_chunks=estimate.estimated_embedding_chunks,
        network_required=estimate.network_required,
        live_documents=estimate.live_documents,
        covered_documents=estimate.covered_documents,
        uncovered_documents=estimate.uncovered_documents,
        lifecycle=r.LifecycleProgress(
            phase="rebuilding",
            outcome="deferred" if estimate.runnable else "refused",
            dry_run=True,
            enumerated_items=estimate.documents,
            failed_items=estimate.missing_count,
            pending_items=estimate.documents,
            snapshot_completeness="complete" if estimate.runnable else "",
            snapshot_identity=estimate.snapshot_run_id,
            snapshot_promoted=estimate.runnable,
            source_generation_identity=estimate.snapshot_run_id,
            derived_generation_identity=estimate.generation_id,
            backlog_items=estimate.documents,
            backlog_bytes=estimate.known_source_bytes,
            can_continue_offline=estimate.runnable,
            estimated_remaining_items=estimate.documents,
            estimated_remaining_seconds=estimate.estimated_seconds,
            refusal=refusal,
        ),
    )


def _rebuild_run_report(checkpoint: RebuildCheckpoint) -> r.RebuildRunReport:
    terminal = checkpoint.state.value in {"published", "failed", "canceled"}
    failed = checkpoint.state.value == "failed"
    canceled = checkpoint.state.value == "canceled"
    # Read "running" off the lease, for the reason :func:`_snapshot_status_report` sets out at
    # length: a generation left `building` by a worker that died and a generation being built
    # right now are the same row, and only the lease separates them. A rebuild reaches that
    # state the same way an acquisition does — a storage failure the worker could not settle on
    # its way out, or a takeover still replaying its predecessor's vectors before it claims.
    # Unowned means `incomplete`: unfinished, inactive, resumable from what is committed.
    held = (
        checkpoint.lease_owner is not None
        and checkpoint.lease_expires_at is not None
        and checkpoint.lease_expires_at > datetime.now(UTC)
    )
    storage = checkpoint.storage_diagnostic
    operator_required = storage is not None and not storage.retryable and not held and not terminal
    active_retry = (
        storage is not None
        and storage.retryable
        and storage.next_retry_at is not None
        and storage.next_retry_at > datetime.now(UTC)
        and held
        and not terminal
    )
    outcome: r.LifecycleOutcome = (
        "failed"
        if failed
        else "canceled"
        if canceled
        else "complete"
        if terminal
        else "operator_required"
        if operator_required
        else "running"
        if held
        else "incomplete"
    )
    phase: r.LifecyclePhase = (
        "failed"
        if failed
        else "canceled"
        if canceled
        else "complete"
        if terminal
        else "operator_required"
        if operator_required
        else "retrying"
        if active_retry
        else "takeover_replay"
        if checkpoint.takeover_replay and held
        else "validation"
        if checkpoint.state.value == "validating"
        else "rebuilding"
    )
    pending = 0 if terminal else max(0, checkpoint.expected_items - checkpoint.documents_built)
    return r.RebuildRunReport(
        generation_id=checkpoint.generation_id,
        state=checkpoint.state.value,
        expected_items=checkpoint.expected_items,
        next_sequence=checkpoint.next_sequence,
        documents_built=checkpoint.documents_built,
        chunks_built=checkpoint.chunks_built,
        vectors_reused=checkpoint.vectors_reused,
        vectors_embedded=checkpoint.vectors_embedded,
        replayed_items=checkpoint.replayed_items,
        replayed_vectors=checkpoint.replayed_vectors,
        validated_items=checkpoint.validated_items,
        validated_vectors=checkpoint.validated_vectors,
        last_progress_at=(
            checkpoint.last_progress_at.isoformat() if checkpoint.last_progress_at else None
        ),
        diagnostic_code=(
            checkpoint.diagnostic_code.value if checkpoint.diagnostic_code is not None else None
        ),
        storage_diagnostic=(
            None
            if storage is None
            else r.RebuildStorageDiagnosticReport(
                schema_version=storage.schema_version,
                event=storage.event,
                stage=storage.stage.value,
                cause=storage.cause.value,
                retryable=storage.retryable,
                namespace_usable=storage.namespace_usable,
                replayed_items=storage.replayed_items,
                replayed_vectors=storage.replayed_vectors,
                validated_items=storage.validated_items,
                validated_vectors=storage.validated_vectors,
                occurred_at=storage.occurred_at.isoformat(),
                correlation_id=storage.correlation_id,
                retry_count=storage.retry_count,
                next_retry_at=(
                    storage.next_retry_at.isoformat() if storage.next_retry_at is not None else None
                ),
                operator_hint=storage.operator_hint,
            )
        ),
        lifecycle=r.LifecycleProgress(
            phase=phase,
            outcome=outcome,
            acquired_items=checkpoint.documents_built,
            reused_items=checkpoint.vectors_reused,
            pending_items=pending,
            derived_generation_identity=checkpoint.generation_id,
            can_continue_offline=not terminal and not operator_required,
            estimated_remaining_items=pending,
        ),
    )


@dataclass(slots=True)
class AskAside:
    """The two facts about one answer that live on neither the events nor the envelope.

    An async generator cannot also return a value, and hanging these off every event would
    make each consumer carry a record it mostly does not want. So the caller passes one in
    and reads it afterwards, which is the same shape
    :class:`~manicule.generation.answering.AnswerResult` uses one layer down and for the same
    reason.
    """

    confidence_band: str | None = None
    """The retrieval's confidence band. Not on the envelope, which carries only the score."""

    confidence_reason: str = ""
    """Why the band is what it is, in the words retrieval used.

    Carried for the same reason the band is: the envelope has the score and nothing that makes
    a small score legible. ``search`` has said this since retrieval learned to admit ignorance,
    and ``ask`` showed the number alone — so the same underlying judgment was explained in one
    command and bare in the other."""

    message_id: str | None = None
    """Where the answer was persisted, when there was a conversation to persist it to."""

    expansions: tuple[r.GlossaryExpansion, ...] = ()
    """Glossary terms the question named, each with the passage its definition came from.

    Here rather than on the envelope for the same reason the band is: the envelope is what the
    generator produced, and this is a fact about the retrieval that produced its context. An
    answer reached through words the reader did not type has to be able to say so, and to name
    the document that put them there."""

    conflicts: tuple[r.GlossaryConflict, ...] = ()
    """Terms with more than one definition in scope, so none was expanded."""

    explicit_definition: bool = False
    """Whether the retrieval answered a question about a term by showing its definition.

    Here for the same reason the band is, and it is the *only* route it has: the generator's
    envelope carries the score and nothing else about the retrieval, so a classification left
    off this record would reach the non-streaming ``ask`` and the streamed ``final`` frame
    through no path at all. Both read it from here, which is what makes them the same answer.
    """

    payload: r.AnswerResultPayload | None = None
    """The settled result, built by :meth:`ApplicationService.ask_stream` when the run ends.

    Here rather than assembled by each caller, because there are now two consumers of the
    stream — :meth:`ApplicationService.ask` and the HTTP surface's SSE and websocket paths —
    and a payload rebuilt at the surface is a second answer to "what did this run produce".
    It is filled after ``message_id`` is known, so a streamed answer carries the id it was
    persisted under exactly as the non-streaming form does.
    """


def _awaiting_reparse(document: Document) -> bool:
    """Whether this document still serves the text it had before its identity was repaired.

    The migration records the ``content_hash`` it saw, for the documents whose parse changes and
    no others. While the column still holds that value the document has not been re-read; once it
    differs, it has. One comparison, and it needs no clock, no watermark and nothing that has to
    be cleaned up afterwards.
    """
    previous = document.metadata.get(PREVIOUS_IDENTITY)
    if not isinstance(previous, dict):
        return False
    recorded = previous.get("content_hash")
    return isinstance(recorded, str) and bool(recorded) and recorded == document.content_hash


def _sidecar_ordering_would_have_helped(moving: Sequence[Document]) -> bool:
    """Whether these rows are enriched pages that a conversion before the first sync would avoid.

    Narrow on purpose. The ordering advice is true for a corpus of enriched exports converted
    after it was indexed, and is *not* true for two files that genuinely declare one page id —
    converting those earlier changes nothing, because the conflict is in the documents rather
    than in when the manifests were written. Attaching it to both would be advice that does not
    apply to half the cases it appears in, which is how a diagnostic stops being read.

    **The signal is the outcome, not the presence of a record**, and reading the record alone was
    narrow in the docstring and wide in the code. Every adapted page carries one, whatever
    happened to it: ``invalid_metadata`` and ``ambiguous`` are recorded the same way, and for
    those "convert before the first sync" is advice about ordering offered for a problem that is
    not about ordering — the manifest was unreadable or the page declared an identity two files
    claim, and converting earlier reproduces both. Only ``identity_not_applied`` names a document
    that is path-keyed *because of when the conversion ran*, which is the one thing arriving
    earlier would have changed.

    Keyed off :attr:`~manicule.connectors.enriched.AdapterOutcome.IDENTITY_NOT_APPLIED` so that
    this and :func:`_identity_deliberately_unapplied` read the same field for the same reason. They
    are two halves of one judgment about that outcome, and having one test it while the other
    tested the record's mere existence is how they came to disagree.
    """
    return any(
        isinstance(record := document.metadata.get(ENRICHED_KEY), dict)
        and record.get("outcome") == AdapterOutcome.IDENTITY_NOT_APPLIED.value
        for document in moving
    )


def _identity_deliberately_unapplied(document: Document, *, claimed: set[str]) -> bool:
    """Whether this document is path-keyed on purpose rather than being one of two for one page.

    An enriched page with no manifest beside it is adapted, cited by its own page id, and keyed on
    its path **deliberately** — identity has to be known at discovery and discovery reads the
    manifest, not the document. It carries its own notice naming the page id and the command that
    applies it, so reporting it here as well would be one finding twice with two remedies, and the
    one this check gives is the wrong advice for it.

    **Unless the identity it declares is already held by another document**, and that exception is
    the whole reason this takes ``claimed``. Following the notice — generate the manifest, sync —
    creates the page-keyed document and leaves the path-keyed one behind, because the connector
    stops discovering it under the path it was stored by. Excluding it unconditionally meant the
    tool instructed an action that produces an orphan and then said nothing about it. Two rows for
    one page is exactly what this check is for, however they came to exist.

    Both halves were found by running a real ingest and reading what ``doctor`` said afterwards:
    first that "the manifest beside each one declares an identity" about a page with no manifest,
    then nothing at all about a corpus holding the same page twice.
    """
    record = document.metadata.get(ENRICHED_KEY)
    unapplied = (
        isinstance(record, dict)
        and record.get("outcome") == AdapterOutcome.IDENTITY_NOT_APPLIED.value
    )
    return unapplied and _declared(document) not in claimed


def _declared(document: Document) -> str:
    """The source identity this document's provenance record states, or ``""``."""
    record = document.provenance
    if record is None or record.source is None:
        return ""
    return record.source.source_id


SCANNED_CORPUS_RATIO = 0.05
"""The share of ``no_extractable_text`` documents above which a source is probably scanned.

Five per cent, and the number is a judgment rather than a measurement — which is why it is a
named constant an operator can read rather than a literal inside a sentence. Below it the
explanation is ordinary: a spacer image, a blank page, a PDF that is genuinely one picture.
Above it the explanation is usually the corpus, and the answer to a scanned corpus is OCR
(`#23 <https://github.com/mgd43b/manicule/issues/23>`_).

Public because the threshold is part of what the check means: a monitor reading the `facts` gets
the number the state was decided against rather than having to know it.
"""

_IDENTITY_SCAN = 10_000
"""How many documents the identity dry run examines before it stops and says it stopped.

A bound rather than a full scan, because ``doctor`` is run to read a sentence and a corpus of a
million rows should not be loaded to produce one. ``truncated`` is reported alongside the count so
that "no documents affected" cannot be read as "none anywhere" when it means "none in the first
ten thousand".

**Every state that reports a count reports its bound**, which is a rule rather than a preference.
The bound qualifies whatever the read concluded, so ``ok`` and ``degraded`` carry it on both
checks: the ok paths were the obvious gap, but ``document-content``'s *degraded* count was
bounded too and said so nowhere, and "3 documents are stale" from a scan that stopped at ten
thousand is the same misreading with a number in front of it. A count that omits its own bound is
the failure this constant exists to prevent, and omitting it is easiest on the path that looks
like good news.

``unknown`` is the exception and is not one: the read itself raised, so there is no page of
documents and no count to qualify. Its ``facts`` carry the ``error_type`` and nothing else, which
is the whole of what that state knows. Reporting ``examined: 0`` there would be a measurement
nobody took."""

_IDENTITY_SAMPLE = 25
"""How many of the affected documents are listed individually.

The count is the finding; the list is what makes it checkable. Twenty-five is enough to recognize
a pattern — one directory, one exporter, one space — without turning a diagnostic into an export."""


class ApplicationService:
    """Every operation, over a backend that supplies the parts."""

    def __init__(self, backend: Backend, *, serving_unauthenticated: bool = False) -> None:
        self._backend = backend
        self._ready_probe: asyncio.Task[None] | None = None
        self._ready_answer: tuple[bool, float] | None = None
        self._ready_last_ok: float | None = None
        self._serving_unauthenticated = serving_unauthenticated
        """Whether this process is serving without authentication, deliberately.

        Both halves: ``--no-authentication`` was passed **and** ``security.auth.mode`` is
        ``none``. The flag on an installation that has authentication configured buys nothing,
        and reporting it as though it did would put a finding in front of an operator who has
        none.

        **A constructor argument rather than something read from settings**, because half of it
        is not in settings and must not be: the flag is argv precisely so that no file can grant
        an unauthenticated listener. :meth:`doctor` is the only reader — it is what lets a
        diagnosis produced *inside* a serving process say that this was deliberate, where the
        same check run from a fresh ``manicule doctor`` can only report what the configuration
        says. Those two answers differ, and both are honest.

        Default ``False``, so every other construction — a test, a command at a terminal, the
        control socket's handler — reports the configuration's own answer.
        """

        self._serving_host: str | None = None
        """The address this process actually bound, once it has decided one.

        ``None`` until :meth:`serving_on` says otherwise, and ``None`` forever in a process that
        serves nothing — which is every construction but one, and is why :meth:`doctor` falls
        back to the configured host rather than guessing.

        **Set after construction rather than passed in**, and that is forced rather than chosen:
        the MCP address is decided by :func:`manicule.mcp.serve.address_for`, which counts the
        tools on the surface and therefore needs this service to exist first.
        """

        self._authoring = asyncio.Lock()
        """Serializes :meth:`document_create` within this process.

        Authoring is three steps that must not interleave — decide whether the slug is taken,
        write the file, index the path — and two concurrent calls for one new slug could
        otherwise both find it free, both write, and each report a document whose stored body is
        the other's. One lock rather than one per slug because there is nothing to evict and
        nothing to reason about: authoring is a single small file and one ingest, never a bulk
        path, and every writer is already queued behind the data directory's own lock.

        It is not the whole guarantee, and is not meant to be. A second *process* is fenced by
        the exclusive create in :func:`_write_authored`, which is what makes the default refusal
        atomic rather than merely checked.
        """
        self._authoring_holder: str | None = None
        self._authoring_active: Counter[tuple[str, str]] = Counter()
        self._authoring_observers: dict[tuple[str, str], set[asyncio.Event]] = {}
        self._authoring_timings = WriteTimings()

        self.rate_limiter = RateLimiter(backend.settings.security.rate_limit)
        """The caller and failed-auth token buckets. One instance for this service's whole
        life, so a network surface charges the same buckets on every request rather than
        starting fresh each time — see :mod:`manicule.app.throttle`."""

        self.alert_monitor = AlertMonitor(
            backend.settings.security.alerts,
            max_tracked=backend.settings.security.rate_limit.max_tracked,
        )
        """Sliding-window detection of the four patterns :mod:`manicule.app.alerts` names.
        Bounded by the rate limiter's own ``max_tracked`` rather than a second setting: both
        are answering "how many distinct callers does this process remember at once"."""

    def serving_on(self, host: str) -> None:
        """Record the address this process bound, for :meth:`doctor` to judge instead of the file.

        ``--host`` and a caller-supplied ``host=`` are argv and arguments, so neither reaches
        ``security.transport.bind_host``. A ``transport`` check reading configuration therefore
        reports "reachable only from this machine" about a process answering the network — the
        one direction that check must never be wrong in, and the reason this exists.

        **Called from the two functions that *decide* an address**, not from the ones that serve:
        :func:`manicule.api.serve.address_for` and :func:`manicule.mcp.serve.address_for`. That
        placement is the point. Every path reaches a bind through one of them — the command line,
        an embedder calling ``manicule.api.serve.serve``, a production ASGI server building the
        application — so a serving path added tomorrow records its address without anybody
        remembering to, which is the difference between a guarantee and a convention. Recording
        at the decision rather than at the listen also means the API health route and the MCP
        ``doctor`` tool describe the same address the process is about to answer on.

        Idempotent, and called more than once on the ordinary path: a server resolves its address
        once to announce it and again to bind it, with the same inputs and therefore the same
        answer.

        Stdio records nothing. It took no address, and its ``ServerAddress`` carries ``host=""``,
        which is in ``EVERY_INTERFACE`` rather than ``LOOPBACK_HOSTS`` — so recording it would
        have a process with no socket at all diagnosed as a wide bind.
        """
        self._serving_host = host

    @property
    def backend(self) -> Backend:
        """What this service was given.

        Public because whoever assembled the backend is entitled to look at it — a suite
        driving a fake, a diagnostic reading the discovery. It is read-only: the service
        cannot be repointed at a different one, because a service whose tenant could change
        mid-life is one whose workspace checks describe the wrong workspace.
        """
        return self._backend

    def sensitive_types(self) -> frozenset[str]:
        """Connector types the registry marks sensitive: mail, today.

        What :func:`~manicule.app.bind.require_sensitive_source_authentication` needs from the
        registry. Empty only for a backend with no discovery, which a running installation never
        is; a suite driving a fake registers none and sees none.
        """
        discovery = self._backend.discovery
        if discovery is None:
            return frozenset()
        return discovery.registry.sensitive_names(_connector_kind())

    @property
    def settings(self) -> Settings:
        return self._backend.settings

    @property
    def workspace(self) -> str:
        """The tenant every operation on this service runs in."""
        return self._backend.workspace

    # --- questions ------------------------------------------------------------------------

    async def ask(
        self,
        question: str,
        *,
        profile: str | None = None,
        limit: int | None = None,
        sources: Sequence[str] = (),
        collections: Sequence[str] = (),
        conversation_id: str | None = None,
        on_event: Callable[[AnswerEvent], None] | None = None,
    ) -> r.AnswerResultPayload:
        """Answer one question over the corpus, and return the settled result.

        The streaming form is :meth:`ask_stream`; this consumes it. Both go through exactly
        the same path, so a caller that cannot stream is not on a different code path with
        different guarantees.

        ``on_event`` is called with each event as it arrives, which is how a terminal shows an
        answer being written. It is a *view* hook: it cannot change the answer, and the
        payload is identical whether or not one is passed. That is the difference between a
        surface that renders progress and a surface that has its own answer path.
        """
        aside = AskAside()
        async for event in self.ask_stream(
            question,
            profile=profile,
            limit=limit,
            sources=sources,
            collections=collections,
            conversation_id=conversation_id,
            aside=aside,
        ):
            if on_event is not None:
                on_event(event)
        if aside.payload is None:  # pragma: no cover - the answer path always ends with `final`
            msg = "the answer stream ended without a final event"
            raise ManiculeError(msg)
        return aside.payload

    async def ask_stream(
        self,
        question: str,
        *,
        profile: str | None = None,
        limit: int | None = None,
        sources: Sequence[str] = (),
        collections: Sequence[str] = (),
        conversation_id: str | None = None,
        aside: AskAside | None = None,
    ) -> AsyncIterator[AnswerEvent]:
        """Stream one answer, token by token, ending with the ``final`` event.

        The tenancy check happens **before** the model is called. Refusing after the answer
        exists would already have sent another tenant's passages to a provider, which is the
        disclosure the check is here for.

        ``aside`` collects the two facts that are true of the run but are on neither the
        events nor the envelope — the retrieval's confidence *band* and the id the answer was
        persisted under. An async generator cannot also return a value, and putting them on
        every event would make each consumer carry a record it mostly does not want.
        """
        from manicule.generation.answering import (  # noqa: PLC0415 - keeps a cold start cold
            AnswerRequest,
            AnswerResult,
            answering,
        )

        started = time.monotonic()
        since = await self._generation()
        readers = await self._reader_set()
        if conversation_id is not None and readers is not None:
            # The answer is written into this conversation, so a restricted caller has to be
            # one who may open it. Writing into somebody else's would put text from documents
            # this caller may read in front of a person who may not.
            await self._require_conversation(
                await self._backend.conversations(), conversation_id, readers=readers
            )
        query = self._query(
            question,
            limit=limit or 8,
            profile=profile,
            sources=sources,
            collection_ids=sorted(await self._collection_scope(collections)),
            readers=readers,
        )
        retriever = await self._backend.retriever()
        retrieved = await retriever.retrieve(query)
        documents = await self._require_scoped_context(retrieved, readers, since=since)
        # After the tenancy check and before the model. Recording first would put another
        # tenant's chunk ids into this workspace's telemetry on the exact path the check
        # exists to stop.
        await self._record_query(query, retrieved, started=started)

        answerer = await self._backend.answerer()
        confidence = retrieved.confidence
        request = AnswerRequest(
            query=query,
            context=retrieved.context,
            conversation_id=conversation_id,
            confidence=confidence.score if confidence else None,
            corpus_consulted=retrieved.cites_the_corpus,
        )
        result = AnswerResult()
        record = aside if aside is not None else AskAside()
        if confidence is not None:
            record.confidence_band = confidence.band.value
            record.confidence_reason = confidence.reason
        record.expansions, record.conflicts = await self._glossary_payloads(
            retrieved.expansion, readers
        )
        # After the expansions, because the classification is only reportable alongside the
        # provenance it names and `_glossary_payloads` is what decides whether that survived.
        record.explicit_definition = cited_definition(confidence, record.expansions)
        envelope: AnswerEnvelope | None = None
        try:
            async with answering(answerer, request, result) as events:
                async for event in events:
                    if event.envelope is not None:
                        envelope = event.envelope
                    yield event
        finally:
            # After the answering context has closed, so `message_id` is the id the turn was
            # actually persisted under. Building the payload at the `final` event instead
            # would report `message_id: null` on every streamed answer, which is precisely the
            # field a client needs in order to send feedback about it.
            record.message_id = result.message_id
            if envelope is not None:
                record.payload = self._answer_payload(
                    question, envelope, record, started, conversation_id, documents=documents
                )

    async def research(
        self,
        question: str,
        *,
        profile: str | None = None,
        limit: int | None = None,
        sources: Sequence[str] = (),
        collections: Sequence[str] = (),
        on_event: Callable[[AnswerEvent], None] | None = None,
    ) -> r.ResearchReportPayload:
        """Answer one question from several searches, and report with verified citations.

        The loop plans, searches, and decides whether another cycle is worth running; it never
        writes prose that becomes evidence. What it returns is passages, and this method then
        runs **the ordinary answer path** over them — the same ``Answerer``, the same egress
        filter, the same binder, the same three-level verification. That is the whole reason a
        research report's citations are worth what an ``ask``'s citations are worth: they are
        produced by the same objects, not by a second implementation that could omit one.

        The tenancy check happens before the model, over the whole accumulated ledger rather
        than one retrieval's context — several searches is several chances to surface another
        tenant's row, and checking each retrieval separately would leave the union unchecked.

        ``on_event`` is a view hook, exactly as it is on :meth:`ask`: it cannot change the
        report, and the payload is identical whether or not one is passed.

        Raises:
            ConfigError: The configured generator cannot be given a prepared prompt, or
                ``research.report_tokens`` does not fit the generator's context window.
        """
        from manicule.generation.answering import (  # noqa: PLC0415 - keeps a cold start cold
            AnswerRequest,
            AnswerResult,
            answering,
        )
        from manicule.generation.policy import EgressPolicy  # noqa: PLC0415 - see above
        from manicule.generation.redaction import Redactor  # noqa: PLC0415 - see above
        from manicule.research.ledger import corroborated  # noqa: PLC0415 - see above
        from manicule.research.loop import ResearchLoop, plan_problem  # noqa: PLC0415 - see above

        started = time.monotonic()
        limits = _research_limits(self.settings)
        since = await self._generation()
        readers = await self._reader_set()
        base = self._query(
            question,
            limit=limit or 8,
            profile=profile,
            sources=sources,
            collection_ids=sorted(await self._collection_scope(collections)),
            readers=readers,
        )
        retriever = await self._backend.retriever()
        answerer = await self._backend.answerer()
        generator = await self._backend.generator()
        problem = plan_problem(
            limits,
            context_window=generator.context_window,
            # `base.profile`, not `settings.rag.profile`. The reserve has to describe the run
            # about to happen, and `history_tokens` is per profile — 512, 1024, 2048. Computed
            # from the configured default, a `--profile precise` run reserved a kilobyte less
            # than it would spend, so this check could approve a budget that then overflowed
            # the window and had the prompt truncated from the front. The same mistake as
            # `_research_context`'s, which was found and fixed while this one was not.
            reserved=self.settings.rag.context.system_prompt_tokens
            + self.settings.llm.max_tokens
            + profile_config(base.profile, self.settings.rag.overrides).history_tokens,
        )
        if problem:
            raise ConfigError(problem)

        evidence = await ResearchLoop(
            generator=generator,
            retriever=retriever,
            limits=limits,
            policy=EgressPolicy.of(self.settings, self.workspace),
            redactor=Redactor(self.settings.security.data_policy.auto_redact),
        ).run(question, base)
        documents = await self._require_scoped_chunks(
            (candidate.chunk for candidate in evidence.passages), readers, since=since
        )
        context = _research_context(self.settings, base, evidence.passages, limits)

        # **Did we look**, not did we find. `bool(context.passages)` conflated the two claims
        # `ask` keeps apart: a run whose searches all returned nothing would have reported "the
        # corpus was not consulted", which is what a directly-routed question reports and is a
        # different statement about the world. A sub-question the router answered without
        # retrieving contributes nothing, which is why this reads `routed_away` rather than a
        # count of passages.
        consulted = any(not step.routed_away for step in evidence.trace.steps)
        request = AnswerRequest(query=base, context=context, corpus_consulted=consulted)
        result = AnswerResult()
        envelope: AnswerEnvelope | None = None
        async with answering(answerer, request, result) as events:
            async for event in events:
                if event.envelope is not None:
                    envelope = event.envelope
                if on_event is not None:
                    on_event(event)
        if envelope is None:  # pragma: no cover - the answer path always ends with `final`
            msg = "the research report ended without a final event"
            raise ManiculeError(msg)
        # Counted **after** the egress filter, not from the assembled context. `Answerer` drops
        # passages the data policy forbids sending, so counting what was assembled reports
        # evidence the model was never given — and reports it as evidence the report was built
        # from. The dropped chunk ids are on the trace, which is the only place the post-filter
        # set can be recovered from out here.
        withheld = {drop.chunk_id for drop in result.trace.policy_dropped}
        sent = tuple(passage for passage in context.passages if passage.chunk.id not in withheld)
        return r.ResearchReportPayload(
            question=question,
            text=envelope.text,
            citations=tuple(
                r.AnswerCitation(
                    slot=citation.slot,
                    document_id=citation.document_id,
                    chunk_id=citation.chunk_id,
                    uri=citation.uri,
                    title=citation.title,
                    heading_path=citation.heading_path,
                    kind=citation.kind.value,
                    anchor=_json_object(citation.anchor.model_dump(mode="json")),
                    quote=citation.quote,
                    verification=citation.verification.value,
                    provenance=source_reference(documents.get(citation.document_id)),
                    knowledge=knowledge_reference(documents.get(citation.document_id)),
                )
                for citation in envelope.citations
            ),
            dropped=len(envelope.dropped),
            sub_questions=tuple(
                r.ResearchSubQuestion(
                    question=step.sub_question,
                    cycle=step.cycle,
                    retrieved=step.retrieved,
                    fresh=step.fresh,
                    confidence=step.confidence,
                    confidence_band=step.confidence_band,
                    routed_away=step.routed_away,
                )
                for step in evidence.trace.steps
            ),
            planned=evidence.trace.planned,
            model_planned=evidence.plan.model_planned,
            cycles_run=evidence.trace.cycles_run,
            cycles_allowed=evidence.trace.cycles_allowed,
            stopped_early=evidence.trace.stopped_early,
            passages_found=evidence.trace.passages_found,
            passages_cited=len(sent),
            corroborated=corroborated(sent, evidence.support),
            policy_withheld=len(withheld),
            redactions=sum(evidence.trace.redactions.values()),
            model_calls=evidence.trace.model_calls,
            corpus_consulted=envelope.corpus_consulted,
            ungrounded=envelope.ungrounded,
            context_truncated=envelope.context_truncated,
            redacted=envelope.redacted,
            finish_reason=envelope.finish_reason.value if envelope.finish_reason else None,
            error=envelope.error,
            model=self.settings.llm.model,
            elapsed_ms=_millis(started),
        )

    async def search(
        self,
        query_text: str,
        *,
        limit: int = 10,
        profile: str | None = None,
        sources: Sequence[str] = (),
        media_types: Sequence[str] = (),
        collections: Sequence[str] = (),
        workspaces: Sequence[str] | None = None,
    ) -> r.SearchResult:
        """Rank passages without asking a model anything.

        ``collections`` names collections to search within, and combines with ``sources`` and
        ``media_types`` the way :class:`~manicule.core.retrieval.Filter` says every field
        does — disjunction within a field, conjunction between them. So two collections union,
        and a collection together with a source keeps only what is in both.

        ``workspaces`` names the workspaces to search together, which makes this an
        administrator's search spanning them (:meth:`crosses_workspaces` says when it does). Left
        out, empty, or naming only this workspace, it is exactly the ordinary search and runs
        the ordinary path; see :meth:`_search_across` for the other one.
        """
        spanned = self._spanned(workspaces)
        if spanned is not None:
            return await self._search_across(
                query_text,
                spanned,
                limit=limit,
                profile=profile,
                sources=sources,
                media_types=media_types,
                collections=collections,
            )
        started = time.monotonic()
        since = await self._generation()
        readers = await self._reader_set()
        query = self._query(
            query_text,
            limit=limit,
            profile=profile,
            sources=sources,
            media_types=media_types,
            collection_ids=sorted(await self._collection_scope(collections)),
            readers=readers,
        )
        retriever = await self._backend.retriever()
        retrieved = await retriever.retrieve(query)
        candidates = list(retrieved.candidates or retrieved.context.passages)[:limit]
        # Every passage the run produced is checked, not only the page returned: the confidence
        # and the truncation flag below are computed over the whole context, and a document
        # the caller may not read must not move either of them.
        documents = await self._require_scoped_chunks(
            (
                candidate.chunk
                for candidate in (*candidates, *retrieved.candidates, *retrieved.context.passages)
            ),
            readers,
            since=since,
        )
        await self._record_query(query, retrieved, started=started)
        hits = tuple(
            _hit(candidate, documents, workspace=self.workspace) for candidate in candidates
        )
        confidence = retrieved.confidence
        expansions, conflicts = await self._glossary_payloads(retrieved.expansion, readers)
        return r.SearchResult(
            query=query_text,
            profile=query.profile.value,
            count=len(hits),
            hits=hits,
            confidence=confidence.score if confidence else None,
            confidence_band=confidence.band.value if confidence else None,
            confidence_reason=confidence.reason if confidence else "",
            explicit_definition=cited_definition(confidence, expansions),
            expansions=expansions,
            conflicts=conflicts,
            expanded_query=retrieved.expansion.expanded if retrieved.expansion else "",
            route=retrieved.trace.route.value,
            cached=retrieved.trace.cached,
            truncated=retrieved.context.truncated,
            elapsed_ms=_millis(started),
            collections=tuple(collections),
            workspaces=(self.workspace,),
        )

    def crosses_workspaces(self, workspaces: Sequence[str] | None) -> bool:
        """Whether a search naming ``workspaces`` would reach beyond this workspace.

        The one definition of when a search is an administrator's, public so that a network
        surface asking for the admin floor asks exactly this question rather than its own
        reading of the argument: a floor that fired on ``workspaces=[<this one>]`` would refuse
        a search this service runs as an ordinary one, and one that missed a spelling this
        method normalizes would admit a search the service then has to refuse.

        Raises:
            ConfigError: A name is blank.
        """
        return self._spanned(workspaces) is not None

    def _spanned(self, workspaces: Sequence[str] | None) -> tuple[str, ...] | None:
        """The workspaces a search spans, or ``None`` when it is this workspace's ordinary one.

        Names are stripped and de-duplicated in the order given. **This workspace is included
        only when it is named** — a search of ``b`` and ``c`` from a process serving ``a``
        searches ``b`` and ``c``. Adding the serving workspace implicitly would widen a request
        past what it named, which is the one direction a scope must never move on its own; and
        the payload's ``workspaces`` then says exactly what ran.

        Raises:
            ConfigError: A name is blank. Dropping it would search fewer workspaces than the
                caller believes they named.
        """
        if workspaces is None:
            return None
        named: list[str] = []
        for raw in workspaces:
            name = raw.strip()
            if not name:
                msg = (
                    "a workspace name in `workspaces` is blank. Name each workspace to search, "
                    "or leave the argument out to search this one."
                )
                raise ConfigError(msg)
            if name not in named:
                named.append(name)
        if not named or named == [self.workspace]:
            return None
        return tuple(named)

    async def _search_across(
        self,
        query_text: str,
        spanned: tuple[str, ...],
        *,
        limit: int,
        profile: str | None,
        sources: Sequence[str],
        media_types: Sequence[str],
        collections: Sequence[str],
    ) -> r.SearchResult:
        """An administrator's search spanning several workspaces: N scoped searches, merged.

        ``docs/retrieval.md`` §3.2 is the rule and :meth:`Retriever.retrieve_across
        <manicule.retrieval.retriever.Retriever.retrieve_across>` the merge. What this method
        owns is the policy around it, in the order it is checked:

        1. **The caller holds the admin role.** A search spanning workspaces is a deliberate
           widening of the isolation boundary every other operation keeps (``PLAN.md`` §16),
           so it is decided here, once, for every surface — the network surfaces also ask for
           the admin floor, which puts the same refusal in their ordinary 403, but this is the
           rule and theirs is the courtesy.
        2. **The count is within ``rag.cross_workspace_limit``.** Each workspace is its own
           scoped search, so this bounds the work one request can ask for.
        3. **Every named workspace opens**: it exists here, has an index, and was embedded by
           the model this process searches with. Anything else refuses the whole search.
        4. **Every named collection exists in every named workspace.** A scope that fails is a
           refusal, never a narrowing that quietly searches one workspace without it.
        5. **Every hit's identity is checked in the workspace it came from**, exactly as an
           ordinary hit is in this one, and a hit claimed by no workspace or by two is refused.

        The search is recorded once, in this workspace's query log — where it was run, by the
        caller who ran it — and never in the other workspaces' logs, whose operators did not
        ask it. The row carries what an ordinary one does: the query text, which is the caller's
        own, and the ids of the passages retrieved, which the hits already carry; no other
        workspace's text. And it is audited as ``search.cross_workspace`` with the workspaces it
        spanned and how many hits it returned, because reading across tenants is exactly the kind
        of act an audit trail is for.

        Raises:
            PolicyError: The caller is not an administrator, or names more workspaces than
                ``rag.cross_workspace_limit`` allows.
            UnknownEntityError: A workspace or a collection named is not there.
            VectorStoreStateError: A named workspace has no index yet.
            FingerprintMismatchError: A named workspace was embedded by another model.
            ConfigError: This installation cannot open other workspaces or merge across them.
            CrossWorkspaceError: A workspace's store returned a passage that is not its own.
        """
        started = time.monotonic()
        self._require_admin_to_span(spanned)
        await self._require_standing_to_span(spanned)
        bound = self.settings.rag.cross_workspace_limit
        if len(spanned) > bound:
            msg = (
                f"this search names {len(spanned)} workspaces and rag.cross_workspace_limit "
                f"allows {bound}. Each is its own scoped search, so the limit bounds the work "
                f"one request can ask for; search fewer at once, or raise the limit."
            )
            raise PolicyError(msg)
        backend = self._backend
        if not isinstance(backend, SpansWorkspaces):
            msg = (
                "this installation's backend cannot open workspaces other than the one it "
                "serves, so a search spanning workspaces cannot run here."
            )
            raise ConfigError(msg)
        opened = list(await backend.open_workspaces(spanned))
        readers = await _reader_set_across(opened)
        collection_ids = await self._collections_across(opened, collections)
        retriever = await backend.retriever()
        if not isinstance(retriever, RetrievingAcross):
            msg = (
                "the configured retrieval can search only the workspace it serves, so a search "
                "spanning workspaces cannot run here."
            )
            raise ConfigError(msg)
        query = self._query(
            query_text,
            limit=limit,
            profile=profile,
            sources=sources,
            media_types=media_types,
            collection_ids=sorted(collection_ids),
            workspaces=spanned,
            readers=readers,
        )
        retrieved = await retriever.retrieve_across(query, [workspace.leg for workspace in opened])
        candidates = list(retrieved.candidates)[:limit]
        attributed = await self._require_owned_across(
            opened, retrieved.origins, list(retrieved.candidates), readers
        )
        attributed = attributed[: len(candidates)]
        # The merged context is what confidence and `truncated` are computed over. Its passages
        # are candidates of the merge, so each was attributed and checked above; a passage that
        # is not one has no workspace to be checked in, and is refused rather than trusted.
        claimed = {candidate.chunk.id for candidate in retrieved.candidates}
        if any(passage.chunk.id not in claimed for passage in retrieved.context.passages):
            msg = (
                "a passage in the merged context of a search spanning workspaces was not one of "
                "its ranked candidates, so no workspace's search vouches for it. Nothing was "
                "returned."
            )
            raise CrossWorkspaceError(msg)
        await self._record_query(query, retrieved, started=started)
        await self._audit(
            "search.cross_workspace",
            details={"workspaces": list(spanned), "hits": len(candidates)},
        )
        hits = tuple(
            _hit(candidate, documents, workspace=workspace)
            for candidate, (workspace, documents) in zip(candidates, attributed, strict=True)
        )
        confidence = retrieved.confidence
        return r.SearchResult(
            query=query_text,
            profile=query.profile.value,
            count=len(hits),
            hits=hits,
            confidence=confidence.score if confidence else None,
            confidence_band=confidence.band.value if confidence else None,
            confidence_reason=confidence.reason if confidence else "",
            route=retrieved.trace.route.value,
            cached=retrieved.trace.cached,
            truncated=retrieved.context.truncated,
            elapsed_ms=_millis(started),
            collections=tuple(collections),
            workspaces=spanned,
        )

    def _require_admin_to_span(self, spanned: Sequence[str]) -> None:
        """Refuse a search spanning workspaces to anyone short of an administrator.

        Raises:
            PolicyError: The caller does not hold the admin role.
        """
        caller = current()
        if caller.holds(Role.ADMIN):
            return
        held = caller.role.value if caller.role is not None else "none"
        msg = (
            f"a search spanning workspaces ({', '.join(repr(name) for name in spanned)}) needs "
            f"the 'admin' role, and this caller holds {held!r}. It reads corpora beyond the one "
            f"this caller was admitted to, which is an administrator's decision to make."
        )
        raise PolicyError(msg)

    async def _require_standing_to_span(self, spanned: Sequence[str]) -> None:
        """Refuse to reach a workspace the signed-in caller was never admitted to.

        Being an administrator is a relationship with *this* workspace. A person who administers
        it and has no membership of another has no standing there, so a search spanning both
        would read a corpus nobody let them see. So a caller who is a person — signed in, or
        presenting a key they minted — must hold an enabled membership of every other workspace
        named.

        Two callers carry no person and pass: the operator at this machine, who holds every
        workspace on it already, and a key with no owner, which only that operator — or another
        unowned key acting for them — can mint, and which is therefore their delegate.

        Raises:
            PolicyError: The caller is a person without an enabled membership of a named
                workspace. The message names those workspaces — the caller named them — and
                nothing about who does belong to them.
        """
        caller = current()
        if caller.is_local or caller.user_id is None:
            return
        others = [name for name in spanned if name != self.workspace]
        if not others:
            return
        users = await self._backend.users()
        standing = await users.standing_in(caller.user_id, others)
        missing = [name for name in others if name not in standing]
        if missing:
            msg = (
                f"a search spanning workspaces reaches only workspaces the caller is a member "
                f"of, and this caller has no enabled membership of "
                f"{', '.join(repr(name) for name in missing)}. Administering this workspace "
                f"is not standing in another; an administrator of that workspace can admit you."
            )
            raise PolicyError(msg)

    async def _collections_across(
        self, opened: Sequence[OpenedWorkspace], names: Sequence[str]
    ) -> frozenset[str]:
        """Resolve each collection name in every named workspace, refusing any that is missing.

        The union of every workspace's ids goes into the filter, and each workspace's leg
        resolves membership through its own store — which answers another workspace's id with
        no members — so a leg ends up restricted to its own workspace's collection of that name.

        Raises:
            UnknownEntityError: A name is not a collection in one of the workspaces. Refused
                rather than dropped for that workspace, because dropping it would search that
                workspace unrestricted — the whole of it, ranked beside the scoped rest.
        """
        if not names:
            return frozenset()
        resolved: set[str] = set()
        for workspace in opened:
            for name in names:
                found = await workspace.organization.find_collection(name)
                if found is None:
                    msg = (
                        f"no collection {name!r} in workspace {workspace.name!r}. The search is "
                        f"refused rather than run without it there: a restriction that silently "
                        f"vanished in one workspace would return every document in it."
                    )
                    raise UnknownEntityError(msg)
                resolved.add(found.id)
        return frozenset(resolved)

    async def _require_owned_across(
        self,
        opened: Sequence[OpenedWorkspace],
        origins: Mapping[str, tuple[str, ...]],
        candidates: Sequence[Candidate],
        readers: frozenset[str] | None,
    ) -> list[tuple[str, dict[str, Document]]]:
        """Check each hit's identity in the workspace whose search returned it.

        The ordinary check (:meth:`_require_scoped_chunks`), once per workspace, through that
        workspace's scoped store and against its name — so a store that ignored its scope is
        caught by arithmetic on the document it returned, exactly as it is on one workspace.

        Returns:
            Per candidate, positionally: the workspace it came from and that workspace's
            resolved documents.

        Raises:
            CrossWorkspaceError: A hit was claimed by no workspace's search, by two, or by one
                whose store cannot vouch for it. Nothing is returned, and the message quotes
                nothing from the offending row.
        """
        handles = {workspace.name: workspace for workspace in opened}
        grouped: dict[str, list[Chunk]] = {}
        claims: list[str] = []
        for candidate in candidates:
            claimed = origins.get(candidate.chunk.id, ())
            if len(claimed) != 1 or claimed[0] not in handles:
                msg = (
                    f"a passage in a search spanning {len(handles)} workspaces was not returned "
                    f"by exactly one of their searches, and a passage belongs to exactly one "
                    f"workspace. A store ignored its scope; nothing was returned."
                )
                raise CrossWorkspaceError(msg)
            claims.append(claimed[0])
            grouped.setdefault(claimed[0], []).append(candidate.chunk)
        resolved = {
            workspace: await self._require_scoped_in(
                handles[workspace].documents, workspace, chunks, readers
            )
            for workspace, chunks in grouped.items()
        }
        return [(workspace, resolved[workspace]) for workspace in claims]

    async def _glossary_payloads(
        self, expansion: QueryExpansion | None, readers: frozenset[str] | None
    ) -> tuple[tuple[r.GlossaryExpansion, ...], tuple[r.GlossaryConflict, ...]]:
        """Turn what the glossary said into payloads, with every source resolved.

        **Every entry's document is looked up through the scoped store**, and an entry whose
        document this workspace cannot see is dropped rather than reported with a blank source.
        The entries came from a workspace-scoped lookup already, so this can only ever fire on
        a store that leaked — which is exactly why it is here and not assumed away. It is the
        same second check ``_require_scoped_chunks`` performs on the passages, applied to the
        one other thing a search now puts on screen.

        Dropping rather than raising, because a definition that has become unreadable between
        the lookup and the render is a race rather than an attack, and failing the whole search
        over it would turn a soft delete into an outage. A leak, by contrast, cannot get past
        this: there is no branch that emits an expansion without a resolved document.
        """
        if expansion is None or not (expansion.matches or expansion.conflicts):
            return (), ()
        entries = [match.entry for match in expansion.matches]
        entries += [entry for conflict in expansion.conflicts for entry in conflict.entries]
        documents = await self._scoped_documents(
            {entry.document_id for entry in entries}, readers=readers
        )

        def payload(entry: GlossaryEntry, matched: str, reason: str) -> r.GlossaryExpansion | None:
            document = documents.get(entry.document_id)
            # Read against the gates the document came back carrying, as well as through the
            # store's reader predicate: a definition is text from its document.
            if document is None or not admits(readers, document.access):
                return None
            return r.GlossaryExpansion(
                document_id=entry.document_id,
                chunk_id=entry.chunk_id,
                uri=document.uri,
                title=document.title,
                provenance=source_reference(document),
                acronym=entry.acronym,
                display=entry.display,
                expansion=entry.expansion,
                matched=matched,
                reason=reason,
                form=entry.form.value,
                detection_confidence=entry.confidence,
                location=entry.location,
            )

        expanded = tuple(
            built
            for built in (
                payload(match.entry, match.surface, match.reason.value)
                for match in expansion.matches
            )
            if built is not None
        )
        conflicts: list[r.GlossaryConflict] = []
        for conflict in expansion.conflicts:
            candidates = tuple(
                built
                for built in (payload(entry, conflict.surface, "") for entry in conflict.entries)
                if built is not None
            )
            # A conflict whose candidates no longer resolve to two readable documents is not a
            # conflict this workspace has. Reporting it with one candidate would be reporting a
            # disagreement nobody can look at.
            if len(candidates) >= _CONFLICTING:
                conflicts.append(
                    r.GlossaryConflict(
                        acronym=conflict.key, matched=conflict.surface, candidates=candidates
                    )
                )
        return expanded, tuple(conflicts)

    # --- ingest ---------------------------------------------------------------------------

    async def index_path(
        self,
        path: Path | str,
        *,
        source: str = DEFAULT_SOURCE,
        limit: int | None = None,
        force: bool = False,
        watching: Watching | None = None,
    ) -> r.IngestReport:
        """Index a file or a directory.

        Args:
            path: What to index. A directory is walked recursively.
            source: The source name documents are recorded under. Part of their identity, so
                changing it re-indexes rather than updates.
            limit: Stop after this many discovered documents.
            force: Re-parse documents whose content has not changed.
            watching: Called with one sentence per document reaching a terminal outcome, for a
                caller streaming progress to somebody. ``None`` when nobody is watching.

        Raises:
            UnknownEntityError: The path does not exist.
        """
        started = time.monotonic()
        report = await self._index_one(
            path, source=source, limit=limit, force=force, watching=watching
        )
        payload = _ingest_payload(report, started)
        return _with_placement(payload, await self._placement(report.connector))

    async def _index_one(
        self,
        path: Path | str,
        *,
        source: str,
        limit: int | None = None,
        force: bool = False,
        watching: Watching | None = None,
    ) -> RunReport:
        """One path, indexed, with no report built and no membership counted.

        Split out so :meth:`index_changes` can walk a batch without paying for a membership
        count per file. The count is two statements over the corpus, which is nothing beside
        one document's parse and embed and is not nothing multiplied by a watch batch — and the
        batch wants one answer at the end anyway, not fifty intermediate ones.

        Raises:
            UnknownEntityError: The path does not exist.
        """
        target = _local(path)
        if not await asyncio.to_thread(target.exists):
            msg = f"no such file or directory: {target}"
            raise UnknownEntityError(msg)
        ingestion = await self._backend.ingestion()
        return await ingestion.index_path(
            await asyncio.to_thread(target.resolve),
            name=source,
            limit=limit,
            force=force,
            watching=watching,
        )

    async def index_changes(
        self,
        changed: Sequence[Path | str],
        *,
        source: str = DEFAULT_SOURCE,
        removed: Sequence[Path | str] = (),
    ) -> r.IngestReport:
        """Apply one batch of filesystem changes: index what appeared, drop what went.

        The service does this rather than the watch loop, because deleting a document means
        deriving its id from ``(workspace, source, source_id)`` — and an identity computed in a
        surface is an identity that can be computed differently in the next surface. A watcher
        hands over paths; what a path *is* stays here.
        """
        started = time.monotonic()
        totals = r.IngestReport(connector=source)
        counts: dict[str, int] = {}
        indexed = skipped = failed = discovered = expanded = unrecorded = 0
        incomplete_report: r.IngestReport | None = None
        for path in changed:
            # Unmeasured, then measured once below: a membership count per file would be the
            # same two statements fifty times over for one answer at the end of the batch.
            report = _ingest_payload(await self._index_one(path, source=source), started)
            discovered += report.discovered
            indexed += report.ingested
            skipped += report.skipped
            failed += report.failed
            expanded += report.expanded
            unrecorded += report.unrecorded
            for status, count in report.by_status.items():
                counts[status] = counts.get(status, 0) + count
            if report.retry_required:
                incomplete_report = report
                break
        if incomplete_report is not None:
            stopped = totals.model_copy(
                update={
                    "discovered": discovered,
                    "ingested": indexed,
                    "skipped": skipped,
                    "failed": failed,
                    "expanded": expanded,
                    "by_status": counts,
                    "error": incomplete_report.error,
                    "outcome": "incomplete",
                    "enumeration_completed": False,
                    "watermark_advanced": False,
                    "retry_required": True,
                    "unrecorded": unrecorded,
                    "incomplete_reason": incomplete_report.incomplete_reason,
                    "elapsed_ms": _millis(started),
                }
            )
            return _with_placement(stopped, await self._placement(source))
        gone = 0
        for path in removed:
            identifier = document_id_of(self.workspace, source, str(_local(path).resolve()))
            try:
                await self.document_delete(identifier)
            except UnknownEntityError:
                # A path that was never indexed, or one already removed. A watcher reports
                # every deletion it sees, including of files manicule never held.
                continue
            gone += 1
        if gone:
            counts["deleted"] = gone
        applied = totals.model_copy(
            update={
                "discovered": len(list(changed)),
                "ingested": indexed,
                "skipped": skipped,
                "failed": failed,
                # Accumulated in the loop above and then dropped here, so a watch batch that
                # expanded an archive reported the container and none of its members. The
                # incomplete branch already carries both; this one is the same report.
                "expanded": expanded,
                "unrecorded": unrecorded,
                "by_status": counts,
                "elapsed_ms": _millis(started),
            }
        )
        # Counted after the deletions above, not before them: a batch that removed the last
        # document of a collection-less directory has changed the answer. After the payload
        # too, so the two statements stay outside the elapsed time they would otherwise pad.
        return _with_placement(applied, await self._placement(source))

    async def _placement(self, source: str) -> tuple[int, int] | None:
        """How many of a source's live documents a collection holds, and how many none does.

        **Measured after the run, not counted during it.** The pipeline never writes a
        membership row — rule-driven membership is evaluated at read time and manual membership
        is written only by ``document_create`` — so there is no moment inside a sync at which a
        document "joins" anything to be counted. What is true afterwards is what this reports,
        in two statements over indexed columns.

        **Scoped to the source, because that is what the run is about.** The whole workspace
        would report a number a second connector could move without this one running, and
        narrowing it to the documents this run touched would exclude the ones it skipped as
        unchanged — which are in exactly the same collections, and are most of a routine sync.

        **``ValidationError`` is in the caught set, and it is the one that is not obvious.**
        Counting reads every stored rule through ``CollectionRule.model_validate``, which is
        deliberate — a hand-edited ``auto_rules`` row fails where it is read rather than quietly
        selecting a different set — and the model forbids unknown fields, so a rule written by a
        newer manicule raises here on an older one. Raising out of a *read* is right; raising out
        of a completed sync, and taking its result with it, is not.

        **The two counts are two statements, so the pair is reconciled rather than subtracted
        blind.** Nothing holds a lock across them — this is a diagnostic, and taking one to
        make a diagnostic consistent would be the tail wagging the dog — so a document deleted
        between them leaves ``uncollected`` above ``total``, and a bare subtraction yields a
        negative ``collected`` that ``IngestReport`` refuses outright. A completed sync failing
        validation on the way out, over a number describing it, is a far worse outcome than a
        figure that is one stale in a race nobody will see.

        Returns:
            ``(collected, uncollected)``, or ``None`` when the store could not answer. ``None``
            rather than zeroes, and rather than raising: a sync that ran, advanced its watermark
            and indexed a corpus has succeeded, and failing it over a diagnostic count would
            report the opposite of what happened. The failure is logged and the two fields say
            they were not measured.
        """
        try:
            store = await self._backend.organization()
            documents = await self._backend.documents()
            uncollected = await store.count_uncollected(source=source)
            total = await documents.count_documents(source=source)
        except (ManiculeError, SQLAlchemyError, OSError, ValidationError):
            _log.warning("collection membership could not be counted for %r", source)
            return None
        held = min(uncollected, total)
        return (total - held, held)

    async def connector_sync(
        self,
        name: str,
        *,
        limit: int | None = None,
        watching: Watching | None = None,
        acquire_only: bool = False,
    ) -> r.IngestReport:
        """Run one configured connector.

        ``watching`` is called with one sentence each time a document reaches a terminal
        outcome. It exists for the proxied command line, where a sync runs in the server and the
        person who asked for it is looking at a different process's terminal — without it a long
        sync is indistinguishable from a hung one. Nothing else passes it, including the
        scheduler, which has nobody to tell.

        Raises:
            UnknownEntityError: Configuration has no connector by that name.
            PolicyError: The source is configured ``enabled = false``. Refused rather than run,
                because the setting existed and was reported by ``connector list`` while nothing
                consulted it — so an operator who disabled a source, and checked, was told it was
                off by the same program that would then sync it. A disabled source that syncs is
                worse than no switch at all: the switch is what they trusted.
        """
        started = time.monotonic()
        configured = self._configured_connector(name)
        if not configured.enabled:
            msg = (
                f"connector {name!r} is configured `enabled = false`. Set it to true in "
                f"[connectors.{name}] to sync it, or use `manicule index <path>` for a one-off "
                f"that does not change the source's configuration."
            )
            raise PolicyError(msg)
        ingestion = await self._backend.ingestion()
        retain_source_bytes = configured.retain_source_bytes
        if retain_source_bytes is None:
            retain_source_bytes = self.settings.storage.retain_source_bytes
        # Discovery runs in a child task. Give it and the following reconciliation
        # one identity so a pinned source can reuse exactly the inventory it published.
        with sync_scope.set(SyncScope()):
            report = await ingestion.sync(
                name,
                limit=limit,
                watching=watching,
                acquire_only=acquire_only,
                retain_source_bytes=retain_source_bytes,
            )
            payload = _with_placement(
                _ingest_payload(report, started), await self._placement(report.connector)
            )
            if limit is not None or acquire_only or not _walked_whole_source(report):
                return payload
            # After every full sync (`docs/ingest.md` §11). Only a walk that began from no cursor
            # and finished, with everything it accepted landed: a bounded or incomplete run holds a
            # prefix, and a prefix is exactly what reconciliation must never be handed. Reported on
            # the sync's own payload instead of failing it, because the sync succeeded.
            followed = await self._reconcile_after_sync(name)
            if followed is None:
                return payload
            return payload.model_copy(update={"reconciliation": followed})

    def reconcile_interval_s(self, name: str) -> float:
        """Seconds between deletion-detection passes for one connector.

        The connector's own ``reconcile_interval_s`` when it sets one, else
        ``ingest.reconcile_interval_s``. One function, because the scheduler, ``connector list``
        and ``doctor`` all ask, and three readings of one precedence rule would disagree the
        first time it changed.
        """
        configured = self.settings.connectors[name].reconcile_interval_s
        return configured if configured is not None else self.settings.ingest.reconcile_interval_s

    async def _reconciliation_standing(self, name: str) -> ReconciliationStanding:
        store = await self._backend.documents()
        return standing(
            await store.connector_metadata(name),
            live_documents=await store.count_documents(source=name),
        )

    def _configured_connector(self, name: str) -> ConnectorSettings:
        configured = self.settings.connectors.get(name)
        if configured is None:
            known = ", ".join(sorted(self.settings.connectors)) or "none configured"
            msg = f"no connector named {name!r}. Configured: {known}"
            raise UnknownEntityError(msg)
        return configured

    async def connector_reconcile(
        self, name: str, *, dry_run: bool = False
    ) -> r.ConnectorReconciled:
        """Ask one connector's source what it still has, and soft-delete what has left it.

        Incremental sync cannot see a deletion — a deleted document simply stops appearing — so
        this is the operation that removes documents which left their source (``docs/ingest.md``
        §11). It enumerates ids only, applies the diff only on a clean completion, refuses a
        diff above ``ingest.reconcile_max_delete_fraction`` and records it as a proposal for
        :meth:`connector_reconcile_resolve`, and only ever soft-deletes.

        A served manicule runs this itself, on ``ingest.reconcile_interval_s`` or the
        connector's own ``reconcile_interval_s``, and after every full sync. This is the same
        pass reached by hand, and it also runs when a pass is not yet due.

        ``dry_run`` enumerates the source and reports what *would* be deleted, then consumes the
        inventory: a preview is never later replayed as authority to delete, so applying
        afterwards enumerates again. The result is counts only — never a source id, title or URI.

        Raises:
            UnknownEntityError: Configuration has no connector by that name.
            PolicyError: The source is configured ``enabled = false``.
        """
        configured = self._configured_connector(name)
        if not configured.enabled:
            msg = (
                f"connector {name!r} is configured `enabled = false`. Set it to true in "
                f"[connectors.{name}] to reconcile it."
            )
            raise PolicyError(msg)
        result = await self._run_pass(name, dry_run=dry_run)
        return _reconciled("dry_run" if dry_run else "reconcile", result)

    async def connector_reconcile_resolve(
        self, name: str, *, confirm: bool
    ) -> r.ConnectorReconciled:
        """Apply, or discard, the deletion proposal the ceiling refused for one connector.

        Confirming deletes exactly the reviewed set — soft, recoverable inside the grace period
        — and skips any document that was republished or seen at its source since; it does not
        enumerate again. Discarding deletes nothing, clears the proposal, and restarts the
        interval so the schedule does not re-propose the same deletion within the hour.

        Not refused for a disabled connector, unlike a pass: a proposal that was waiting when
        the connector was switched off still has to be answerable.

        Raises:
            UnknownEntityError: Configuration has no connector by that name.
        """
        self._configured_connector(name)
        ingestion = await self._backend.ingestion()
        result = await ingestion.resolve_proposal(name, confirm=confirm)
        return _reconciled("confirm" if confirm else "discard", result)

    async def reconcile_if_due(self, name: str) -> r.ConnectorReconciled | None:
        """Run one pass if the connector is due, or return ``None`` to say it was not.

        What the scheduler calls. Not due when disabled, when it holds no live documents (a
        source nothing has been synced from has nothing to lose, and enumerating it would only
        spend requests), when a proposal waits for an operator, or when the interval has not
        elapsed since the last pass concluded. Raises what a pass raises before it starts —
        notably a missing session — so the scheduler can treat that as it treats a sync's.
        """
        configured = self.settings.connectors.get(name)
        if configured is None or not configured.enabled:
            return None
        interval_s = self.reconcile_interval_s(name)
        state = await self._reconciliation_standing(name)
        if not state.due(interval_s=interval_s):
            return None
        # And again under the guard, which the pass takes after this look: another pass may
        # finish, or record a proposal, while this one queues for it.
        result = await self._run_pass(
            name, dry_run=False, eligible=lambda standing_: standing_.due(interval_s=interval_s)
        )
        return None if result.skipped else _reconciled("reconcile", result)

    async def _reconcile_after_sync(self, name: str) -> r.ConnectorReconciled | None:
        """The pass that follows a completed full sync, or ``None`` when there is nothing to do.

        Skipped for a connector with no documents and for one with a proposal waiting, on the
        scheduler's own rules: a newer inventory supersedes the proposal an operator is
        reviewing. Any failure is returned as an outcome rather than raised, since the sync it
        follows has already succeeded.
        """
        state = await self._reconciliation_standing(name)
        if state.live_documents == 0 or state.proposal_pending:
            return None
        try:
            result = await self._run_pass(
                name,
                dry_run=False,
                eligible=lambda standing_: (
                    standing_.live_documents > 0 and not standing_.proposal_pending
                ),
            )
            return None if result.skipped else _reconciled("reconcile", result)
        except (ManiculeError, ValueError, OSError) as exc:
            return r.ConnectorReconciled(
                connector=name,
                action="reconcile",
                outcome="failed",
                error_type=type(exc).__name__,
            )

    async def _run_pass(
        self,
        name: str,
        *,
        dry_run: bool,
        eligible: Callable[[ReconciliationStanding], bool] | None = None,
    ) -> Reconciliation:
        """Hand one pass to the ingest port with the configured ceiling."""
        ingestion = await self._backend.ingestion()
        return await ingestion.reconcile(
            name,
            dry_run=dry_run,
            max_delete_fraction=self.settings.ingest.reconcile_max_delete_fraction,
            eligible=eligible,
        )

    async def connector_login(
        self,
        name: str,
        *,
        cookies: str = "",
        forget: bool = False,
        browser: bool = False,
        browser_state: Path | str | None = None,
        manual_cookie: bool = False,
        browser_provider: str | None = None,
        timeout_seconds: float | None = None,
        allow_insecure_state: bool = False,
        provider: BrowserSessionProvider | None = None,
        store: SessionStore | None = None,
    ) -> r.ConnectorSignedIn:
        """Capture the browser session a Confluence source authenticates with, or forget it.

        Three ways in, one way through. ``--browser`` drives a browser the person signs in to,
        ``--browser-state`` imports a Playwright state file somebody else's tooling wrote, and the
        default asks for a pasted ``Cookie`` header. All three end at
        :func:`~manicule.connectors.sessions.capture_cookies`, which proves the cookies against
        the instance before anything is stored — so a session copied short, taken from the wrong
        tab, extracted from a state file belonging to another site, or collected from a browser
        the person had not finished signing in to is refused rather than persisted. Otherwise the
        first thing to use it would be the first page of the next sync.

        **manicule never sees the password on any of the three.** There is no parameter here that
        could carry one and no code path that would accept one. On the browser path the person
        types into a browser manicule opened, which is a weaker statement than the other two —
        :mod:`manicule.connectors.browser` says exactly how much weaker and what replaces it.

        **A failed login leaves a working credential alone.** Nothing is removed before the
        replacement is verified, so a timeout, a closed window or a dead session costs the attempt
        and not the session already stored.

        Args:
            name: The configured source. It must exist, be enabled, and be a Confluence source,
                which is the only type that authenticates this way.
            cookies: The ``Cookie`` header from a signed-in browser. The manual path.
            forget: Remove the stored session instead of capturing one.
            browser: Open a browser and wait for the person to sign in.
            browser_state: Import cookies from a Playwright ``storage_state`` document.
            timeout_seconds: How long the browser path waits. ``None`` uses the source's
                ``browser_timeout_seconds``.
            allow_insecure_state: Import a state file other users on this machine can read.
            provider: What opens the browser. ``None`` uses Playwright. A parameter so the flow
                can be exercised without one, on the same principle as ``capture``'s ``transport``.
            store: Where the captured session goes. ``None`` uses this process's own vault,
                which is right for a server running this on its own behalf and wrong for the
                command line — there the browser opens where the person is and the credential
                has to end up in the server, so the command line passes a store that hands it
                over the control socket. A parameter rather than a branch on "am I a server",
                because a session's destination is a fact the caller knows and this does not.

        Raises:
            UnknownEntityError: Configuration has no connector by that name.
            PolicyError: The source is configured ``enabled = false``.
            ConfigError: That connector is not a Confluence source, more than one way in was
                asked for, the material carried no usable cookies, or the instance would not
                confirm who the session belongs to.
        """
        from manicule.connectors.config import (  # noqa: PLC0415 - no HTTP stack at import
            CONNECTOR_NAME,
            GMAIL_CONNECTOR_NAME,
            ConfluenceConfig,
        )
        from manicule.connectors.outlook_config import OUTLOOK_CONNECTOR_NAME  # noqa: PLC0415
        from manicule.connectors.sessions import (  # noqa: PLC0415
            capture,
            capture_cookies,
            default_store,
        )

        chosen = [
            label
            for label, asked in (
                ("--browser", browser),
                ("--browser-provider", browser_provider is not None),
                ("--browser-state", browser_state is not None),
                ("--manual-cookie", manual_cookie),
                ("--forget", forget),
            )
            if asked
        ]
        if len(chosen) > 1:
            msg = (
                f"{' and '.join(chosen)} were given together, and each is a different thing to "
                f"do with this source's credential. Pick one."
            )
            raise ConfigError(msg)

        # Settings directly rather than ``Runtime.connector(name)``, which every other
        # connector operation uses. That builds the connector, and building it resolves the
        # credential — which is the thing this operation exists to capture, and which by
        # definition is not there yet the first time somebody runs this.
        configured = self._enabled_source(name)
        if configured.type != CONNECTOR_NAME:
            hint = (
                " A Gmail or Outlook source is signed in with a refresh token instead, which the "
                "command line mints (`manicule connector login`)."
                if configured.type in {GMAIL_CONNECTOR_NAME, OUTLOOK_CONNECTOR_NAME}
                else ""
            )
            msg = (
                f"{name!r} is a {configured.type!r} source, and a browser session is how the "
                f"{CONNECTOR_NAME!r} connector authenticates against an instance behind an "
                f"identity provider. Nothing else has a session to capture.{hint}"
            )
            raise ConfigError(msg)
        config = ConfluenceConfig.model_validate(configured.options)
        keeper = store if store is not None else default_store()
        if forget:
            await keeper.forget(config.base_url)
            return r.ConnectorSignedIn(
                name=name,
                base_url=config.base_url,
                account="",
                captured_at="",
                expires_at="",
                stored_in=keeper.describe(),
                forgotten=True,
            )

        selected = self._selected_provider(
            browser=browser,
            browser_provider=browser_provider,
            browser_state=browser_state,
            manual_cookie=manual_cookie,
            injected=provider,
        )
        if selected is BrowserProvider.BROWSER_STATE:
            if browser_state is None:
                msg = (
                    f"the {selected.value!r} provider imports a Playwright storage_state "
                    f"document and none was named. Pass `--browser-state <file>`, or choose a "
                    f"provider that does not need one."
                )
                raise ConfigError(msg)
            session = await capture_cookies(
                config,
                _state_cookies(config, browser_state, allow_insecure=allow_insecure_state),
                store=keeper,
            )
        elif selected is BrowserProvider.MANUAL_COOKIE:
            session = await capture(config, cookies, store=keeper)
        else:
            session = await capture_cookies(
                config,
                await self._browser_cookies(
                    config,
                    provider=provider,
                    timeout_seconds=timeout_seconds,
                    selected=selected,
                ),
                store=keeper,
            )
        expires = session.captured_at + timedelta(hours=config.session_max_age_hours)
        return r.ConnectorSignedIn(
            name=name,
            base_url=config.base_url,
            account=session.account,
            captured_at=session.captured_at.isoformat(),
            expires_at=expires.isoformat(),
            stored_in=keeper.describe(),
        )

    def _enabled_source(self, name: str) -> ConnectorSettings:
        """The configured source by that name, which must exist and be enabled.

        Settings directly rather than ``Runtime.connector(name)``, which every other connector
        operation uses. That builds the connector, and building it resolves the credential —
        which is the thing a login exists to produce, and which by definition is not there yet
        the first time somebody runs one.

        Raises:
            UnknownEntityError: Configuration has no connector by that name.
            PolicyError: The source is configured ``enabled = false``.
        """
        configured = self._configured_connector(name)
        if not configured.enabled:
            msg = (
                f"connector {name!r} is configured `enabled = false`, so a credential captured "
                f"for it would not be used by anything. Set it to true in [connectors.{name}] "
                f"first."
            )
            raise PolicyError(msg)
        return configured

    async def connector_login_gmail(
        self,
        name: str,
        *,
        sink: TokenSink,
        timeout_seconds: float | None = None,
        announce: Callable[[str], None] | None = None,
        open_browser: Callable[[str], object] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> r.ConnectorTokenIssued:
        """Mint a refresh token for a Gmail source, prove it reads the source's mailbox, and put it.

        Google's installed-app flow in a browser on this machine
        (:func:`~manicule.connectors.gmail_login.mint_refresh_token`), then the same check
        ``doctor`` makes — one refresh and one ``users.getProfile`` — against the source's
        ``account``, then the sink. In that order and no other:

        - **The sink is checked first**, before the browser opens, so a destination that could
          not take the token is found before somebody has signed in, not after.
        - **The mailbox is checked before anything is written.** A browser signed in to a
          different Google account yields a perfectly good token for the wrong mailbox, and the
          instance pins one mailbox (``docs/connectors/gmail.md`` §1.4). That token is refused
          and written nowhere; neither address is printed.

        **Nothing is stored by manicule.** The token goes where the caller said and the result
        records where, never what. The configuration file is not touched.

        Args:
            name: The configured source. It must exist, be enabled and be a Gmail source.
            sink: Where the token goes: a file created ``0600``, or a stream that is not a
                terminal.
            timeout_seconds: How long to wait for the sign-in. ``None`` waits five minutes.
            announce: Receives the progress lines, which include the address to open by hand.
            open_browser: Opens an address; the default browser when ``None``.
            transport: Replaces the network, for the reason ``capture``'s parameter does.

        Raises:
            UnknownEntityError: Configuration has no connector by that name.
            PolicyError: The source is configured ``enabled = false``.
            ConfigError: Not a Gmail source, its options or client secret do not resolve, the
                sink is unusable, or the HTTP client is not installed.
            CredentialError: The sign-in failed, or the token reads another mailbox.
        """
        from manicule.connectors.config import (  # noqa: PLC0415 - no HTTP stack at import
            GMAIL_CONNECTOR_NAME,
            GmailConfig,
            resolve_gmail_client_secret,
        )
        from manicule.connectors.credentials import gmail_credential  # noqa: PLC0415
        from manicule.connectors.errors import MailboxMismatchError  # noqa: PLC0415
        from manicule.connectors.gmail_login import (  # noqa: PLC0415
            DEFAULT_SIGN_IN_TIMEOUT_SECONDS,
            GMAIL_READONLY_SCOPE,
            mint_refresh_token,
        )

        configured = self._enabled_source(name)
        if configured.type != GMAIL_CONNECTOR_NAME:
            msg = (
                f"{name!r} is a {configured.type!r} source. A refresh token is how a "
                f"{GMAIL_CONNECTOR_NAME!r} source authenticates; nothing else has one to mint."
            )
            raise ConfigError(msg)
        # The same merge `doctor` makes, so the two read one set of options.
        options = {
            **self.settings.component_config("connector", GMAIL_CONNECTOR_NAME),
            **configured.options,
        }
        try:
            config = GmailConfig.model_validate(options)
        except ValidationError as exc:
            fields = ", ".join(sorted({".".join(map(str, e["loc"])) for e in exc.errors()}))
            msg = (
                f"the options of {name!r} are not valid ({fields}). Fix [connectors.{name}."
                f"options] as docs/connectors/gmail.md §1.3 shows."
            )
            raise ConfigError(msg) from exc
        config = config.model_copy(
            update={"client_secret": resolve_gmail_client_secret(config, instance=name)}
        )

        sink.check()
        token = await mint_refresh_token(
            config,
            announce=announce if announce is not None else (lambda _message: None),
            open_browser=open_browser,
            timeout_seconds=(
                DEFAULT_SIGN_IN_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
            ),
            transport=transport,
        )
        credential = gmail_credential(
            config.model_copy(update={"refresh_token": token}), instance=name, transport=transport
        )
        try:
            await credential.confirm_mailbox(config.account)
        except MailboxMismatchError:
            # Not the credential's own message, which says a *run* did not begin and points at
            # `connector login` as the cure — advice that is circular here.
            msg = (
                "the account that signed in is not the mailbox this instance indexes, so the "
                "token was discarded and nothing was written. Sign in as the configured "
                "account (an alias of it counts as different; configure the primary address). "
                "The extra grant can be removed from that account's third-party access."
            )
            raise MailboxMismatchError(msg) from None
        sink.write(token)
        return r.ConnectorTokenIssued(
            name=name,
            account=config.account,
            scope=GMAIL_READONLY_SCOPE,
            written_to=sink.describe(),
        )

    async def connector_login_outlook(
        self,
        name: str,
        *,
        sink: TokenSink,
        timeout_seconds: float | None = None,
        announce: Callable[[str], None] | None = None,
        open_browser: Callable[[str], object] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> r.ConnectorTokenIssued:
        """Mint a refresh token for an Outlook source, prove it reads the source's mailbox, put it.

        Entra's authorization code flow with PKCE in a browser on this machine
        (:func:`~manicule.connectors.outlook_login.mint_refresh_token`), then the same check
        ``doctor`` makes (one refresh and one ``GET /me``) against the source's ``account``, then
        the sink, in that order and no other:

        - **The sink is checked first**, before the browser opens.
        - **The mailbox is checked before anything is written.** A browser signed in to a
          different account yields a perfectly good token for the wrong mailbox, and the instance
          pins one (``docs/connectors/outlook.md`` §1.4). That token is refused and written
          nowhere; neither address is printed.

        **Nothing is stored by manicule.** The token goes where the caller said and the result
        records where, never what. The configuration file is not touched.

        Args:
            name: The configured source. It must exist, be enabled and be an Outlook source.
            sink: Where the token goes: a file created ``0600``, or a stream that is not a
                terminal.
            timeout_seconds: How long to wait for the sign-in. ``None`` waits five minutes.
            announce: Receives the progress lines, which include the address to open by hand.
            open_browser: Opens an address; the default browser when ``None``.
            transport: Replaces the network, for the reason ``capture``'s parameter does.

        Raises:
            UnknownEntityError: Configuration has no connector by that name.
            PolicyError: The source is configured ``enabled = false``.
            ConfigError: Not an Outlook source, its options do not validate, the sink is
                unusable, or the HTTP client is not installed.
            CredentialError: The sign-in failed, or the token reads another mailbox.
        """
        from manicule.connectors.errors import MailboxMismatchError  # noqa: PLC0415
        from manicule.connectors.outlook_auth import outlook_credential  # noqa: PLC0415
        from manicule.connectors.outlook_config import (  # noqa: PLC0415 - no HTTP stack at import
            OUTLOOK_CONNECTOR_NAME,
            OutlookConfig,
        )
        from manicule.connectors.outlook_login import (  # noqa: PLC0415
            DEFAULT_SIGN_IN_TIMEOUT_SECONDS,
            mint_refresh_token,
        )

        configured = self._enabled_source(name)
        if configured.type != OUTLOOK_CONNECTOR_NAME:
            msg = (
                f"{name!r} is a {configured.type!r} source. A refresh token is how an "
                f"{OUTLOOK_CONNECTOR_NAME!r} source authenticates; nothing else has one to mint."
            )
            raise ConfigError(msg)
        # The same merge `doctor` makes, so the two read one set of options.
        options = {
            **self.settings.component_config("connector", OUTLOOK_CONNECTOR_NAME),
            **configured.options,
        }
        try:
            config = OutlookConfig.model_validate(options)
        except ValidationError as exc:
            fields = ", ".join(sorted({".".join(map(str, e["loc"])) for e in exc.errors()}))
            msg = (
                f"the options of {name!r} are not valid ({fields}). Fix [connectors.{name}."
                f"options] as docs/connectors/outlook.md §1.3 shows."
            )
            raise ConfigError(msg) from exc

        sink.check()
        token = await mint_refresh_token(
            config,
            announce=announce if announce is not None else (lambda _message: None),
            open_browser=open_browser,
            timeout_seconds=(
                DEFAULT_SIGN_IN_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
            ),
            transport=transport,
        )
        credential = outlook_credential(
            config.model_copy(update={"refresh_token": token, "refresh_token_file": None}),
            instance=name,
            transport=transport,
        )
        try:
            await credential.confirm_mailbox(config.account)
        except MailboxMismatchError:
            # Not the credential's own message, which says a *run* did not begin and points at
            # `connector login` as the cure, which is circular here.
            msg = (
                "the account that signed in is not the mailbox this instance indexes, so the "
                "token was discarded and nothing was written. Sign in as the configured "
                "account (an alias of it counts as different). The extra grant can be removed "
                "from that account's apps and permissions."
            )
            raise MailboxMismatchError(msg) from None
        sink.write(token)
        return r.ConnectorTokenIssued(
            name=name,
            account=config.account,
            scope=" ".join(config.scopes),
            written_to=sink.describe(),
        )

    def _selected_provider(
        self,
        *,
        browser: bool,
        browser_provider: str | None,
        browser_state: Path | str | None,
        manual_cookie: bool,
        injected: BrowserSessionProvider | None,
    ) -> BrowserProvider:
        """This workspace's answer to :func:`selected_provider`."""
        return selected_provider(
            browser=browser,
            browser_provider=browser_provider,
            browser_state=browser_state,
            manual_cookie=manual_cookie,
            injected=injected,
            configured=self.settings.authentication.confluence.default_provider,
        )

    async def _browser_cookies(
        self,
        config: ConfluenceConfig,
        *,
        provider: BrowserSessionProvider | None,
        timeout_seconds: float | None,
        selected: BrowserProvider = BrowserProvider.BUNDLED_CHROMIUM,
    ) -> Mapping[str, SecretStr]:
        """Sign in through a browser and return the cookies that belong to this instance.

        The filter is applied *here* rather than inside the provider, so that every provider —
        Playwright today, something else later — is held to it by the caller rather than by its
        own good behavior. An identity provider's cookies never reach the store because they
        never get past this line.
        """
        from manicule.connectors.browser import (  # noqa: PLC0415 - optional dependency
            origin_cookies,
        )

        driver = provider if provider is not None else self._driver_for(selected)
        # `is None` rather than `or`: a `--timeout 0` is falsy, and folding it into the default
        # would silently wait five minutes for somebody who asked to wait none. Zero is refused
        # at the command line rather than substituted, so neither reading is invented here.
        wait = config.browser_timeout_seconds if timeout_seconds is None else timeout_seconds
        candidates = await driver.authenticate(config, timeout_seconds=wait)
        found = origin_cookies(candidates, base_url=config.base_url)
        if not found:
            msg = (
                f"the browser finished with no cookies for {config.base_url}. Nothing has been "
                f"stored and any previously stored session is untouched. If sign-in redirected "
                f"to a different host than the one configured, check base_url names the site "
                f"root including any context path."
            )
            raise ConfigError(msg)
        return found

    def _driver_for(self, selected: BrowserProvider) -> BrowserSessionProvider:
        """Build the provider object `selected` names, or refuse without trying another.

        **Every failure here is a refusal rather than a substitution**, which is the whole of
        acceptance criterion 4. A browser that is not installed, a name that matches two of
        them, a profile directory that cannot be made safely — each raises
        `ProviderRefusedError` naming what this machine does have, and none of them returns a
        different provider that happens to work.

        Raises:
            ProviderRefusedError: The named provider cannot be built on this machine.
        """
        from manicule.connectors.browser import (  # noqa: PLC0415 - optional dependency
            InstalledChromiumProvider,
            PlaywrightProvider,
            private_profile,
            resolve_browser,
        )

        if selected is not BrowserProvider.INSTALLED_CHROMIUM:
            return PlaywrightProvider()
        auth = self.settings.authentication.confluence
        profile = auth.profile_dir or (self.settings.data_dir / "browser-auth" / "default")
        return InstalledChromiumProvider(
            executable=resolve_browser(auth.installed_browser),
            profile_dir=private_profile(profile),
        )

    async def connector_list(self) -> r.ConnectorList:
        """Every configured source, with what the last run recorded."""
        store = await self._backend.documents()
        discovery = self._backend.discovery
        installed: set[str] = (
            set(discovery.registry.names(_connector_kind())) if discovery else set()
        )
        summaries: list[r.ConnectorSummary] = []
        for name, configured in sorted(self.settings.connectors.items()):
            metadata = await store.connector_metadata(name)
            recorded = metadata.get("last_run")
            last_run = cast("dict[str, Any]", recorded) if isinstance(recorded, dict) else {}
            raw_outcome = last_run.get("outcome")
            last_outcome: r.IngestOutcome | None = (
                cast("r.IngestOutcome", raw_outcome)
                if raw_outcome in {"complete", "bounded", "incomplete"}
                else None
            )
            raw_enumeration_completed = last_run.get("enumeration_completed")
            raw_watermark_advanced = last_run.get("watermark_advanced")
            raw_lifecycle = last_run.get("lifecycle")
            last_lifecycle: r.LifecycleProgress | None = None
            if isinstance(raw_lifecycle, dict):
                # Connector metadata is diagnostic history and may predate this contract. One
                # malformed old status must not hide the configured connector itself.
                with contextlib.suppress(ValidationError):
                    last_lifecycle = r.LifecycleProgress.model_validate(raw_lifecycle)
            documents = await store.count_documents(source=name)
            reconciliation = standing(metadata, live_documents=documents)
            interval = self.reconcile_interval_s(name)
            summaries.append(
                r.ConnectorSummary(
                    name=name,
                    type=configured.type,
                    enabled=configured.enabled,
                    installed=configured.type in installed if discovery else True,
                    retain_source_bytes=configured.retain_source_bytes,
                    effective_retain_source_bytes=(
                        self.settings.storage.retain_source_bytes
                        if configured.retain_source_bytes is None
                        else configured.retain_source_bytes
                    ),
                    last_synced_at=_text_or_none(metadata.get("last_synced_at")),
                    status=_text(metadata.get("status")),
                    documents=documents,
                    last_outcome=last_outcome,
                    retry_required=last_run.get("retry_required") is True,
                    last_error_type=_text(last_run.get("error_type")),
                    last_enumeration_completed=(
                        raw_enumeration_completed
                        if isinstance(raw_enumeration_completed, bool)
                        else None
                    ),
                    last_watermark_advanced=(
                        raw_watermark_advanced if isinstance(raw_watermark_advanced, bool) else None
                    ),
                    last_lifecycle=last_lifecycle,
                    full_inventory_authority=_configured_full_inventory_authority(configured),
                    reconcile_interval_s=interval if configured.enabled else None,
                    last_reconciled_at=(
                        reconciliation.last_clean_at.isoformat()
                        if reconciliation.last_clean_at is not None
                        else None
                    ),
                    reconcile_overdue=configured.enabled
                    and reconciliation.overdue(interval_s=interval),
                    reconcile_proposal_pending=reconciliation.proposal_pending,
                    reconcile_proposal_missing=reconciliation.proposal_missing,
                    reconcile_proposal_live=reconciliation.proposal_live,
                )
            )
        return r.ConnectorList(count=len(summaries), connectors=tuple(summaries))

    async def snapshot_status(self, connector: str) -> r.SnapshotStatusReport:
        """Read aggregate state for the active durable snapshot of one configured source."""
        if connector not in self.settings.connectors:
            raise UnknownEntityError(f"no connector named {connector!r}")
        ingestion = await self._backend.ingestion()
        found = await ingestion.snapshot_status(connector)
        if found is None:
            raise UnknownEntityError("this connector has no durable source snapshot")
        run, verified = found
        return _snapshot_status_report(run, verified, verification_performed=False)

    async def snapshot_verify(self, run_id: str) -> r.SnapshotStatusReport:
        """Verify one workspace-owned manifest without exposing any member identity."""
        ingestion = await self._backend.ingestion()
        found = await ingestion.snapshot_verify(run_id)
        if found is None:
            raise UnknownEntityError("no durable source snapshot has that id")
        run, verified = found
        return _snapshot_status_report(run, verified, verification_performed=True)

    async def rebuild_plan(self, snapshot_id: str) -> r.RebuildPlanReport:
        """Price a connector-free replacement generation from retained source bytes."""
        ingestion = await self._backend.ingestion()
        try:
            estimate = await ingestion.rebuild_plan(snapshot_id)
        except RebuildOperationError:
            raise
        except RebuildTerminalGenerationError as exc:
            raise RebuildTerminalError from exc
        except RebuildLeaseConflictError as exc:
            raise RebuildLeaseError from exc
        except RebuildPublicationValidationError as exc:
            raise RebuildValidationError from exc
        except (SQLAlchemyError, OSError) as exc:
            raise RebuildStorageError from exc
        return _rebuild_plan_report(estimate)

    async def rebuild_run(self, snapshot_id: str) -> r.RebuildRunReport:
        """Execute or resume the deterministic generation for one snapshot and target."""
        ingestion = await self._backend.ingestion()
        try:
            checkpoint = await ingestion.rebuild_run(snapshot_id, secrets.token_urlsafe(24))
        except RebuildOperationError:
            raise
        except RebuildTerminalGenerationError as exc:
            raise RebuildTerminalError from exc
        except RebuildLeaseConflictError as exc:
            raise RebuildLeaseError from exc
        except RebuildPublicationValidationError as exc:
            raise RebuildValidationError from exc
        except (SQLAlchemyError, OSError) as exc:
            raise RebuildStorageError from exc
        return _rebuild_run_report(checkpoint)

    async def rebuild_status(self, generation_id: str) -> r.RebuildRunReport:
        """Read one workspace-owned offline rebuild checkpoint."""
        ingestion = await self._backend.ingestion()
        try:
            checkpoint = await ingestion.rebuild_status(generation_id)
        except RebuildOperationError:
            raise
        except RebuildTerminalGenerationError as exc:
            raise RebuildTerminalError from exc
        except RebuildLeaseConflictError as exc:
            raise RebuildLeaseError from exc
        except RebuildPublicationValidationError as exc:
            raise RebuildValidationError from exc
        except (SQLAlchemyError, OSError) as exc:
            raise RebuildStorageError from exc
        if checkpoint is None:
            raise UnknownEntityError("no durable offline rebuild has that generation id")
        return _rebuild_run_report(checkpoint)

    async def connector_sidecar(
        self,
        root: Path | str | None = None,
        *,
        source: str = "",
        force: bool = False,
    ) -> r.SidecarReport:
        """Write a sidecar manifest beside every enriched HTML page under a root.

        Enriched standalone HTML — one file per page, carrying the page's own id, space, version,
        modification time and canonical address in a machine-identifiable section — is indexed
        perfectly well by ordinary filesystem ingestion today, and cited by its filename and a
        ``file://`` URI, because that is all the connector was given. This reads the identity out
        of each page and records it in the manifest format the filesystem connector *already*
        reads, so the pages become properly citable without a new connector, a new ingestion path
        or a change to the provenance interface.

        **The source files are never modified.** The manifest is written beside each page, at a
        path derived from where the walk found the file, so nothing read out of a document can
        influence where anything is written.

        **``source`` is what makes a custom exporter convertible at all.** Without it the run uses
        the built-in default profile, which is correct for a corpus that matches the default and
        is *predictably useless* for one that does not: every page reports ``no_profile`` and no
        manifest is written, while the configured sync over the same directory adapts all of them.
        Naming a configured source resolves the root and the profiles from the connector the sync
        would run — :meth:`~manicule.app.ports.Ingesting.connector`, the same object, from the
        same container — so the two cannot hold different readings of one profile.

        Args:
            root: The directory of pages. Walked without following symlinks. With ``source``
                it is optional and bounded: omitted it means the connector's whole root, and
                supplied it must resolve **inside** that root, so a configured source cannot be
                used as a handle for converting an unrelated directory.
            source: A configured connector *instance* name — the key in ``[connectors.<name>]``,
                never a connector type. It must exist, be enabled, be a filesystem source, and
                declare at least one enriched profile.
            force: Replace manifests that already exist. Off by default, because one already
                there was most likely written by hand or by another tool.

        Raises:
            UnknownEntityError: ``root`` is not a directory, or no connector is configured
                under ``source``.
            PolicyError: ``source`` is configured ``enabled = false``. The same refusal
                :meth:`connector_sync` gives, for the same reason: a switch an operator set and
                checked has to mean something on every surface that reads it, and converting a
                disabled source's corpus is preparing an ingest that will not run.
            ConfigError: ``source`` is not a filesystem connector, declares no enriched profile,
                or was named alongside a root outside its own tree. Also raised when neither a
                root nor a source is given, because there is then no directory to walk.
        """
        from manicule.connectors.enriched import DEFAULT_PROFILE  # noqa: PLC0415
        from manicule.connectors.enriched_html import write_sidecars  # noqa: PLC0415

        profiles: tuple[EnrichedProfile, ...] = (DEFAULT_PROFILE,)
        if source:
            connector = await self._filesystem_source(source)
            profiles = connector.profiles
            path = await asyncio.to_thread(_bounded_root, root, connector.root, source)
        elif root is not None:
            path = _local(root)
        else:
            msg = (
                "name a directory to convert, or a configured source with `--source <name>`. "
                "`manicule connector list` names the configured ones."
            )
            raise ConfigError(msg)
        if not await asyncio.to_thread(path.is_dir):
            msg = f"no such directory: {path}"
            raise UnknownEntityError(msg)
        root_path = path.resolve()
        # `profiles` exactly as configured, in configured order, with nothing appended. Adding
        # the default to a connector that omitted it would make this run adapt pages the sync
        # will not, which is the disagreement the whole `--source` path exists to remove.
        outcomes = await asyncio.to_thread(write_sidecars, path, force=force, profiles=profiles)
        counts: dict[str, int] = {}
        for outcome in outcomes:
            counts[outcome.outcome.value] = counts.get(outcome.outcome.value, 0) + 1
        return r.SidecarReport(
            root=str(root_path),
            source=source,
            profiles=tuple(profile.name for profile in profiles),
            considered=len(outcomes),
            written=sum(1 for outcome in outcomes if outcome.written),
            # Every considered file lands in exactly one bucket, adapted ones included, so the
            # counts sum to `considered` and a run that adapted nothing states which kind of
            # nothing it was rather than leaving that to be inferred from an empty `written`.
            by_outcome=counts,
            skipped=tuple(
                # Relative to the root, which the report has already named. Absolute paths here
                # repeat the root on every row and push the reason — the part that says what to
                # do next — off the side of a terminal table.
                r.SidecarSkip(
                    path=_relative_to(outcome.path, root_path),
                    reason=outcome.skipped_reason,
                    outcome=outcome.outcome.value,
                )
                for outcome in outcomes
                if not outcome.written
            ),
        )

    async def _filesystem_source(
        self, name: str, *, require_profiles: bool = True
    ) -> FilesystemConnector:
        """The constructed filesystem connector for a configured source, or a stated refusal.

        Every check here answers "would naming this source produce a conversion that agrees with
        the sync?", and each one fails loudly rather than degrading to the default profile —
        which is the behavior being removed. A silent fallback would put the operator back where
        they started: a command that runs, reports ``no_profile`` for every page, and leaves them
        to work out that the flag they passed did nothing.

        Ordered so that the cheap configuration questions are answered before anything is built.
        A disabled or mistyped source should not construct a connector to be told it was the
        wrong one.

        ``require_profiles`` is the one check that is not universal, and it is a parameter
        rather than a second resolver because every other question here — configured, enabled,
        a filesystem source, actually building one — is asked identically by both callers.
        Sidecar generation needs enriched profiles; authoring needs a **root**, and refusing to
        author into a plain directory of markdown because it declares no HTML export convention
        would be a check borrowed from an unrelated operation.
        """
        from manicule.connectors.config import FILESYSTEM_CONNECTOR_NAME  # noqa: PLC0415
        from manicule.connectors.filesystem import FilesystemConnector  # noqa: PLC0415

        configured = self.settings.connectors.get(name)
        if configured is None:
            known = ", ".join(sorted(self.settings.connectors)) or "none configured"
            # Named as an instance rather than a type, because the commonest mistake is passing
            # `filesystem` — the connector's *kind* — and getting an error that does not say
            # which of the two kinds of name was wanted.
            msg = (
                f"no connector named {name!r}. `--source` names a configured instance — the key "
                f"in [connectors.<name>] — rather than a connector type. Configured: {known}"
            )
            raise UnknownEntityError(msg)
        if not configured.enabled:
            msg = (
                f"connector {name!r} is configured `enabled = false`. Set it to true in "
                f"[connectors.{name}] to convert its corpus, or pass the directory as an "
                f"argument for a one-off that does not consult the source's configuration."
            )
            raise PolicyError(msg)
        if configured.type != FILESYSTEM_CONNECTOR_NAME:
            msg = (
                f"{name!r} is a {configured.type!r} source, and sidecar generation writes into a "
                f"local directory of exported pages. Only a {FILESYSTEM_CONNECTOR_NAME!r} source "
                f"has one."
            )
            raise ConfigError(msg)
        ingestion = await self._backend.ingestion()
        connector = await ingestion.connector(name)
        if not isinstance(connector, FilesystemConnector):
            # Reachable only where a plugin has registered something else under the filesystem
            # name. Refused rather than duck-typed: the two attributes read below decide where
            # this writes and what it recognizes, and guessing that an unknown class means the
            # same thing by them is how a conversion ends up rooted somewhere nobody named.
            # "builds an instance of X" rather than "builds a X": the type name is interpolated,
            # so no fixed article is right for all of them — the class this actually fires on
            # most often is `object`, and the message read "builds a object".
            msg = (
                f"{name!r} is configured as a {FILESYSTEM_CONNECTOR_NAME!r} source but builds an "
                f"instance of {type(connector).__name__}, which does not declare a root and "
                f"enriched profiles this can convert with."
            )
            raise ConfigError(msg)
        if require_profiles and not connector.profiles:
            msg = (
                f"{name!r} declares an empty `enriched_profiles`, which turns adaptation off: "
                f"every HTML file under it is indexed as ordinary HTML and none is an enriched "
                f"export. A conversion under that configuration would report `no_profile` for "
                f"every page and write nothing. Configure the profile this exporter uses, or "
                f"pass the directory as an argument to convert it with the built-in default."
            )
            raise ConfigError(msg)
        return connector

    # --- documents ------------------------------------------------------------------------

    async def document_list(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        source: str | None = None,
        media_type: str | None = None,
    ) -> r.DocumentList:
        """A page of this workspace's documents, newest first — those the caller may read."""
        store = await self._backend.documents()
        readers = await self._reader_set()
        selector = Filter(
            workspace_ids=frozenset({self.workspace}),
            sources=frozenset({source}) if source else frozenset(),
            media_types=frozenset({media_type}) if media_type else frozenset(),
            readers=readers,
        )
        found = require_readable(
            readers,
            require_owned(
                self.workspace, await store.list_documents(selector, limit=limit, offset=offset)
            ),
        )
        return r.DocumentList(
            count=len(found),
            limit=limit,
            offset=offset,
            documents=tuple(_summary(document) for document in found),
        )

    async def document_get(self, document_id: str, *, chunks: bool = False) -> r.DocumentDetail:
        """One document, optionally with its stored chunks.

        Raises:
            UnknownEntityError: No live document with that id **in this workspace**. The
                message never says whether it exists elsewhere, because that answer is itself
                a cross-tenant disclosure.
        """
        store = await self._backend.documents()
        document = await self._visible(await store.get_document(document_id))
        if document is None:
            msg = (
                f"no live document {document_id!r} in workspace {self.workspace!r}. A "
                f"soft-deleted document has to be restored before it can be read."
            )
            raise UnknownEntityError(msg)
        require_owns(self.workspace, document)
        stored: Sequence[Chunk] = await store.document_chunks(document_id) if chunks else ()
        if chunks:
            # The metadata-only path (`chunks=False`) hands back a title and a status, not the
            # document's content, so it is not instrumented — see `_record_content_read`.
            await self._record_content_read(document_id)
        return r.DocumentDetail(
            document=_summary(document, chunk_count=len(stored) if chunks else None),
            chunks=tuple(
                r.DocumentChunk(
                    id=chunk.id,
                    position=chunk.position,
                    kind=chunk.kind.value,
                    heading_path=chunk.heading_path,
                    token_count=chunk.token_count,
                    text=chunk.text,
                    anchor=_json_object(chunk.anchor.model_dump(mode="json")),
                )
                for chunk in stored
            ),
        )

    async def document_resolve(
        self,
        *,
        document_id: str | None = None,
        source: str | None = None,
        source_id: str | None = None,
        uri: str | None = None,
        max_age_s: float | None = None,
        content: bool = True,
    ) -> r.DocumentResolved:
        """One cached document, named by whichever handle the caller happens to hold.

        This is the read that lets another program treat manicule as the local cache of a
        source it does not want to call itself: hand it a Confluence page id or the URL off
        somebody's clipboard, get back the bytes that were fetched, with the metadata needed to
        judge how old they are. Nothing here contacts the source — see :attr:`stale`'s note in
        :class:`~manicule.app.results.DocumentResolved`.

        **Three handles, and they are not equally good.** Exactly one form must be given:

        * ``document_id`` — this installation's own id.
        * ``source`` **and** ``source_id`` together — the connector instance and the id the
          source itself promises is stable, which for Confluence is the page id. This is
          *identity*: it is what ``document_id`` is derived from, so it resolves by computing
          that id rather than by searching, and it cannot match two documents.
        * ``uri`` — display data, and the weakest of the three. A source is free to change it,
          nothing constrains it to be unique, and a match is a lookup rather than a key.

        ``source`` is required alongside ``source_id`` rather than being inferred from the one
        connector that has such a page. Two connectors can carry the same id — a live
        Confluence instance and a snapshot of it are the obvious pair — and guessing between
        them would return a different document depending on what else happened to be indexed.

        Args:
            max_age_s: How old a copy the caller is willing to accept, in seconds. Only ever
                *reported* against, never enforced: the document comes back either way, with
                ``stale`` saying which side of the line it fell. Refusing to answer would leave
                a caller who wanted the bytes anyway with no way to get them and no reason to
                have asked.
            content: Set false to read the metadata and the freshness without paying for the
                bytes. A retained body can be megabytes, and "is my copy current" does not
                need it.

        Raises:
            ValueError: No handle, or more than one, or ``source``/``source_id`` given alone.
            UnknownEntityError: Nothing in this workspace answers to that handle.
            AmbiguousHandleError: A ``uri`` matched more than one document.
        """
        resolved_by, document = await self._resolve_handle(
            document_id=document_id, source=source, source_id=source_id, uri=uri
        )
        require_owns(self.workspace, document)

        # Clamped once, here, so the reported age and the staleness verdict are the same
        # number. A copy stamped in the future is clock skew rather than a document from
        # tomorrow, and a negative age reported as such would look like a defect in manicule.
        age = (
            max((datetime.now(UTC) - document.indexed_at).total_seconds(), 0.0)
            if document.indexed_at is not None
            else None
        )
        body = await self._retained_body(document) if content else _Body()
        if content and body.text is not None:
            # Not instrumented when `content=False`, or when it was asked for and the store had
            # none to give — `body.text is None` there, on `unavailable_reason`'s own rule that
            # "asked for and not held" is not a read of anything.
            await self._record_content_read(document.id)
        return r.DocumentResolved(
            document=_summary(document),
            resolved_by=resolved_by,
            content=body.text,
            encoding=body.encoding,
            byte_count=body.byte_count,
            unavailable_reason=body.reason,
            indexed_at=document.indexed_at,
            version_token=document.version_token,
            age_seconds=age,
            # `None` unless both halves are in hand. A missing `max_age_s` means the question
            # was not asked, and a missing `indexed_at` means there is nothing to measure —
            # answering `False` to either would be a freshness claim built out of a gap.
            stale=(age > max_age_s) if age is not None and max_age_s is not None else None,
        )

    async def _resolve_handle(
        self,
        *,
        document_id: str | None,
        source: str | None,
        source_id: str | None,
        uri: str | None,
    ) -> tuple[r.ResolvedBy, Document]:
        """Turn whichever handle was supplied into one document, or say why it could not."""
        given = [
            name
            for name, supplied in (
                ("document_id", document_id is not None),
                ("source_id", source is not None or source_id is not None),
                ("uri", uri is not None),
            )
            if supplied
        ]
        if not given:
            msg = (
                "name a document: pass document_id, or source and source_id together, or uri. "
                "source and source_id are the identity a source promises is stable; uri is "
                "display data and may match none or several."
            )
            raise ValueError(msg)
        if len(given) > 1:
            msg = (
                f"name a document exactly once; got {' and '.join(given)}. Two handles are "
                f"two questions, and answering the first silently would hide a disagreement "
                f"between them."
            )
            raise ValueError(msg)

        store = await self._backend.documents()
        if document_id is not None:
            found = await self._visible(await store.get_document(document_id))
            return "document_id", _found_or_raise(found, f"document_id {document_id!r}")
        if uri is not None:
            return "uri", await self._by_uri(uri)
        if not (source and source_id):
            msg = (
                "source and source_id identify a document together and neither works alone: "
                "the same id in two connectors is two documents. Pass both."
            )
            raise ValueError(msg)
        # A derivation, not a search. `document_id` is defined as a digest over
        # `(workspace, source, source_id)`, so computing it is the lookup — and it carries the
        # workspace scope into the key rather than applying it afterwards, which is what makes
        # this path incapable of reaching another tenant's row even in principle.
        derived = document_id_of(self.workspace, source, source_id)
        found = await self._visible(await store.get_document(derived))
        return "source_id", _found_or_raise(found, f"{source!r} document {source_id!r}")

    async def _by_uri(self, uri: str) -> Document:
        """The one live document at ``uri``, or a refusal that names the alternatives."""
        store = await self._backend.documents()
        readers = await self._reader_set()
        # Narrowed to what the caller may read before anything is decided, counted or named: a
        # match the caller may not read is no match, so it neither suppresses the normalized
        # retry below nor appears in an ambiguity listing.
        candidates = await self._visible_all(await store.find_documents_by_uri(uri), readers)
        if not candidates:
            # Retried once against a conservatively normalized form rather than normalizing up
            # front, because the stored URI is the connector's own and an exact match is the
            # only one that is certainly right. Only the differences no URI can carry meaning
            # in are folded — never the path, where a Confluence page's title slug lives.
            normalized = _normalize_uri(uri)
            if normalized != uri:
                candidates = await self._visible_all(
                    await store.find_documents_by_uri(normalized), readers
                )
        if not candidates:
            msg = (
                f"no live document at {uri!r} in workspace {self.workspace!r}. A URI is "
                f"matched exactly: a page renamed since it was last synced is stored under the "
                f"URI it had then, so resolve it by source and source_id instead."
            )
            raise UnknownEntityError(msg)
        require_owned(self.workspace, candidates)
        if len(candidates) > 1:
            listed = ", ".join(
                f"{found.source!r}/{found.source_id!r} (document_id {found.id!r})"
                for found in candidates
            )
            msg = f"{uri!r} matches {len(candidates)} documents in this workspace: {listed}"
            raise AmbiguousHandleError(msg)
        return candidates[0]

    async def _retained_body(self, document: Document) -> _Body:
        """The bytes this installation holds for ``document``, or the reason it holds none.

        The two absences are reported as different strings on purpose. "Retention is off" is a
        setting somebody can change and re-sync; "the bytes were reclaimed" is the retention
        policy having done its job, and re-syncing is also the answer but the operator should
        not go looking for a misconfiguration first.
        """
        if document.original_ref is None and document.status_detail in _PURGED_DETAILS:
            return _Body(
                reason="released: this document was purged after its soft-delete grace period "
                "and its retained bytes were given back with it. Re-sync to fetch them again."
            )
        if document.original_ref is None:
            return _Body(
                reason="never retained: storage.retain_source_bytes was off when this "
                "document was last ingested. Set it true and re-sync to serve bytes."
            )
        blobs = await self._backend.retained()
        raw = await blobs.get(document.original_ref)
        if raw is None:
            return _Body(
                reason="retained and since reclaimed: the document still references its bytes "
                "and the blob store no longer holds them. Re-sync to fetch them again."
            )
        try:
            return _Body(text=raw.decode("utf-8"), encoding="utf-8", byte_count=len(raw))
        except UnicodeDecodeError:
            # A PDF or an image attachment. Encoded rather than refused, and labeled rather
            # than guessed at by the caller — `media_type` is a declaration and this is a
            # measurement, and an attachment mislabeled `text/plain` upstream would otherwise
            # arrive as mojibake that looks like content.
            return _Body(
                text=b64encode(raw).decode("ascii"), encoding="base64", byte_count=len(raw)
            )

    async def document_create(
        self,
        *,
        collection: str,
        slug: str,
        body: str,
        overwrite: bool = False,
    ) -> r.DocumentCreated:
        """Author one markdown document into the corpus, and return once it is searchable.

        **A file is written into the configured filesystem source's root and that path is then
        indexed.** Nothing stores a document any other way: the file remains the record, the
        connector remains how content enters, and manicule stays retrieval infrastructure over
        sources rather than acquiring a second notion of what a document is. What that buys is
        an exit — the corpus is a directory of markdown that git versions and any other tool can
        read — and it keeps data-ownership and migration obligations out of this project.

        **The caller supplies a slug, never a path.** ``<collection>/<slug>.md`` beneath the
        root is derived here, which is what makes traversal impossible by construction rather
        than by validation; :func:`_authored_path` then checks containment anyway, because a
        derivation and a check are two different kinds of confidence. A slug rather than a title
        because ``document_id`` is a digest of ``(workspace, source, source_id)`` and
        ``source_id`` is that path — so whatever this picks is the document's identity
        permanently, and a title is a thing people change.

        **It returns only once the document is published**, rather than queuing the file for a
        watcher to notice. An assistant that writes a memory and immediately searches for it has
        to find it; anything else makes the operation feel broken in exactly the situation it
        exists for. Embedding one small markdown file is not a reason to go asynchronous.

        **Front matter is the caller's.** Nothing here synthesizes ``name``, ``description`` or
        a type. The corpus has its own schema and its own conventions, and a retrieval system
        inventing metadata for someone else's documents is how two sources of truth start. What
        is checked is that what arrived is well formed enough to parse as intended.

        Args:
            collection: The collection to author into, by name — the handle a person and an
                assistant both have, where an id is a uuid nobody quotes. It must be one of
                ``authoring.collections``, and it is also the directory beneath the root that
                the file lands in. Under ``authoring.collections_from_directories`` it is any
                top-level directory beneath the root, and a name that is not one yet is
                created — directory, collection and the rule joining them — by this write.
            slug: The document's identity and its filename stem. A single path segment.
            body: Complete markdown, front matter included.
            overwrite: Replace the document already holding this slug. Off by default: the
                convention is to revise an existing fact rather than add a near-duplicate, so
                callers write to an existing slug deliberately — and also by accident. This is
                the whole of update; there is no patch or append, because the corpus is one
                self-contained fact per file rather than a log, and an append that never read
                the file cannot know where the front-matter fence ends.

        Returns:
            Where the file is, the identity it was indexed under, and whether the index has it.
            A write that could not be indexed keeps the file and reports ``indexed: false`` —
            and keeps a collection this call created for it, since the file is in its directory.

        Raises:
            ConfigError: Authoring is not configured, or the configured source is not a usable
                filesystem source.
            PolicyError: The collection is not one authoring may write into, or the slug is
                already taken and ``overwrite`` was not asked for. Under
                ``collections_from_directories``, also: the name is taken beneath the root by
                something that is not a directory, or in the workspace by a collection that is
                not that directory.
            UnknownEntityError: The collection is configured for authoring and does not exist
                in this workspace.
            ValueError: The slug is not a single safe path segment, or the body is empty or
                opens a front-matter fence it never closes. Under
                ``collections_from_directories``, also a collection name that is hidden or that
                the workspace would store spelled differently.
        """
        started = time.monotonic()
        authoring = self._authorable(collection)
        _require_segment(slug, "slug")
        with self._track_authoring("document_create", (collection, slug)):
            content = _authored_markdown(
                body, slug=slug, local_evidence=frozenset(authoring.local_evidence)
            )
            await self._require_readable_source(authoring.source)
            found = await self._listed_collection(authoring, collection)
            async with self._authoring_lock("document_create"):
                return await self._author(
                    authoring,
                    collection=collection,
                    slug=slug,
                    content=content,
                    found=found,
                    overwrite=overwrite,
                    started=started,
                )

    @contextlib.contextmanager
    def _track_authoring(self, operation: str, *targets: tuple[str, str]) -> Generator[None]:
        self._authoring_active.update(targets)
        for target in targets:
            self._mark_authoring_changed(target)
        try:
            with self._authoring_timings.operation(operation):
                yield
        finally:
            for target in targets:
                self._mark_authoring_changed(target)
                self._authoring_active[target] -= 1
                if not self._authoring_active[target]:
                    del self._authoring_active[target]

    @contextlib.asynccontextmanager
    async def _authoring_lock(self, operation: str) -> AsyncGenerator[None]:
        with timed_write_stage("authoring_mutex", blocker=lambda: self._authoring_holder):
            await self._authoring.acquire()
        self._authoring_holder = operation
        try:
            yield
        finally:
            self._authoring_holder = None
            self._authoring.release()

    def authoring_admission(self) -> r.AuthoringAdmission:
        """Read this process's timings without acquiring any admission slot."""
        return r.AuthoringAdmission(timings=self._authoring_timings.snapshot())

    def _mark_authoring_changed(self, target: tuple[str, str]) -> None:
        for observer in self._authoring_observers.get(target, ()):
            observer.set()

    @contextlib.contextmanager
    def _observe_authoring(self, target: tuple[str, str]) -> Generator[asyncio.Event]:
        """Mark a probe if this slug's file/index pair may move while it reads."""
        observer = asyncio.Event()
        observers = self._authoring_observers.setdefault(target, set())
        observers.add(observer)
        if self._authoring_active[target]:
            observer.set()
        try:
            yield observer
        finally:
            observers.remove(observer)
            if not observers:
                del self._authoring_observers[target]

    async def document_authoring_status(
        self, *, collection: str, slug: str, expected_body: str | None = None
    ) -> r.DocumentAuthoringStatus:
        """Check an authorable slug after a lost response, without waiting for its write."""
        authoring = self._authorable(collection)
        _require_segment(slug, "slug")
        with self._observe_authoring((collection, slug)) as changed:
            return await self._inspect_authoring(
                authoring,
                collection=collection,
                slug=slug,
                expected_body=expected_body,
                changed=changed,
            )

    async def _inspect_authoring(
        self,
        authoring: AuthoringSettings,
        *,
        collection: str,
        slug: str,
        expected_body: str | None,
        changed: asyncio.Event,
    ) -> r.DocumentAuthoringStatus:
        await self._require_readable_source(authoring.source)
        connector = await self._filesystem_source(authoring.source, require_profiles=False)
        target = await self._existing_authored_target(connector, authoring, collection, slug)
        documents = await self._backend.documents()
        organization = await self._backend.organization()
        found = await organization.find_collection(collection)
        digest, declared = await asyncio.to_thread(_authored_file_state, target)
        indexed_current_file = index_present = index_path_unverified = member = False
        for source_id in dict.fromkeys((str(target), declared) if declared else (str(target),)):
            identifier = document_id_of(self.workspace, authoring.source, source_id)
            stored = await documents.get_document(identifier)
            if stored is None:
                continue
            require_owns(self.workspace, stored)
            matches_path = _matches_authored_path(stored, target, connector.root)
            if matches_path is False:
                continue
            stored = await self._visible(stored)
            if stored is None:
                digest = None
                indexed_current_file = index_present = index_path_unverified = member = False
                break
            if matches_path is None:
                index_path_unverified = True
                continue
            index_present = True
            indexed_current_file |= (
                digest is not None
                and stored.status is DocumentStatus.INDEXED
                and stored.content_hash == digest
            )
            if found is not None:
                member |= any(
                    group.id == found.id for group in await organization.collections_for(identifier)
                )
        matches = None
        if expected_body is not None:
            content = _authored_markdown(
                expected_body, slug=slug, local_evidence=frozenset(authoring.local_evidence)
            )
            matches = digest == content_hash(content)
        return r.DocumentAuthoringStatus(
            in_progress=changed.is_set(),
            file_present=digest is not None,
            matches_expected_body=matches,
            index_present=index_present,
            index_path_unverified=index_path_unverified,
            indexed_current_file=indexed_current_file,
            member=member,
        )

    def _authorable(self, collection: str) -> AuthoringSettings:
        """The authoring settings, once ``collection`` is one authoring may touch.

        The checks every authoring operation — create, remove, move — makes before it reads or
        writes anything, so the three cannot disagree about which names are in scope.

        Raises:
            ConfigError: Authoring is not configured.
            PolicyError: A configured list does not name the collection.
            ValueError: The name is not one path segment, or — under directory mode — is hidden
                or would be stored spelled differently.
        """
        authoring = self.settings.authoring
        if not authoring.configured:
            msg = (
                "document authoring is not configured. Set `authoring.source` to a configured "
                "filesystem connector instance and `authoring.collections` to the collections "
                "it may write into, or `authoring.collections_from_directories` to let every "
                "directory beneath its root be one; until both halves are set there is no root "
                "to write beneath and no scope to write within, so the operation refuses rather "
                "than choosing one."
            )
            raise ConfigError(msg)
        from_directories = authoring.collections_from_directories
        if not from_directories and collection not in authoring.collections:
            permitted = ", ".join(repr(name) for name in authoring.collections)
            # Refused against the *configured* list rather than against the workspace's
            # collections, and the difference is the point: adding a collection to manicule must
            # not widen what may be written into it.
            msg = (
                f"collection {collection!r} is not one this installation authors into. "
                f"`authoring.collections` names {permitted}. Authoring is scoped to a configured "
                f"set so that creating a collection is not also the act of granting write access "
                f"to it."
            )
            raise PolicyError(msg)
        # The collection name is a directory beneath the root as well as a scope, so it is held
        # to the same rule as a slug. Operator-supplied in list mode, which makes this unlikely
        # rather than impossible — and "unlikely" is not what a path check is for.
        _require_segment(collection, "collection name")
        if from_directories:
            _require_directory_collection_name(collection)
        return authoring

    async def _listed_collection(
        self, authoring: AuthoringSettings, collection: str
    ) -> Collection | None:
        """The configured-list collection to author into; ``None`` under directory mode.

        Raises:
            UnknownEntityError: The list names a collection this workspace does not have.
        """
        if authoring.collections_from_directories:
            return None
        store = await self._backend.organization()
        found = await store.find_collection(collection)
        if found is None:
            msg = (
                f"no collection {collection!r} in workspace {self.workspace!r}, though "
                f"`authoring.collections` names it. Create it — `manicule collection create "
                f"{collection}` — or correct the setting. The document is not written: a file "
                f"on disk that no collection holds is exactly the unscoped pile taking a "
                f"collection on this operation exists to prevent."
            )
            raise UnknownEntityError(msg)
        return found

    async def _author(
        self,
        authoring: AuthoringSettings,
        *,
        collection: str,
        slug: str,
        content: str,
        found: Collection | None,
        overwrite: bool,
        started: float,
    ) -> r.DocumentCreated:
        """The part of :meth:`document_create` that must not interleave with another call.

        Split out so the lock wraps the check-write-index sequence and nothing else: the
        validation above it refuses bad arguments without waiting behind somebody else's embed.
        What the index step waits for inside the lock is the runtime's business, not this
        method's: it publishes under the authoring source's lease and queues behind that
        source's other runs and required exclusive work (``docs/memory-authoring.md`` §4.4).

        ``found`` is ``None`` only under ``collections_from_directories``, where the collection
        is resolved here — and created here when it does not exist, **after** every check that
        could refuse and immediately before the write, so a refusal never leaves a collection
        behind and a write that fails takes back the collection it would have gone into.
        """
        connector = await self._filesystem_source(authoring.source, require_profiles=False)
        _require_within_ceiling(content, connector, authoring.source)
        directory_existed = True
        if found is None:
            directory_existed = await asyncio.to_thread(
                _directory_collection_state, connector, collection
            )
            found = await self._directory_collection(
                connector, collection, directory_existed=directory_existed
            )
        # Through a thread because resolution is a syscall per segment, and **resolved** because
        # the identity below has to be the one ingestion will record: `index_path` resolves the
        # path it is given, so a target that differed by a symlinked segment would be written
        # under one id and reported under another.
        target = await asyncio.to_thread(
            _authored_path, connector, collection=collection, slug=slug
        )
        # After the path is derived rather than before, because `exclude` is matched against a
        # path and a collection name is not one: a pattern may name an ancestor of this
        # document without naming the collection directory itself.
        _require_not_excluded(target, connector, authoring.source)
        identifier = document_id_of(self.workspace, authoring.source, str(target))
        conflict = await self._authored_conflict(target, identifier)
        if conflict is not None and not overwrite:
            raise PolicyError(conflict)

        created: str | None = None
        if found is None:
            found, created = await self._create_directory_collection(connector, collection)
        try:
            await _finish_authored_file_mutation(
                asyncio.to_thread(_write_authored, target, content, replace=overwrite)
            )
        except FileExistsError as exc:
            # Nothing is taken back here: the file that won the race is a document in this
            # directory, so the collection this call made for it is the one it belongs in.
            #
            # The exclusive create lost a race this process could not see: another process wrote
            # the slug between the conflict check and here. Reported as the same refusal the
            # check would have given, because it is the same fact arriving a moment later.
            msg = (
                f"{target} was created by something else while this write was being prepared. "
                f"Read it and write the revised fact back with overwrite, rather than replacing "
                f"content that arrived after the check."
            )
            raise PolicyError(msg) from exc
        except (OSError, asyncio.CancelledError) as exc:
            failure = exc.__cause__ if isinstance(exc, asyncio.CancelledError) else exc
            if isinstance(failure, OSError) and not isinstance(failure, FileExistsError):
                await self._take_back(created, target.parent, directory_existed=directory_existed)
            raise

        # **Everything after the write is inside this.** The file exists from here on, so the
        # contract is that a caller is told where it is whatever happens next — and `run_op`
        # can only retain a payload for a result that is *returned*. An exception escaping
        # instead produces a failure envelope with `data: null`, which loses the one thing the
        # caller cannot reconstruct. Indexing, the read-back, the membership write and the chunk
        # count can each raise a storage error, so all four are in here rather than the one that
        # looked most likely to.
        indexed, member, detail, chunks = False, False, "", 0
        try:
            # Read back the published revision without the corpus-wide placement counts an
            # explicit index command attaches to its report.
            with timed_write_stage("index_publication"):
                ingestion = await self._backend.ingestion()
                report = await ingestion.index_authored_path(target, name=authoring.source)
                documents = await self._backend.documents()
                digest = content_hash(content)
                stored = await self._authored_index_entry(
                    documents,
                    target,
                    connector.root,
                    authoring.source,
                    identifier=identifier,
                    digest=digest,
                )
                indexed = (
                    stored is not None
                    and stored.status is DocumentStatus.INDEXED
                    and stored.content_hash == digest
                )
                if not indexed:
                    stale = stored is not None and stored.status is DocumentStatus.INDEXED
                    detail = (
                        "the index still has an earlier revision of this file"
                        if stale and not report.error
                        else _not_indexed(report.error, stored)
                    )
                if indexed and stored is not None:
                    require_owns(self.workspace, stored)
                    identifier = stored.id
                    chunks = len(await documents.document_chunks(identifier))
                    await self.collection_add(found.id, [identifier])
                    member = True
        except (ManiculeError, ValueError, OSError, SQLAlchemyError) as exc:
            # The same three types `run_op` treats as outcomes rather than defects, plus the one
            # the store raises. A defect still propagates: this is not a bare `except`, and a bug
            # in manicule dressed as a tidy result is a bug nobody fixes.
            detail = _kept(target, indexed, member, collection, exc)
            member = False if not indexed else member
        return r.DocumentCreated(
            document_id=identifier,
            path=str(target),
            slug=slug,
            collection=collection,
            collection_id=found.id,
            source=authoring.source,
            indexed=indexed,
            member=member,
            overwritten=conflict is not None,
            collection_created=created is not None,
            chunks=chunks,
            detail=detail,
            elapsed_ms=_millis(started),
        )

    async def _authored_index_entry(
        self,
        documents: DocumentSurface,
        target: Path,
        root: Path,
        source: str,
        *,
        identifier: str,
        digest: str,
    ) -> Document | None:
        stored = await documents.get_document(identifier)
        if stored is not None and stored.content_hash == digest:
            return stored
        declared = await asyncio.to_thread(_declared_identity, target)
        if declared:
            alternate = await documents.get_document(
                document_id_of(self.workspace, source, declared)
            )
            if alternate is not None and _matches_authored_path(alternate, target, root):
                return alternate
        return stored

    async def _directory_collection(
        self, connector: FilesystemConnector, name: str, *, directory_existed: bool
    ) -> Collection | None:
        """The collection directory mode writes ``name`` into, or ``None`` when it is to be made.

        **An existing collection is accepted only if it already is the directory**: its
        directory exists beneath the root, or its rule selects that directory. Anything else is
        a collection somebody made for another purpose — a Confluence space, a hand-curated
        list — and directory mode creates collections; it does not take over one that is
        something else. Accepting it on its name alone would make this "write into any
        collection the workspace holds", which is the widening the configured list exists to
        prevent.

        Raises:
            PolicyError: A collection of that name exists and is not that directory.
        """
        store = await self._backend.organization()
        found = await store.find_collection(name)
        if found is None:
            return None
        directory = connector.root / name
        if directory_existed or _rule_selects(found, directory, self.settings.authoring.source):
            return found
        msg = (
            f"collection {name!r} already exists in workspace {self.workspace!r} and is not the "
            f"directory {directory}: that directory does not exist and the collection's rule "
            f"does not select it. `authoring.collections_from_directories` creates collections "
            f"for directories; it does not take over a collection made for something else. "
            f"Author into another name, or make this collection the directory with "
            f"`manicule collection rule set {shlex.quote(found.id)} --uri-prefix "
            f"{shlex.quote(str(directory))}`."
        )
        raise PolicyError(msg)

    async def _create_directory_collection(
        self, connector: FilesystemConnector, name: str
    ) -> tuple[Collection, str | None]:
        """Create the collection for a directory, and its rule with it, in one store write.

        One write, so there is never a moment when the collection exists without the rule that
        makes it the directory — the half-made state ``doctor`` would otherwise have to report.
        Returns the collection and its id when this call made it, or ``None`` in second place
        when another writer made it first; that one is then held to the same test as any
        existing collection.
        """
        directory = connector.root / name
        rule = CollectionRule(uri_prefixes=frozenset({directory_prefix(str(directory))}))
        store = await self._backend.organization()
        try:
            made = await store.create_collection(name, rule=rule)
        except NameInUseError:
            # Another process created it between the lookup and here. Not this call's to make,
            # so it is not this call's to take back if the write fails.
            existing = await self._directory_collection(
                connector, name, directory_existed=await asyncio.to_thread(directory.is_dir)
            )
            if existing is None:  # deleted again in between; nothing sensible left to do
                raise
            return existing, None
        # The audit write comes after the commit and can fail on its own. The id is held from
        # the create itself rather than looked up by name — another writer may own the name by
        # then — so the collection this call made is the one taken back.
        try:
            await self._audit(
                "collection.created", details={"collection_id": made.id, "name": made.name}
            )
        except BaseException:
            await self._take_back(made.id, directory, directory_existed=True)
            raise
        return made, made.id

    async def _take_back(
        self, created: str | None, directory: Path, *, directory_existed: bool
    ) -> None:
        """Undo what a directory-mode write made for a document that was never written.

        The collection this call created, and the directory if the write made it and left it
        empty. Best effort: the write's own failure is what the caller needs to see, so a
        failure here is logged rather than raised over it.
        """
        if created is not None:
            try:
                await self.collection_delete(created)
            except (ManiculeError, SQLAlchemyError) as exc:
                _log.warning(
                    "could not remove collection %s after a failed write: %s", created, exc
                )
        if not directory_existed:
            with contextlib.suppress(OSError):
                await asyncio.to_thread(directory.rmdir)

    async def _authored_conflict(self, target: Path, document_id: str) -> str | None:
        """Why writing to this path would replace something, or ``None`` when it would not.

        Two questions rather than one, because they can disagree and the answer has to cover
        both. A stored document says the slug is taken and names what holds it, which is what a
        caller needs in order to read the existing fact and revise it. A file on disk with no
        stored document says the slug is taken too — a write that failed to index, a file
        committed by hand, a corpus not yet synced — and silently overwriting it because the
        index had not noticed it yet would lose content manicule never saw.
        """
        store = await self._backend.documents()
        stored = await store.get_document(document_id)
        if stored is not None:
            return (
                f"document {stored.id} already holds slug {target.stem!r} at {target}. Read it "
                f"first and write the revised fact back with overwrite, rather than adding a "
                f"near-duplicate: the corpus convention is one self-contained fact per file."
            )
        if await asyncio.to_thread(target.exists):
            return (
                f"{target} already exists and is not indexed in workspace {self.workspace!r}. "
                f"It may be a write that did not reach the index, or a file another tool put "
                f"there. Pass overwrite to replace it, having read it."
            )
        return None

    async def document_remove(self, *, collection: str, slug: str) -> r.DocumentRemoved:
        """Remove an authored document: its file beneath the authoring root, and its index entry.

        **The inverse of :meth:`document_create`, held to the same bounds.** It is addressed the
        same way — a collection authoring may touch and a slug, never a path or an id — so it
        reaches nothing ``document_create`` could not have written. That is the difference from
        :meth:`document_delete`, which takes any document's id and removes only the index entry:
        for an authored document that is undone by the next sync, which finds the file and
        indexes it again.

        The file goes first and the index entry second, the order a sync would observe: a file
        that has left its source is soft-deleted from the index by reconciliation, and this does
        the same thing now rather than at the next pass. Soft, so the entry sits in the trash for
        the configured grace period like any other document that left its source; the file
        itself is recovered the way the corpus is versioned, not through manicule.

        Raises:
            ConfigError: Authoring is not configured, or its source is not a usable filesystem
                source.
            PolicyError: The collection is not one authoring may touch.
            UnknownEntityError: Neither a file nor a live document holds that slug.
            ValueError: The collection or slug is not a single safe path segment.
        """
        authoring = self._authorable(collection)
        _require_segment(slug, "slug")
        with self._track_authoring("document_remove", (collection, slug)):
            await self._require_readable_source(authoring.source)
            async with self._authoring_lock("document_remove"):
                return await self._unauthor(authoring, collection=collection, slug=slug)

    async def _unauthor(
        self, authoring: AuthoringSettings, *, collection: str, slug: str
    ) -> r.DocumentRemoved:
        """The part of :meth:`document_remove` that runs under the authoring lock."""
        connector = await self._filesystem_source(authoring.source, require_profiles=False)
        ingestion = await self._backend.ingestion()
        async with ingestion.authoring_lease(authoring.source):
            return await self._unauthor_leased(
                connector, authoring, collection=collection, slug=slug
            )

    async def _unauthor_leased(
        self,
        connector: FilesystemConnector,
        authoring: AuthoringSettings,
        *,
        collection: str,
        slug: str,
    ) -> r.DocumentRemoved:
        target = await self._existing_authored_target(connector, authoring, collection, slug)
        identifier = document_id_of(self.workspace, authoring.source, str(target))
        store = await self._backend.documents()
        # Every identity ingestion may have stored this file under: the path, and — for a file
        # whose sidecar manifest declares one — the declared identity. Ingestion falls back to
        # the path when two files declare the same identity, so both are asked rather than
        # predicting which one won.
        candidates = [identifier]
        declared = await asyncio.to_thread(_declared_identity, target)
        if declared:
            candidates.append(document_id_of(self.workspace, authoring.source, declared))
        live: list[str] = []
        unverified = False
        for candidate in dict.fromkeys(candidates):
            stored = await self._visible(await store.get_document(candidate))
            if stored is None:
                continue
            require_owns(self.workspace, stored)
            matches_path = _matches_authored_path(stored, target, connector.root)
            if matches_path:
                live.append(stored.id)
            unverified |= matches_path is None
        if unverified and not live:
            raise PolicyError(
                "the index cannot verify this slug's local snapshot path. "
                "Sync the configured filesystem source before retrying the removal."
            )
        on_disk = await asyncio.to_thread(target.is_file)
        if not live and not on_disk:
            msg = (
                f"no authored document {slug!r} in collection {collection!r}: neither {target} "
                f"nor a live document indexed from it exists in workspace {self.workspace!r}"
            )
            raise UnknownEntityError(msg)
        if on_disk:
            try:
                await _finish_authored_file_mutation(asyncio.to_thread(target.unlink))
            except FileNotFoundError:
                on_disk = False
        with timed_write_stage("index_publication"):
            for document in live:
                await store.soft_delete_document(document)
        return r.DocumentRemoved(
            document_id=live[0] if live else identifier,
            path=str(target),
            slug=slug,
            collection=collection,
            source=authoring.source,
            file_removed=on_disk,
            index_removed=bool(live),
        )

    async def _existing_authored_target(
        self,
        connector: FilesystemConnector,
        authoring: AuthoringSettings,
        collection: str,
        slug: str,
    ) -> Path:
        """The path an existing authored document is at, held to creation's checks.

        Removing and moving read and delete a file, so they get every non-mutating check
        :meth:`document_create` makes before it writes one: under directory mode the name must be
        a real directory (not a link, a file or a case variant), and in either mode the path must
        be one the source walks. Without them a link inside the root would let a remove reach a
        directory ``exclude`` keeps out, which creation would have refused.

        Raises:
            PolicyError: The name is not a usable directory, or the path is excluded.
            ConfigError: The path resolves outside the root.
        """
        if authoring.collections_from_directories:
            await asyncio.to_thread(_directory_collection_state, connector, collection)
        target = await asyncio.to_thread(
            _authored_path, connector, collection=collection, slug=slug
        )
        _require_not_excluded(target, connector, authoring.source)
        return target

    async def document_move(
        self, *, slug: str, from_collection: str, to_collection: str
    ) -> r.DocumentMoved:
        """Move an authored document to another collection: its file, then its index entry.

        The document is written into ``to_collection`` exactly as it is on disk — the bytes, not
        a re-rendering — through the same path :meth:`document_create` takes, and only once that
        write has happened is the original removed through :meth:`document_remove`'s. A refusal
        at the destination (the slug is taken there, the name cannot be a collection) therefore
        leaves the original untouched, and nothing is ever in neither place.

        **The document's id changes.** Identity is ``(workspace, source, path)`` and the path
        is what moved, so a citation or a link that named the old id names a removed document.
        A ``[[slug]]`` wikilink still resolves, because the slug is unchanged.

        Under ``collections_from_directories`` the destination is created if it is not a
        collection yet, as for :meth:`document_create`.

        Raises:
            ConfigError: Authoring is not configured, or its source is not a usable filesystem
                source.
            PolicyError: Either collection is not one authoring may touch, or the slug is
                already taken in the destination.
            UnknownEntityError: No file holds that slug in ``from_collection``.
            ValueError: A name is not a single safe path segment, or the two collections are
                the same.
        """
        started = time.monotonic()
        authoring = self._authorable(from_collection)
        self._authorable(to_collection)
        _require_segment(slug, "slug")
        if from_collection == to_collection:
            msg = (
                f"{slug!r} is already in collection {from_collection!r}; there is nowhere to "
                f"move it"
            )
            raise ValueError(msg)
        with self._track_authoring("document_move", (from_collection, slug), (to_collection, slug)):
            await self._require_readable_source(authoring.source)
            found = await self._listed_collection(authoring, to_collection)
            async with self._authoring_lock("document_move"):
                connector = await self._filesystem_source(authoring.source, require_profiles=False)
                origin = await self._existing_authored_target(
                    connector, authoring, from_collection, slug
                )
                try:
                    # `newline=""` so line endings arrive as they are on disk; `_write_authored`
                    # translates none on the way out, so a CRLF file stays one.
                    content = await asyncio.to_thread(
                        origin.read_text, encoding="utf-8", newline=""
                    )
                except FileNotFoundError as exc:
                    msg = (
                        f"no authored document {slug!r} in collection {from_collection!r}: "
                        f"{origin} does not exist"
                    )
                    raise UnknownEntityError(msg) from exc
                moved = await self._author(
                    authoring,
                    collection=to_collection,
                    slug=slug,
                    content=content,
                    found=found,
                    overwrite=False,
                    started=started,
                )
                try:
                    removed = await self._unauthor(authoring, collection=from_collection, slug=slug)
                except (ManiculeError, OSError, SQLAlchemyError) as exc:
                    # The destination is written and is the record now, so the caller is told where
                    # it is — and that the original is still there — rather than handed an error
                    # with no payload and a corpus holding the fact twice.
                    return r.DocumentMoved(
                        moved=moved,
                        removed=None,
                        detail=f"{moved.path} was written and {origin} could not be removed "
                        f"({type(exc).__name__}: {exc}). Both hold the document now; remove the "
                        f"original with document_remove({from_collection!r}, {slug!r}).",
                    )
                # Keep the same-slug mutex until the forced publication has finished.
                if moved.indexed:
                    with timed_write_stage("index_publication"):
                        await self._reclaim(Path(moved.path), authoring.source)
            return r.DocumentMoved(moved=moved, removed=removed)

    async def _reclaim(self, path: Path, source: str) -> None:
        """Re-run ingest over a moved document once its original is retired.

        The destination was indexed while the original was still live, and a stage that resolves
        a slug to one document — the wikilink middleware — keeps a live incumbent rather than
        letting a newcomer take its slug. Run again now, the incumbent is gone, so the slug
        resolves to the destination and the inbound links that stage repairs are written to it.
        Best effort: the move is complete without it, so a failure is logged, not raised.
        """
        try:
            await (await self._backend.ingestion()).index_authored_path(
                path, name=source, force=True
            )
        except (ManiculeError, ValueError, OSError, SQLAlchemyError) as exc:
            _log.warning("could not re-index %s after moving it: %s", path, exc)

    async def document_delete(self, document_id: str, *, hard: bool = False) -> r.DocumentDeleted:
        """Remove a document, into the trash by default.

        Raises:
            UnknownEntityError: No live document with that id in this workspace.
        """
        store = await self._backend.documents()
        document = await self._visible(await store.get_document(document_id))
        if document is None:
            msg = f"no live document {document_id!r} in workspace {self.workspace!r}"
            raise UnknownEntityError(msg)
        require_owns(self.workspace, document)
        if hard:
            await store.delete_document(document_id)
        else:
            await store.soft_delete_document(document_id)
        return r.DocumentDeleted(
            document_id=document_id, deleted=True, mode="hard" if hard else "soft"
        )

    async def document_delete_source(self, source: str) -> r.SourceDocumentsDeleted:
        """Hard-delete every document this workspace holds from one source, in any state.

        The remedy for an installation refusing to serve unauthenticated while it holds the
        documents of a mail source: live, trashed and purged rows are all removed, with no
        restore. It does not look the connector up, because the connector may already be gone
        from configuration, which is the case this exists for. The count is this workspace's.

        Raises:
            ValueError: The source is empty or blank.
        """
        if not source.strip():
            msg = "a source name is required, and it was empty"
            raise ValueError(msg)
        store = await self._backend.documents()
        deleted = await store.delete_source_documents(source)
        return r.SourceDocumentsDeleted(source=source, deleted=deleted)

    async def document_reindex(self, document_id: str) -> r.DocumentReindexed:
        """Re-parse one document from its retained bytes. Touches no network."""
        store = await self._backend.documents()
        document = await self._visible(await store.get_document(document_id))
        if document is None:
            msg = f"no live document {document_id!r} in workspace {self.workspace!r}"
            raise UnknownEntityError(msg)
        require_owns(self.workspace, document)
        ingestion = await self._backend.ingestion()
        report = await ingestion.reindex(document_id)
        detail = "; ".join([*report.unrepairable, *report.failures, *report.superseded])
        # **``superseded`` is read first, and both halves of that matter.** Ahead of
        # ``unchanged``, because a refused re-parse is not an unchanged one: nothing was
        # compared and the commit was declined, and ``unchanged`` with an empty detail is the
        # one answer that tells an operator to stop looking. Ahead of ``failed``, because
        # nothing failed — the corpus holds newer text than this run was working from, which is
        # the outcome anybody would have wanted.
        if report.superseded:
            status = "superseded"
        elif report.documents:
            status = "reindexed"
        elif detail:
            status = "failed"
        else:
            status = "unchanged"
        return r.DocumentReindexed(
            document_id=document_id, status=status, chunks=report.chunks, detail=detail
        )

    async def reembed_plan(self) -> r.ReembedPlanReport:
        """Price the exact configured embedder migration without embedding or source access."""
        ingestion = await self._backend.ingestion()
        plan, target_identity, target_dimension = await ingestion.reembed_plan()
        return r.ReembedPlanReport(
            documents=plan.documents,
            chunks=plan.chunks,
            input_bytes=plan.input_bytes,
            estimated_seconds=plan.estimated_seconds,
            peak_memory_bytes=plan.peak_memory_bytes,
            temporary_disk_bytes=plan.temporary_disk_bytes,
            unrepairable_documents=plan.unrepairable_documents,
            target_identity=target_identity,
            target_dimension=target_dimension,
            lifecycle=r.LifecycleProgress(
                phase="complete",
                outcome="complete",
                dry_run=True,
                enumerated_items=plan.chunks,
                failed_items=plan.unrepairable_documents,
                derived_generation_identity=target_identity,
                can_continue_offline=True,
                estimated_remaining_items=plan.chunks,
                estimated_remaining_seconds=plan.estimated_seconds,
            ),
        )

    async def reembed_start(self, run_id: str) -> r.ReembedRunReport:
        """Create a durable plan and return its recovery id before embedding begins."""
        ingestion = await self._backend.ingestion()
        run = await ingestion.reembed_start(run_id, secrets.token_urlsafe(24))
        return _reembed_run_report(run)

    async def reembed_resume(self, run_id: str) -> r.ReembedRunReport:
        """Resume one durable migration after a process exit or transient refusal."""
        ingestion = await self._backend.ingestion()
        return _reembed_run_report(
            await ingestion.reembed_resume(run_id, secrets.token_urlsafe(24))
        )

    async def reembed_status(self, run_id: str) -> r.ReembedRunReport:
        """Read aggregate durable progress without exposing snapshot or source identities."""
        ingestion = await self._backend.ingestion()
        run = await ingestion.reembed_status(run_id)
        if run is None:
            raise UnknownEntityError("no durable re-embedding run has that id")
        return _reembed_run_report(run)

    async def reembed_abandon(self, run_id: str) -> r.ReembedRunReport:
        """Mark one unfinished run failed so its unpublished generation can be cleaned."""
        ingestion = await self._backend.ingestion()
        return _reembed_run_report(
            await ingestion.reembed_abandon(run_id, secrets.token_urlsafe(24))
        )

    async def reembed_cleanup(self, run_id: str) -> r.ReembedCleanupReport:
        """Remove only terminal, non-live shadow storage for one durable run."""
        ingestion = await self._backend.ingestion()
        return r.ReembedCleanupReport(
            run_id=run_id,
            removed=await ingestion.reembed_cleanup(run_id),
        )

    async def reembed_recover_pending(self) -> ReembedRecovery:
        """Internal serving-process restart recovery; each run remains inspectable normally."""
        ingestion = await self._backend.ingestion()
        return await ingestion.reembed_recover_pending()

    async def migrate_legacy_snapshots(self) -> LegacySnapshotMigration:
        """Internal serving-process background pass: give pre-snapshot originals an owner.

        Resumable and safe to call repeatedly; the scheduler retries it while another process
        holds a connector's lease. Its progress is what ``doctor``'s
        ``legacy-snapshot-migration`` check reports.
        """
        ingestion = await self._backend.ingestion()
        return await ingestion.migrate_legacy_snapshots()

    async def document_reindex_stale(
        self, *, batch: int = DEFAULT_SWEEP_BATCH, dry_run: bool = False
    ) -> r.StaleReparseReport:
        """Re-parse every document a parser upgrade left behind. Touches no network.

        The corpus-wide end of :meth:`document_reindex`. A parser's fingerprint records the
        version that produced a document's text, so bumping one makes every document it read
        stale at once — and until this ran, closing that window meant waiting for each document
        to come round again on a connector sync, with every anchor stored under the old version
        being resolved by the new one in the meantime.

        Nothing here is fetched. Every byte comes out of the blob store, and a document whose
        bytes were never retained is named with the reason rather than failing the sweep.

        Args:
            batch: Documents per page of the selection.
            dry_run: Report the selection and write nothing at all.
        """
        ingestion = await self._backend.ingestion()
        sweep = await ingestion.reparse_stale(batch=batch, dry_run=dry_run)
        return r.StaleReparseReport(
            dry_run=sweep.dry_run,
            selected=sweep.selected,
            reparsed=sweep.reparsed,
            unchanged=sweep.unchanged,
            changed=sweep.changed,
            chunks_new=sweep.chunks_new,
            chunks_kept=sweep.chunks_kept,
            embedding=_embedding_cost(sweep.embedding),
            unrepairable=sweep.unrepairable,
            failed=sweep.failed,
            unrepairable_documents=tuple(sweep.unrepairable_documents),
            failures=tuple(sweep.failures),
            superseded=sweep.superseded,
            superseded_documents=tuple(sweep.superseded_documents),
        )

    async def document_reembed(
        self, *, batch: int = DEFAULT_SWEEP_BATCH, dry_run: bool = False
    ) -> r.ReembedSweepReport:
        """Embed every indexed document again, reusing no stored vector. Touches no network.

        **The repair for a model that moved without its fingerprint moving** — a served
        embedder whose runtime was upgraded under the same weights, most plainly. Every
        identity the index checks still agrees, so nothing selects a document as stale, and
        every other path that rebuilds vectors reuses the ones already stored. This reuses
        none, which is the whole of its reason to exist.

        Each document is re-parsed from its retained bytes and committed the way a sync
        commits it, so this runs on any vector store and search answers throughout. The
        embedder's cache is per process and the command line starts a new one, so no vector
        computed before the drift can be served from it. It does not change the embedding
        space: a model with a different fingerprint is refused by the pipeline, and moving an
        index between spaces is ``manicule reembed`` where the store has named generations, or
        a derived reset and a re-sync where it has not.

        Args:
            batch: Documents per page of the selection.
            dry_run: Report the documents and chunks a run would re-embed, and write nothing.
        """
        ingestion = await self._backend.ingestion()
        sweep = await ingestion.reembed_all(batch=batch, dry_run=dry_run)
        return r.ReembedSweepReport(
            dry_run=sweep.dry_run,
            selected=sweep.selected,
            reembedded=sweep.reembedded,
            chunks=sweep.chunks,
            embedding=_embedding_cost(sweep.embedding),
            unrepairable=sweep.unrepairable,
            failed=sweep.failed,
            unrepairable_documents=tuple(sweep.unrepairable_documents),
            failures=tuple(sweep.failures),
            superseded=sweep.superseded,
            superseded_documents=tuple(sweep.superseded_documents),
        )

    async def document_rescan_relations(
        self, *, batch: int = DEFAULT_SWEEP_BATCH, dry_run: bool = False
    ) -> r.StaleRelationReport:
        """Bring every document's chunk relations on to the configured extractor's rules.

        **The repair installing a relation middleware needs, and the one no other verb
        performs.** Extraction runs at ingest, after chunking; a re-sync of unchanged bytes skips
        before it; and no other fingerprint moves when an extraction rule does. So configuring
        the middleware reaches nothing already stored — which for a corpus whose graph is the
        point would leave that graph empty until every document happened to change.

        Nothing here parses, fetches or embeds. It reads stored chunks and writes rows, exactly
        as the glossary repair does, which is why it is its own verb rather than a wider
        ``--stale`` sweep that would charge a re-parse and a re-embed for a change to a link
        rule.

        Args:
            batch: Documents per page of the selection.
            dry_run: Report the selection and write nothing at all.

        Raises:
            PolicyError: No configured middleware derives relations, so there is no extractor
                for the corpus to be current with.
        """
        ingestion = await self._backend.ingestion()
        sweep = await ingestion.rescan_stale_relations(batch=batch, dry_run=dry_run)
        return r.StaleRelationReport(
            dry_run=sweep.dry_run,
            selected=sweep.selected,
            rescanned=sweep.rescanned,
            failed=sweep.failed,
            failures=tuple(sweep.failures),
            unrepairable=sweep.unrepairable,
            unrepairable_documents=tuple(sweep.unrepairable_documents),
        )

    async def document_redetect_glossary(
        self, *, batch: int = DEFAULT_SWEEP_BATCH, dry_run: bool = False
    ) -> r.StaleGlossaryReport:
        """Bring every document's glossary on to the installed detector's rules.

        **The repair a detector change needs, and the one no other verb performs.** Detection
        runs at ingest, after parsing; a re-sync of unchanged bytes skips before it; and
        ``parse_fp`` does not move when a detection rule does. So a corpus indexed before a
        detector fix keeps the entries the old rules produced, reports current parser, chunker
        and embedder fingerprints, and is right about all three.

        Nothing here parses, fetches or embeds. It reads stored chunk text and writes rows, so
        the cost is a pass over the corpus's text and no GPU time at all — which is why it is
        its own command rather than a wider ``--stale`` sweep that would charge a re-parse and a
        re-embed for a change to a regular expression.

        Args:
            batch: Documents per page of the selection.
            dry_run: Report the selection and write nothing at all.

        Raises:
            PolicyError: ``rag.glossary.detect_on_ingest`` is off, so there is no detector for
                the corpus to be current with.
        """
        ingestion = await self._backend.ingestion()
        sweep = await ingestion.redetect_stale_glossary(batch=batch, dry_run=dry_run)
        return r.StaleGlossaryReport(
            dry_run=sweep.dry_run,
            selected=sweep.selected,
            redetected=sweep.redetected,
            unchanged=sweep.unchanged,
            changed=sweep.changed,
            entries_before=sweep.entries_before,
            entries_after=sweep.entries_after,
            failed=sweep.failed,
            failures=tuple(sweep.failures),
            unrepairable=sweep.unrepairable,
            unrepairable_documents=tuple(sweep.unrepairable_documents),
            superseded=sweep.superseded,
            superseded_documents=tuple(sweep.superseded_documents),
        )

    # --- state ----------------------------------------------------------------------------

    async def index_status(self) -> r.IndexStatus:
        """What is in the index and what it was built with.

        Deliberately a report on what the store already knows. Trends, alerting and history
        belong to Operations; a surface that invented them here would be a second, weaker
        copy of that subsystem.

        Every number here is the whole index's, including the vector table's row count, so
        while any document of this workspace is restricted to some of its readers this is an
        administrator's report, and a restricted caller who is not one is refused it.
        :meth:`stats` is the count that is narrowed to what its caller may read.

        Raises:
            PolicyError: The caller's reader set restricts them and they are not an
                administrator.
        """
        if await self._reader_set() is not None and not current().holds(Role.ADMIN):
            msg = (
                "index status reports counts over the whole index, and some of this "
                "workspace's documents are restricted to some of its readers, so it is an "
                "administrator's report. `stats` counts what you may read."
            )
            raise PolicyError(msg)
        store = await self._backend.documents()
        maintenance = await self._backend.maintenance()
        statistics = await store.document_statistics()
        fingerprints = await store.index_fingerprints()
        detector = await (await self._backend.ingestion()).glossary_fingerprint()
        return r.IndexStatus(
            documents=await store.count_documents(),
            chunks=await store.count_chunks(),
            by_status=dict(statistics.get("by_status", {})),
            embedding=fingerprints.embed.describe() if fingerprints.embed else "",
            chunking=fingerprints.chunk.describe() if fingerprints.chunk else "",
            # The canonical form as well as the readable one. They answer different questions:
            # one is for a person deciding whether this is the model they meant, the other is
            # the string a re-embed compares and must not be prettied.
            embed_fingerprint=fingerprints.embed.canonical() if fingerprints.embed else None,
            weights_ref=fingerprints.embed.weights_ref if fingerprints.embed else None,
            weights_identity=fingerprints.embed.weights_identity if fingerprints.embed else None,
            chunk_fingerprint=fingerprints.chunk.canonical() if fingerprints.chunk else None,
            # The fourth stage, reported beside the other three. There is no corpus-wide
            # committed value to read out of `index_state` for this one — detection is compared
            # per document, like parsing — so what is shown is what the *installed* detector
            # would produce, and the count beside it is how much of the corpus disagrees.
            glossary=detector.describe(),
            stale_glossary=await store.count_documents(glossary_fp_other_than=detector.canonical()),
            # Whether dense search is still exhaustive, and whether it should be. The one
            # number here that is about *latency* rather than about coherence, and it is on
            # this payload rather than a surface of its own because "is my index all right"
            # is one question: a corpus that has quietly grown past the point where every
            # query scans every vector is not visible in any of the counts above it.
            vector_index=_reported_vector_index(await maintenance.vector_index_state()),
            # Whether the vectors' *numbers* are still the numbers that were written, on the
            # cheap setting: a few exact counts over the two checksum fields, no vector read. Cheap
            # is relative: on a network store each count reads payloads wherever a field has no
            # index, which is why readiness never asks for this and doctor bounds it. The
            # expensive setting recomputes every digest and belongs to a command somebody runs,
            # not to a status page something polls.
            vector_checksums=_reported_vector_checksums(
                await maintenance.vector_checksum_coverage()
            ),
            schema_revision=await maintenance.schema_revision(),
            data_dir=str(self.settings.data_dir),
        )

    async def drain_acquisition_history(self) -> None:
        """Internal serving-process maintenance of expired acquisition journal rows."""
        ingestion = await self._backend.ingestion()
        await ingestion.drain_acquisition_history()

    async def sweep_vectors(self, *, opportunistic: bool = False) -> r.VectorSweepReport:
        """Run one bounded pass of the vector sweep.

        A chunk deleted from SQLite leaves its vector behind: LanceDB has no soft delete, and
        the delete trigger records a tombstone inside the same transaction rather than reaching
        across stores (``docs/storage.md`` §8.2). Something has to read that list, and until it
        does the vectors stay — still in the table, still consuming top-``k`` slots ahead of the
        join that hides them.

        **Scheduled rather than triggered by deletion**, which is why this exists as an
        operation at all: a reconciliation that removes ten thousand documents would otherwise
        produce ten thousand sweeps in the middle of a sync. A served process runs it on
        ``ingest.sweep_interval_s``, and this is the same pass reached by hand — for draining a
        backlog now rather than at the next interval.

        Bounded by ``ingest.sweep_batch``. Running it again resumes, and running it against a
        clean index is a no-op.
        """
        ingestion = await self._backend.ingestion()
        swept = await ingestion.sweep_vectors(
            batch=self.settings.ingest.sweep_batch,
            soft_delete_grace_s=self.settings.ingest.soft_delete_grace_s,
            opportunistic=opportunistic,
        )
        return r.VectorSweepReport(
            vectors_removed=swept.vectors_removed,
            documents_purged=swept.documents_purged,
            blobs_collected=swept.blobs_collected,
            blocked_by=swept.blocked_by,
            ran=swept.ran,
        )

    async def vector_index_build(
        self, *, force: bool = False, dry_run: bool = False
    ) -> r.VectorIndexReport:
        """Perform the ANN build ``index_status`` says is due, or report what one would do.

        The bounded maintenance action behind the lifecycle in ``docs/storage.md`` §6.2. It is
        an operator's call rather than something a publication does on its way past: an IVF-PQ
        build over a six-figure corpus is minutes of CPU, and the boundary that would otherwise
        own it is a document commit that has a person waiting on it.

        Nothing it does stops a search. The new index is created before the old one is dropped,
        and LanceDB scans whatever the index does not cover and merges it into the ranked
        result, so the corpus answers throughout — from the previous index plus a flat tail —
        and a build that fails leaves the previous search path exactly as it found it.

        Raises:
            ConfigError: The configured vector store has no ANN lifecycle to maintain.
        """
        maintenance = await self._backend.maintenance()
        build = await maintenance.build_vector_index(force=force, dry_run=dry_run)
        if build is None:
            msg = (
                f"the configured vector store ({self.settings.storage.vector_db}) has no "
                f"approximate-nearest-neighbor index for manicule to build. Either its search "
                f"is exhaustive and exact, or it maintains its own index on its own schedule; "
                f"either way there is nothing here to trigger."
            )
            raise ConfigError(msg)
        return r.VectorIndexReport(
            built=build.built,
            dry_run=build.dry_run,
            before=_vector_index_state(build.before),
            after=_vector_index_state(build.after),
            replaced=build.replaced,
            detail=build.detail,
        )

    async def vector_checksum(
        self, *, verify: bool = False, dry_run: bool = True
    ) -> r.VectorChecksumReport:
        """Report vector-checksum coverage, and optionally backfill one bounded page of it.

        The operator's boundary for the contract in ``docs/storage.md`` §6.2.5. Three
        behaviors, and the default is the one that writes nothing:

        *Plan* — count how many stored vectors carry a checksum and how many a pass would
        write. Two predicates and one bounded read; it is what ``--json`` gives a script.

        *Verify* (``verify``) — recompute every recorded checksum from the stored vector and
        report the typed refusals. A bounded scan of the corpus that reads no chunk text,
        contacts nothing, and — this is the point of the whole design — never calls the
        embedder. It is the affordable substitute for re-embedding, not a weaker version of it:
        it establishes that the numbers on disk are the numbers that were written and makes no
        claim about whether the model produced the right ones.

        *Backfill* (``dry_run=False``) — give one bounded page of pre-checksum rows the checksum
        their stored vector implies, in place, under the live generation's own pin. Resumable
        and idempotent: run it until ``remaining`` reaches zero, and running it once more after
        that reads nothing and writes nothing.

        The two are deliberately not combined in one call. A backfill hashes what is on disk
        *now*, so running it over rows that were never verified would settle a checksum on
        whatever those bytes currently are; an operator who wants both should verify what is
        already covered first and read the answer before writing anything.

        Args:
            verify: Recompute every recorded checksum rather than counting the column.
            dry_run: Write nothing. The default, like every other boundary here.

        Returns:
            Coverage, and what the pass did or would do.
        """
        maintenance = await self._backend.maintenance()
        coverage = await maintenance.vector_checksum_coverage(recompute=verify)
        if coverage is None:
            return r.VectorChecksumReport(
                supported=False,
                detail=(
                    f"the configured vector store ({self.settings.storage.vector_db}) does not "
                    f"record vector checksums, so there is no numerical-integrity coverage to "
                    f"report on and nothing here to backfill."
                ),
            )
        pass_ = await maintenance.backfill_vector_checksums(
            limit=self.settings.storage.checksum_backfill_batch, dry_run=dry_run
        )
        if pass_ is None:  # pragma: no cover - the two capabilities arrive together
            return r.VectorChecksumReport(
                coverage=_vector_checksum_coverage(coverage), supported=False
            )
        if not dry_run:
            # Re-read, because the pass just moved the numbers the plan was taken against and a
            # report that showed the before-coverage beside the after-write counts would be two
            # moments presented as one.
            recounted = await maintenance.vector_checksum_coverage(recompute=verify)
            coverage = recounted if recounted is not None else coverage
        return r.VectorChecksumReport(
            coverage=_vector_checksum_coverage(coverage),
            scanned=pass_.scanned,
            written=pass_.written,
            unhashable=pass_.unhashable,
            remaining=pass_.remaining,
            dry_run=pass_.dry_run,
            detail=_checksum_detail(coverage, pass_),
        )

    async def migrate_vectors(
        self, *, report: Callable[[str], None] | None = None, dry_run: bool = True
    ) -> r.VectorMigrationReport:
        """Carry the embedded vector index into the configured backend, without re-embedding.

        The operation an installation reaches for exactly once, when it moves its index off
        this machine. ``docs/storage.md`` §9.4 names two postures for a corpus whose vectors
        are not where the configured store looks — treat them as disposable and embed the whole
        corpus again, or restore them from a snapshot the destination took on its own schedule.
        This is the third: the vectors already exist, the row a destination wants is the row the
        source holds, and moving them costs a read rather than a model.

        **What it establishes, and the one thing it does not.** Every row read was written with
        its numbers unchanged and its recorded checksum still describing them — a row that
        fails that check stops the migration rather than being carried or skipped. What it does
        not establish is that the *source* held everything the corpus expects, which is why
        ``expected_rows`` is reported beside ``source_rows`` rather than folded into a single
        verdict: a faithful copy of a source that is itself short of the corpus is a different
        situation, and a different repair, from a copy that lost rows on the way.

        Args:
            report: Progress, one sentence at a time, while a long copy runs.
            dry_run: Count what would move and write nothing. The default, like every other
                boundary here.

        Returns:
            What moved, or what would.
        """
        maintenance = await self._backend.maintenance()
        documents = await self._backend.documents()
        expected = await documents.live_chunk_count()
        outcome = await maintenance.migrate_vectors(report=report, dry_run=dry_run)
        return r.VectorMigrationReport(
            source=VECTOR_STORE_NAME,
            destination=self.settings.storage.vector_db,
            storage_name=outcome.storage_name,
            generation=outcome.generation,
            dimension=outcome.dimension,
            source_rows=outcome.source_rows,
            expected_rows=expected,
            copied=outcome.copied,
            unverified=outcome.unverified,
            dry_run=outcome.dry_run,
            detail=_migration_detail(outcome, expected, self.settings.storage.vector_db),
        )

    async def ready(self) -> bool:
        """Whether this installation can actually serve a question.

        Deliberately a **boolean**, and deliberately here rather than in the surface that asks.
        "Ready" is a decision — it means the store opens and answers — and a readiness probe
        that decided it for itself would be a second opinion about what a working installation
        is, on the one endpoint an orchestrator uses to restart things.

        It reports nothing about the corpus. A probe is reachable by whatever can reach the
        port, and "412 documents" is a corpus fingerprint. Nor does it wait for, or report,
        the background legacy snapshot migration: that pass runs after the process is serving,
        and its progress is ``doctor``'s ``legacy-snapshot-migration`` check.

        **It answers in bounded time however busy the process is.** The question is one
        constant query (:meth:`~manicule.app.ports.DocumentSurface.ping`), not a count of the
        index; concurrent probes share one query; and an answer is reused for a second. If the
        store has not replied within :data:`READY_PROBE_SECONDS` the answer is the last one it
        gave, for up to :data:`READY_STALE_GRACE_SECONDS` — slow is not the same as down, and
        a store that errors, or has been silent for the whole grace, is reported unready.
        """
        now = time.monotonic()
        if self._ready_answer is not None and now - self._ready_answer[1] < READY_REUSE_SECONDS:
            return self._ready_answer[0]
        if self._ready_probe is None or self._ready_probe.done():
            self._ready_probe = asyncio.create_task(self._probe_ready())
        # `wait`, not `wait_for`: a probe that outlives this caller is not canceled, because the
        # next caller joins it, and canceling it would throw away a connection that is nearly
        # open for the sake of one that has not asked yet.
        await asyncio.wait({self._ready_probe}, timeout=READY_PROBE_SECONDS)
        if self._ready_answer is not None and self._ready_answer[1] >= now:
            return self._ready_answer[0]
        # No answer in time. A busy server is not a broken one, so a store that answered
        # recently still counts; one that has said nothing for the whole grace, or never has,
        # does not.
        last_ok = self._ready_last_ok
        return last_ok is not None and time.monotonic() - last_ok < READY_STALE_GRACE_SECONDS

    async def _probe_ready(self) -> None:
        """Ask the store one constant question and remember the answer, whoever is waiting."""
        try:
            store = await self._backend.documents()
            await store.ping()
        except Exception:  # noqa: BLE001 - any failure to open the store means not ready
            # Broad because this runs as a task nobody awaits: an exception outside the usual
            # few would be dropped, leave the last yes standing, and report a broken store ready.
            _log.debug("readiness probe failed", exc_info=True)
            self._ready_answer = (False, time.monotonic())
            self._ready_last_ok = None
            return
        now = time.monotonic()
        self._ready_answer = (True, now)
        self._ready_last_ok = now

    async def _document_total(self, store: DocumentSurface) -> int:
        """How many documents this workspace holds, as the caller may be told it.

        The workspace's own total for a caller :meth:`stats` reports totals to; for anyone else
        a count of what they may read, for :meth:`stats`'s reason.
        """
        readers = await self._reader_set()
        if readers is None or current().holds(Role.ADMIN) or not isinstance(store, ReaderStore):
            return await store.count_documents()
        return (await store.readable_totals(readers)).documents

    async def counts_scope(self) -> str:
        """A canonical name for what :meth:`stats` counts for this caller.

        Empty for a caller who is shown the workspace's own totals; otherwise a digest of the
        reader set the counts are narrowed to. Two callers with the same scope are shown the
        same counts, which is what lets a surface that caches them share one copy between them
        and never hand one reader's counts to another.
        """
        readers = await self._reader_set()
        if readers is None or current().holds(Role.ADMIN):
            return ""
        # The grants are part of the scope as well as the reader set: a grant changes what one
        # reader set may count, and a snapshot taken before it would otherwise go on being
        # served — including while the cache refreshes it — under the same key.
        store = await self._backend.documents()
        grants = await store.source_grants() if isinstance(store, ReaderStore) else {}
        canonical = json.dumps(
            {"readers": sorted(readers), "grants": {k: list(v) for k, v in sorted(grants.items())}},
            sort_keys=True,
        )
        return hashlib.sha256(canonical.encode()).hexdigest()

    async def stats(self) -> r.Stats:
        """Counts, grouped the three ways anybody asks for.

        For a caller whose reader set restricts them, and who is not an administrator, the
        counts are of what they may read: a count of documents somebody may not read says that
        those documents exist. An administrator is shown the workspace's own totals, which are
        what operating the index needs and carry no document's content.
        """
        store = await self._backend.documents()
        readers = await self._reader_set()
        if readers is not None and not current().holds(Role.ADMIN):
            if not isinstance(store, ReaderStore):  # pragma: no cover - no gates without one
                return r.Stats(documents=0, chunks=0)
            totals = await store.readable_totals(readers)
            return r.Stats(
                documents=totals.documents,
                chunks=totals.chunks,
                by_source=dict(totals.by_source),
                by_media_type=dict(totals.by_media_type),
                by_status=dict(totals.by_status),
            )
        statistics = await store.document_statistics()
        # Only for the operator at this machine (`docs/storage.md` §6.2.6). An administrator
        # over the network is still scoped to this workspace, and the count is a measurement of
        # what *other* workspaces held.
        borrowed = (
            await self._backend.vectors_from_other_workspaces()
            if current().is_local and isinstance(self._backend, CountsVectorReuse)
            else None
        )
        return r.Stats(
            documents=await store.count_documents(),
            chunks=await store.count_chunks(),
            by_source=dict(statistics.get("by_source", {})),
            by_media_type=dict(statistics.get("by_media_type", {})),
            by_status=dict(statistics.get("by_status", {})),
            vectors_from_other_workspaces=borrowed,
        )

    async def doctor(self, *, fix: bool = False) -> r.Diagnosis:
        """See :meth:`_doctor`, which is the diagnosis; this is who may have it.

        Its findings count the whole workspace and can name documents by source id, so while
        any document of this workspace is restricted to some of its readers it is an
        administrator's, as :meth:`index_status` is.

        Raises:
            PolicyError: The caller's reader set restricts them and they are not an
                administrator.
        """
        if await self._reader_set() is not None and not current().holds(Role.ADMIN):
            msg = (
                "the diagnosis counts the whole workspace and can name its documents, and some "
                "of this workspace's documents are restricted to some of its readers, so it is "
                "an administrator's. `stats` counts what you may read."
            )
            raise PolicyError(msg)
        return await self._doctor(fix=fix)

    async def _doctor(self, *, fix: bool = False) -> r.Diagnosis:
        """Check what can be checked without building anything expensive.

        Every check answers one question and says what to do when the answer is bad. It does
        not load a model runtime, does not open a provider connection and does not read a
        document — a diagnostic that needs the system working is not a diagnostic.

        Args:
            fix: Perform the repairs this command knows how to perform, and then report the
                state that resulted. Two repairs exist, and they are the same repair against
                two libraries that ship the same gap: seeding the declared code grammars
                (:meth:`_grammar_check`) and the BPE vocabularies the token counters measure
                with (:meth:`_vocabulary_check`). They are the only things here that write to
                the machine or may use the network.

                **Off by default, and passed only by the command line.** The MCP tool and the
                HTTP route both call this with no arguments, deliberately: a diagnostic an
                assistant can reach should not be able to start a download, and a repair is a
                thing an operator asks for rather than something a health page does on their
                behalf. ``tests/app/test_surface_parity.py`` holds that line.
        """
        deadline = time.monotonic() + DOCTOR_BUDGET_SECONDS
        checks: list[r.Check] = [self._configuration_check()]
        checks.extend(await self._bounded(("transport",), self._transport_check(), deadline))
        checks.extend([self._sign_in_check(), self._plugin_check()])
        checks.extend(await self._bounded(("storage",), self._storage_check(), deadline))
        # After the storage check, which is what creates the data directory on a fresh
        # install. Asking about the modes of a directory that does not exist yet would report
        # "not created" on every first run, which reads as a fault and is not one.
        checks.extend(await self._bounded(("permissions",), self._permissions_check(), deadline))
        checks.extend(await self._bounded(("index",), self._index_check(), deadline))
        # After the index check, which is what reports the fingerprints these vectors were
        # made with. Numerical integrity is the next question down: not whether the right
        # model produced them, but whether what it produced is still on disk unchanged.
        checks.extend(
            await self._bounded(("vector_integrity",), self._vector_integrity_check(), deadline)
        )
        # After it, and for a different axis again: not whether the numbers are intact but
        # whether the pointer naming them means anything to the backend now configured.
        checks.extend(
            await self._bounded(("vector_backend",), self._vector_backend_check(), deadline)
        )
        # Storage-shaped and about a background pass rather than about damage: whether
        # retained originals from before snapshots existed have all been given an owner yet.
        checks.extend(
            await self._bounded(
                ("legacy-snapshot-migration",), self._legacy_snapshot_migration_check(), deadline
            )
        )
        checks.extend(await self._bounded(("glossary",), self._glossary_check(), deadline))
        checks.extend(await self._bounded(("connectors",), self._connectors_check(), deadline))
        # Adjacent, and after it, because both are about what a connector's documents are doing
        # now rather than what they are filed under: whether deletion detection is keeping up,
        # and whether it is waiting on a person.
        checks.extend(
            await self._bounded(
                ("reconciliation-overdue", "reconciliation-proposals"),
                self._reconciliation_checks(),
                deadline,
            )
        )
        checks.extend(await self._bounded(("authoring",), self._authoring_check(), deadline))
        checks.extend(
            await self._bounded(
                ("collection-membership",), self._collection_membership_check(), deadline
            )
        )
        checks.extend(await self._bounded(("sessions",), self._sessions_check(), deadline))
        checks.extend(
            await self._bounded(("gmail-credential",), self._gmail_credential_check(), deadline)
        )
        checks.extend(
            await self._bounded(("outlook-credential",), self._outlook_credential_check(), deadline)
        )
        checks.extend(
            await self._bounded(("security_alerts",), self._security_alerts_check(), deadline)
        )
        checks.extend(
            await self._bounded(("document-identity",), self._document_identity_check(), deadline)
        )
        checks.extend(
            await self._bounded(("document-content",), self._document_content_check(), deadline)
        )
        # After the two content checks and for the same reason they are adjacent: this one is
        # also about what is *in* a document rather than about whether the machinery works.
        checks.extend(
            await self._bounded(("extractable-text",), self._extractable_text_check(), deadline)
        )
        checks.extend(
            await self._bounded(("wiki-provenance",), self._wiki_provenance_check(), deadline)
        )
        # The two that repair are not bounded when asked to: a download that is being waited
        # for on purpose is not a stall.
        checks.extend(
            await self._bounded(
                ("grammars",), self._grammar_check(fix=fix), deadline, unbounded=fix
            )
        )
        checks.extend(
            await self._bounded(
                ("vocabularies",), self._vocabulary_check(fix=fix), deadline, unbounded=fix
            )
        )
        # No `fix`. The other two repairs move megabytes and finish while somebody is looking
        # at the command; this one would move over a gigabyte, and `doctor --fix` is what a
        # person runs to un-break a machine, not what they run to spend ten minutes. It
        # reports, and names the command that fetches.
        checks.extend(await self._bounded(("models",), self._model_check(), deadline))
        checks.extend(
            await self._bounded(("component",), self._backend.component_checks(), deadline)
        )
        worst: r.CheckState = "ok"
        for check in checks:
            if _severity(check.state) > _severity(worst):
                worst = check.state
        return r.Diagnosis(state=worst, checks=tuple(checks))

    async def _bounded(
        self,
        names: tuple[str, ...],
        work: Coroutine[Any, Any, r.Check | Sequence[r.Check]],
        deadline: float,
        *,
        unbounded: bool = False,
    ) -> list[r.Check]:
        """Run one check, or say it did not finish, so ``doctor`` never hangs on one.

        Most checks read the store, and a store busy with a long ingest on slow storage can
        take minutes to answer a query that is instant otherwise. A diagnosis that waits for
        that is no use to the probe or the person asking, so a check that outlasts
        :data:`DOCTOR_CHECK_SECONDS`, or that starts after :data:`DOCTOR_BUDGET_SECONDS` of
        the whole diagnosis is spent, is reported ``unknown`` with a sentence saying so and the
        rest are still answered. ``unknown`` is not ``ok``: the check is not claimed to have
        passed.

        Args:
            names: What the check reports under, so the stand-in has the stable name a
                monitor selects on. Several for a helper that reports several.
            work: The check, not yet awaited.
            deadline: ``time.monotonic()`` by which the whole diagnosis should be finished.
            unbounded: Wait as long as it takes, for a repair someone is waiting on.
        """
        if unbounded:
            outcome = await work
        else:
            remaining = min(DOCTOR_CHECK_SECONDS, deadline - time.monotonic())
            if remaining <= 0:
                work.close()
                return self._unfinished(names, "the diagnosis ran out of time before reaching it")
            # `wait`, not `wait_for`: canceling a check that is opening a SQLite connection
            # waits for the open to finish (the pool does not let a cancellation interrupt
            # one), so `wait_for` would hold the diagnosis past its own deadline. The late
            # task is canceled and left to finish on its own; nothing waits for it.
            task = asyncio.ensure_future(work)
            await asyncio.wait({task}, timeout=remaining)
            if not task.done():
                task.cancel()
                task.add_done_callback(_discard_outcome)
                return self._unfinished(
                    names, f"it did not finish within {remaining:.0f}s; the system may be busy"
                )
            outcome = task.result()
        return [outcome] if isinstance(outcome, r.Check) else list(outcome)

    @staticmethod
    def _unfinished(names: tuple[str, ...], reason: str) -> list[r.Check]:
        return [
            r.Check(
                name=name,
                state="unknown",
                detail=f"not measured: {reason}",
                facts={"measured": False},
                remedy="manicule doctor",
            )
            for name in names
        ]

    def _configuration_check(self) -> r.Check:
        problems = self.settings.policy_problems()
        if not problems:
            return r.Check(
                name="configuration",
                state="ok",
                detail="no policy conflicts",
                facts={"problems": []},
            )
        return r.Check(
            name="configuration",
            state="failing",
            detail="; ".join(problems),
            facts={"problems": list(problems)},
            remedy="manicule config show",
        )

    async def _sensitive_source_check(self, facts: dict[str, JsonValue]) -> r.Check | None:
        """The ``transport`` failure for an installation holding a sensitive source, or ``None``.

        The same facts :func:`~manicule.app.bind.require_sensitive_source_authentication` refuses
        on, so this reports what a serve would meet without serving. Read only when
        authentication is off, for the refusal's reason: an installation that authenticates is
        never failed because its database could not be read. Placed before the loopback answer
        and not waivable, because another local account or process can reach a loopback port and
        the index is not permission-aware. Adds ``sensitive_sources`` to ``facts`` — connector
        instance names, never anything read from inside a source.
        """
        if self.settings.security.auth.mode is not AuthMode.NONE:
            return None
        remedy = "manicule config set security.auth.mode api_key"
        try:
            exposure = await asyncio.to_thread(
                sensitive_exposure, self.settings, self.sensitive_types()
            )
        except UnreadableDatabaseError as exc:
            # Redacted like every other path in this output; the exception's own message names it
            # in full for an operator at a terminal.
            detail = (
                f"refusing to serve without authentication: the database at "
                f"{r.redacted_path(exc.path)} could not be read to tell whether it holds "
                f"documents from a sensitive source ({exc.cause}). Set security.auth.mode to "
                f"'api_key' or 'oauth', or fix the database."
            )
            return r.Check(
                name="transport", state="failing", detail=detail, facts=facts, remedy=remedy
            )
        facts["sensitive_sources"] = list(exposure.sources)
        if not exposure:
            return None
        return r.Check(
            name="transport",
            state="failing",
            detail=(
                f"security.auth.mode is 'none' and this installation holds a sensitive source "
                f"({', '.join(map(repr, exposure.sources))}), so every server start is refused "
                f"on every address, loopback included, and --no-authentication does not change "
                f"that: an enabled connector instance is of a sensitive type, or the data "
                f"directory still holds documents (in any state) from a source one has synced. "
                f"Disabling the connector does not lift it."
            ),
            facts=facts,
            remedy=remedy,
        )

    async def _transport_check(self) -> r.Check:
        transport = self.settings.security.transport
        mode = self.settings.security.auth.mode
        # **The address this process actually took, when it knows one.** `--host` is argv, so a
        # server started with `--host 0.0.0.0` leaves `bind_host` at the configured default and
        # a check reading configuration reports "reachable only from this machine" about a
        # process answering the network. That is the one direction this check must never be
        # wrong in, and it is the same reason the flag itself is argv: what a file says and what
        # a process did are two facts, and only one of them is the exposure.
        bound = self._serving_host if self._serving_host is not None else transport.bind_host
        loopback = is_loopback(bound)
        # None of this is a secret: a host is an address this machine already answers on, and
        # the mode is which *kind* of credential is demanded rather than any credential itself.
        facts: dict[str, JsonValue] = {
            "bind_host": bound,
            "loopback": loopback,
            "auth_mode": mode.value,
            # What configuration says, kept beside what the process did, because an operator
            # reading a diagnosis that disagrees with their file needs to see both to act.
            "configured_bind_host": transport.bind_host,
            # Argv as well as configuration, so it is true only of a diagnosis produced inside
            # a process that was started with the flag. A fresh `manicule doctor` reads the same
            # settings and reports `false`, which is the honest answer to what a file can say.
            "serving_unauthenticated": self._serving_unauthenticated,
            # Whether that unauthenticated surface has authoring *configured*, which is a
            # different exposure from one that only reads and is the one a monitor most wants to
            # select on.
            #
            # **Configuration rather than write-readiness, and the name says which.**
            # `document_create` needs more than `configured`: the named collection has to exist
            # in the store, which is an `await` this synchronous check cannot make. It would also
            # be the wrong question. A collection that has not been created yet is one
            # `collection_create` away, and a diagnostic that reported "no exposure" until
            # somebody made it would go quiet exactly while an operator was setting the thing up.
            # The exposure is that this bind would accept the write, so what is reported is that
            # the configuration says so.
            "unauthenticated_authoring_configured": self._serving_unauthenticated
            and self.settings.authoring.configured,
            "installation_mode": self.settings.mode.value,
        }
        if self.settings.mode is Mode.TEAM and mode is AuthMode.NONE:
            # Before the loopback answer, because loopback does not help. Team mode means there
            # is no operator-at-this-machine for an anonymous caller to be, so a socket without
            # authentication is refused wherever it is bound — `--no-authentication` included.
            return r.Check(
                name="transport",
                state="failing",
                detail=(
                    "mode is 'team' and security.auth.mode is 'none', so every server start is "
                    "refused: in team mode every caller must present a credential, and an "
                    "anonymous administrator is a single-operator arrangement."
                ),
                facts=facts,
                remedy="manicule config set security.auth.mode api_key",
            )
        sensitive = await self._sensitive_source_check(facts)
        if sensitive is not None:
            return sensitive
        if loopback:
            return r.Check(
                name="transport",
                state="ok",
                detail=f"bound to {bound}, reachable only from this machine",
                facts=facts,
            )
        if mode is AuthMode.NONE and self._serving_unauthenticated:
            # **Still failing, and that is the decision rather than an oversight.** An
            # unauthenticated index on a routable address is the same exposure whether or not
            # somebody meant it, and a check that softened because the operator typed a flag
            # would be reporting an intention instead of a state. What deliberateness changes is
            # the sentence and the remedy: there is no point telling somebody to bind loopback
            # when they passed an argument saying they did not want to. A deployment that has
            # chosen this excludes the check by `name`, which is what `name` is for.
            return r.Check(
                name="transport",
                state="failing",
                detail=(
                    f"serving unauthenticated, deliberately: this process was started with "
                    f"--no-authentication and is bound to {bound!r}. Anything that can route "
                    f"to the port is an administrator here"
                    + (
                        f", and authoring is configured for "
                        f"{self.settings.authoring.source!r}, so this bind accepts writes "
                        f"into that corpus."
                        if self.settings.authoring.configured
                        else "."
                    )
                ),
                facts=facts,
                remedy="manicule config set security.auth.mode api_key",
            )
        if mode is AuthMode.NONE:
            return r.Check(
                name="transport",
                state="failing",
                detail=(
                    f"bound to {bound!r} with no authentication. Bind 127.0.0.1, or set "
                    f"security.auth.mode."
                ),
                facts=facts,
                remedy="manicule config set security.transport.bind_host 127.0.0.1",
            )
        return r.Check(
            name="transport",
            state="degraded",
            detail=(
                f"bound to {bound}, which is reachable from the network. "
                f"Authentication is on ({mode.value})."
            ),
            facts=facts,
        )

    def _sign_in_check(self) -> r.Check:
        """Whether a served installation could complete a browser sign-in.

        The same conditions ``build_app`` refuses to serve with, from the same function, so an
        operator can learn them without starting a server that will not start. ``ok`` when
        sign-in is not the configured mode: there is then nothing to be wrong. Under
        ``api_key`` it says whether a browser can sign in with a key, and how to let it.
        """
        mode = self.settings.security.auth.mode
        applicable = [provider.type for provider in applicable_providers(self.settings)]
        facts: dict[str, JsonValue] = {"auth_mode": mode.value, "providers": list(applicable)}
        if mode is AuthMode.API_KEY:
            enabled = key_sign_in_enabled(self.settings)
            facts["key_sign_in"] = enabled
            facts["password_sign_in"] = enabled
            return r.Check(
                name="sign_in",
                state="ok",
                detail=(
                    "a browser signs in with a handle and password, or by presenting one of a "
                    "person's API keys"
                    if enabled
                    else f"security.auth.mode is 'api_key'; no browser sign-in is offered. Set "
                    f"security.auth.session_secret (at least {MIN_SESSION_SECRET} characters, "
                    f"via MANICULE_SECURITY__AUTH__SESSION_SECRET) to let people sign in "
                    f"with a password or a key"
                ),
                facts=facts,
            )
        if mode is not AuthMode.OAUTH:
            return r.Check(
                name="sign_in",
                state="ok",
                detail=f"security.auth.mode is {mode.value!r}; no browser sign-in is offered",
                facts=facts,
            )
        problems = serving_problems(self.settings)
        facts["problems"] = list(problems)
        if problems:
            return r.Check(
                name="sign_in",
                state="failing",
                detail="; ".join(problems),
                facts=facts,
                remedy="manicule config show",
            )
        return r.Check(
            name="sign_in",
            state="ok",
            detail=f"sign-in through {', '.join(applicable)}",
            facts=facts,
        )

    def _plugin_check(self) -> r.Check:
        discovery = self._backend.discovery
        if discovery is None:
            return r.Check(name="plugins", state="unknown", detail="discovery has not run")
        disabled = f", {len(discovery.disabled)} disabled" if discovery.disabled else ""
        return r.Check(
            name="plugins",
            state="ok",
            detail=(
                f"{len(discovery.manifests)} plugin(s), "
                f"{len(discovery.registry)} component(s){disabled}"
            ),
            facts={
                "plugins": len(discovery.manifests),
                "components": len(discovery.registry),
                "disabled": len(discovery.disabled),
            },
        )

    async def _storage_check(self) -> r.Check:
        """Whether the database is at a schema revision, and what it means when it is not.

        The remedy used to be "run ``manicule init``", and that was a repair nobody had
        written: ``init`` chooses an embedding backend and writes a configuration file, and it
        does not open the database at all. Migrations run when the document store is first
        built — which is what asking this question just did, one line above. So an answer of
        "no revision" is not a step somebody skipped; it is migrations that ran and did not
        stick, and the fixes for that are about the directory rather than about a command.
        """
        try:
            maintenance = await self._backend.maintenance()
            revision = await maintenance.schema_revision()
        except Exception as exc:  # noqa: BLE001 - the exception is the diagnosis
            return r.Check(
                name="storage",
                state="failing",
                detail=f"{type(exc).__name__}: {exc}",
                facts={"error_type": type(exc).__name__},
            )
        where = r.redacted_path(self.settings.data_dir)
        if revision is None:
            return r.Check(
                name="storage",
                state="degraded",
                detail=(
                    f"the database in {where} carries no schema revision. "
                    f"Opening it applies them, and opening it is what this check just did, so "
                    f"they did not take: check the directory is writable by the account "
                    f"running manicule and that the database file is not from a later version."
                ),
                facts={"data_dir": where, "revision": None},
            )
        return r.Check(
            name="storage",
            state="ok",
            detail=f"schema at {revision}",
            facts={"data_dir": where, "revision": revision},
        )

    async def _permissions_check(self) -> r.Check:
        """Whether anybody but the owner can read the data directory.

        **Failing, not degraded, and the distinction is the whole point.** With retained
        source bytes the data directory is a verbatim copy of the corpus (``docs/storage.md``
        §7.1), so a group- or world-readable one has already published every document indexed
        into it to everyone with an account on the machine. There is no reading of that which
        is a warning: nothing downstream degrades, and the exposure does not announce itself.

        The offending paths are named, because "your permissions are wrong" sends an operator
        to ``chmod -R``, and a data directory is the last place to run a recursive mode change
        from memory.
        """
        from manicule.storage.engine import exposure  # noqa: PLC0415 - a storage extra

        data_dir = self.settings.data_dir
        # Redacted, not withheld. The mode and the location are the whole diagnosis, and
        # `chmod 0700 ~/…` is still a command the operator who owns that home can paste.
        where = r.redacted_path(data_dir)
        if os.name != "posix":
            return r.Check(
                name="permissions",
                state="unknown",
                detail=f"{where} is on a platform with no POSIX file modes to check",
                facts={"path": where, "posix": False},
            )
        try:
            exposed = await asyncio.to_thread(exposure, data_dir)
        except OSError as exc:
            # "Cannot be examined" is not "is exposed", and reporting it as the latter would
            # send an operator to chmod a path that may not be there.
            return r.Check(
                name="permissions",
                state="unknown",
                detail=f"{where} could not be examined: {exc}",
                facts={"path": where, "error_type": type(exc).__name__},
            )
        if not exposed:
            return r.Check(
                name="permissions",
                state="ok",
                detail=f"{where} is readable only by the account running manicule",
                facts={"path": where, "exposed": False},
            )
        return r.Check(
            name="permissions",
            state="failing",
            detail=(
                f"{where} carries group or other permissions ({exposed:03o}), so it is "
                f"reachable by accounts other than the one running manicule. It holds the "
                f"retained source bytes of every indexed document, which makes this an "
                f"exposure of the corpus rather than a tidiness problem. Run "
                f"`chmod 0700 {where}`."
            ),
            # `exposed_bits` rather than `mode`: :func:`exposure` returns the group and other
            # bits alone, not the directory's mode. A field named `mode` carrying `055` would
            # be read as the whole mode by everyone who did not go and check.
            facts={"path": where, "exposed": True, "exposed_bits": f"{exposed:03o}"},
            remedy=f"chmod 0700 {where}",
        )

    async def _authoring_check(  # noqa: PLR0911, PLR0912 - each return is a different finding
        self,
    ) -> r.Check:
        """Whether every collection authoring writes into also *selects* what lands in it.

        ``authoring.collections`` holds one fact twice: a name is a collection, and it is the
        directory beneath the root that its documents land in. Only
        :meth:`document_create` ever acted on the second half, by writing a membership row per
        document it wrote. A file that arrived any other way — a ``connector sync`` over a tree
        that git pulled, an editor, a write whose ingest failed and that a later sync picked up
        — joined nothing, and the corpus reported that by returning fewer results to a
        collection-scoped search. Nothing anywhere said why. This is the check that says it.

        **``failing`` for a directory the source excludes.** That one is not about collections
        at all: ``exclude`` keeps the directory out of the walk, so nothing written there is
        ever indexed and ``document_create`` refuses outright — the same "broken now" footing a
        missing collection is on, reached from the other side of the same operation. It is
        asked before the rule because the two findings would otherwise both fire and the
        quieter one names the wrong thing to fix.

        **``degraded``, not ``failing``, for a missing prefix.** Authoring itself works: the
        documents are indexed, searchable and correctly cited, and every document
        ``document_create`` wrote is in its collection because that operation put it there. What
        is true is that the collection is not the directory it is documented to be, for anything
        arriving by another route — the same prospective-damage reading
        :meth:`_connectors_check` applies. A *missing collection* is `failing` on different
        grounds: ``document_create`` into it refuses outright, so that half is broken now.

        **An ancestor counts as covering.** A rule naming ``/corpus/`` does select the documents
        under ``/corpus/journals/``, so reporting it would be a warning about nothing. Whether
        such a rule is too *wide* is a judgment about what the operator meant, and a diagnostic
        that guesses at intent trains people to skim it.
        """
        authoring = self.settings.authoring
        if not authoring.configured:
            return r.Check(
                name="authoring",
                state="ok",
                detail="authoring is off; `authoring.source` and `authoring.collections` (or "
                "`authoring.collections_from_directories`) are not both set",
                facts={
                    "mode": _authoring_mode(authoring),
                    "collections": [],
                    "malformed": [],
                    "missing": [],
                    "excluded": [],
                    "uncovered": [],
                },
            )
        try:
            connector = await self._filesystem_source(authoring.source, require_profiles=False)
        except ManiculeError as exc:
            return r.Check(
                name="authoring",
                state="failing",
                detail=f"`authoring.source` names {authoring.source!r}, which cannot be used "
                f"as a filesystem source: {exc}",
                facts={
                    "source": authoring.source,
                    "mode": _authoring_mode(authoring),
                    "collections": list(authoring.collections),
                    "malformed": [],
                    "missing": [],
                    "excluded": [],
                    "uncovered": [],
                },
                remedy="manicule config show",
            )
        if authoring.collections_from_directories:
            return await self._directory_authoring_check(connector)
        # `find_collection` rather than a dict over `list_collections`, so the name resolves
        # through the same normalization `document_create` resolves through. A check that
        # matched names its own way could report a collection missing that authoring finds.
        malformed: list[str] = []
        missing: list[str] = []
        excluded: list[str] = []
        uncovered: list[str] = []
        identifiers: dict[str, str] = {}
        # **Bounded, because this is the one check that reaches storage.** Opening the
        # organization store and reading collections out of it are the two operations here that
        # can fail for reasons that have nothing to do with authoring — a database that will not
        # open, a schema behind its migration, a disk that has gone away. Unbounded, any of them
        # takes the *whole* diagnosis with it, which is the worst moment to lose `doctor`: it is
        # what an operator runs precisely when storage is the thing that is broken, and the
        # `storage` check that would have said so never gets to run.
        #
        # The blank-name guard below already reasons this way about `normalize_name`; this is
        # the same argument applied to the calls either side of it. `unknown` rather than
        # `failing` for the reason `_permissions_check` gives: "could not be examined" is not
        # "is broken", and reporting it as the latter sends somebody to fix authoring when the
        # database is what needs attention.
        try:
            store = await self._backend.organization()
            for name in authoring.collections:
                # Held to `document_create`'s own rule, and *before* anything is looked up. A
                # name that is blank or carries a separator is one this operation would refuse
                # anyway, and it would otherwise reach `normalize_name` — which raises on a
                # blank, out of a diagnostic, taking every other check in the diagnosis with it.
                try:
                    _require_segment(name, "collection name")
                except ValueError:
                    malformed.append(name)
                    continue
                found = await store.find_collection(name)
                if found is None:
                    missing.append(name)
                    continue
                identifiers[name] = found.id
                # Asked before the rule, because it is the worse finding and they are not
                # independent: a directory the source never walks holds no documents for a
                # rule to select, so reporting the rule would send an operator to fix the
                # collection when the source is what refuses.
                if connector.excludes(connector.root / name):
                    excluded.append(name)
                    continue
                if not _rule_selects(found, connector.root / name, authoring.source):
                    uncovered.append(name)
        except (ManiculeError, SQLAlchemyError, OSError) as exc:
            return r.Check(
                name="authoring",
                state="unknown",
                detail=f"authoring could not be checked: the collections it writes into could "
                f"not be read ({exc})",
                facts={
                    "source": authoring.source,
                    "collections": list(authoring.collections),
                    "error_type": type(exc).__name__,
                },
            )
        facts: dict[str, JsonValue] = {
            "source": authoring.source,
            "mode": "list",
            "root": str(connector.root),
            "collections": list(authoring.collections),
            "malformed": list(malformed),
            "missing": list(missing),
            "excluded": list(excluded),
            "uncovered": list(uncovered),
        }
        if malformed:
            named = ", ".join(repr(name) for name in malformed)
            return r.Check(
                name="authoring",
                state="failing",
                detail=f"`authoring.collections` names {named}, which is not a single path "
                f"segment. A name there is a directory beneath the root as well as a scope, so "
                f"authoring into it refuses rather than writing.",
                facts=facts,
                remedy="manicule config show",
            )
        if missing:
            named = ", ".join(repr(name) for name in missing)
            return r.Check(
                name="authoring",
                state="failing",
                detail=f"`authoring.collections` names {named}, which this workspace does not "
                f"have. Authoring into a collection that does not exist refuses rather than "
                f"writing, so those names author nothing.",
                facts=facts,
                remedy=f"manicule collection create {shlex.quote(missing[0])} "
                f"--uri-prefix {shlex.quote(str(connector.root / missing[0]))}",
            )
        if excluded:
            named = ", ".join(repr(name) for name in excluded)
            patterns = ", ".join(connector.exclude)
            return r.Check(
                name="authoring",
                state="failing",
                detail=f"`authoring.collections` names {named}, whose directory the "
                f"{authoring.source!r} source excludes ({patterns}). Authoring into it refuses "
                f"rather than writing a document the walk would then step over.",
                facts=facts,
                remedy="manicule config show",
            )
        if uncovered:
            return _uncovered_check(connector, uncovered, identifiers, facts)
        return r.Check(
            name="authoring",
            state="ok",
            detail=f"every collection under {connector.root} selects its own directory, so a "
            f"document joins it however it arrives",
            facts=facts,
        )

    async def _directory_authoring_check(self, connector: FilesystemConnector) -> r.Check:
        """:meth:`_authoring_check` under ``authoring.collections_from_directories``.

        The collections are the root's top-level directories, so they are read from the disk
        rather than from configuration — one level, skipping what the source would not walk
        (hidden, excluded) and what is not a directory. The same facts are reported under the
        same names, with ``excluded`` always empty because an excluded directory is simply not
        one of the collections.

        **Nothing here is ``failing``, and that is the difference the mode makes.** A directory
        with no collection is the state the next ``document_create`` into it repairs, and a
        directory whose collection does not select it still accepts writes. What is true of both
        is that a document reaching that directory by sync joins nothing, which is the
        ``degraded`` reading the list mode gives an uncovered collection. A directory whose
        name cannot be a collection — hidden names aside, one the workspace would spell
        differently, or one differing from another only by case — is ``degraded`` too: its
        documents are indexed and in no collection, and authoring into it refuses.
        """
        authoring = self.settings.authoring
        malformed: list[str] = []
        missing: list[str] = []
        uncovered: list[str] = []
        identifiers: dict[str, str] = {}
        names: list[str] = []
        try:
            names = await asyncio.to_thread(_collection_directories, connector)
            folded = Counter(name.casefold() for name in names)
            store = await self._backend.organization()
            for name in names:
                try:
                    _require_directory_collection_name(name)
                except ValueError:
                    malformed.append(name)
                    continue
                if folded[name.casefold()] > 1:
                    malformed.append(name)
                    continue
                found = await store.find_collection(name)
                if found is None:
                    missing.append(name)
                    continue
                identifiers[name] = found.id
                if not _rule_selects(found, connector.root / name, authoring.source):
                    uncovered.append(name)
        except (ManiculeError, SQLAlchemyError, OSError) as exc:
            return r.Check(
                name="authoring",
                state="unknown",
                detail=f"authoring could not be checked: the directories beneath "
                f"{connector.root} or the collections they are could not be read ({exc})",
                facts={
                    "source": authoring.source,
                    "mode": "directories",
                    "collections": list[JsonValue](names),
                    "error_type": type(exc).__name__,
                },
            )
        facts: dict[str, JsonValue] = {
            "source": authoring.source,
            "mode": "directories",
            "root": str(connector.root),
            "collections": list(names),
            "malformed": list(malformed),
            "missing": list(missing),
            "excluded": [],
            "uncovered": list(uncovered),
        }
        if missing:
            named = ", ".join(repr(name) for name in missing)
            return r.Check(
                name="authoring",
                state="degraded",
                detail=f"{named} is a directory beneath {connector.root} with no collection yet. "
                f"The next `document_create` into it creates one; until then a document that "
                f"reaches it by sync joins nothing and a collection-scoped search cannot name it.",
                facts=facts,
                remedy=f"manicule collection create {shlex.quote(missing[0])} "
                f"--uri-prefix {shlex.quote(str(connector.root / missing[0]))}",
            )
        if uncovered:
            return _uncovered_check(connector, uncovered, identifiers, facts)
        if malformed:
            named = ", ".join(repr(name) for name in malformed)
            return r.Check(
                name="authoring",
                state="degraded",
                detail=f"{named} is a directory beneath {connector.root} whose name cannot be a "
                f"collection: the workspace would store it spelled differently, or another "
                f"directory differs from it only by case. Its documents are indexed and in no "
                f"collection, and authoring into it refuses. Rename the directory.",
                facts=facts,
            )
        return r.Check(
            name="authoring",
            state="ok",
            detail=f"every directory under {connector.root} is a collection that selects it, "
            f"so a document joins its collection however it arrives",
            facts=facts,
        )

    async def _collection_membership_check(self) -> r.Check:
        """How much of the corpus no collection holds — and whether any collection exists at all.

        **The check for a corpus whose organization is gone while its documents are fine.**
        Collections and their rules live in the document store, so restoring or rebuilding that
        store without them leaves every document indexed, searchable and correctly cited, and
        every *scoped* search refusing. Nothing else here notices: ``index --stats`` counts the
        documents, a sync reports them ingested, and an unscoped search answers perfectly. The
        only symptom is a refusal an operator sees when they happen to name a collection — which
        in a corpus organized by collection is every question they ask, and in one that is not is
        never.

        **Two findings, because they send a reader to two different conclusions**, the same
        split :meth:`_glossary_check` makes between a detector that moved and an index that
        predates the column. *No collections at all* is a workspace that cannot answer a scoped
        question — ``search`` refuses the scope, ``collection_counts`` refuses the name, and
        ``document_create`` into one refuses the write — and it is what a lost collection table
        looks like. *Some documents outside every collection* is ordinary: collections are
        optional, a corpus can be partly organized on purpose, and the number is the finding
        rather than the fault.

        **So the severities are not symmetric, and the asymmetry is the decision.** An empty
        collection table beside a non-empty corpus is ``degraded``; documents outside existing
        collections is ``ok`` with the count in the sentence. Reporting the second in amber
        would put a permanent warning on every corpus anybody has ever indexed without
        organizing, which is how an operator learns to skim ``doctor`` — the reading
        :meth:`_grammar_check` applies to an absent capability. Reporting the first as ``ok``
        would be the bug: the state is indistinguishable from a deliberate one *from here*, and
        the answer to an ambiguous state that is expensive to be wrong about is to report it,
        not to guess which one it is. An installation that has chosen it excludes the check by
        ``name``, which is what ``name`` is for.

        **Never ``failing``, on the reading :meth:`_connectors_check` gives.** Nothing stored is
        damaged, nothing is lost, and every unscoped query works; what is true is that a whole
        surface of the product answers refusals. That is a thing to act on rather than a fault
        to repair.
        """
        try:
            store = await self._backend.organization()
            documents = await self._backend.documents()
            collections = await store.list_collections()
            total = await documents.count_documents()
            # One count over the complement of the membership clause, not a walk. `doctor` is
            # run to read a sentence, and `collection_orphans` — the operation that answers this
            # question in order to *delete* the answer — asks `collections_for` per document,
            # which is a query per collection per document.
            uncollected = await store.count_uncollected()
        except Exception as exc:  # noqa: BLE001 - the exception is the diagnosis
            return r.Check(
                name="collection-membership",
                state="unknown",
                detail=f"the corpus could not be examined: {type(exc).__name__}: {exc}",
                facts={"error_type": type(exc).__name__},
            )
        # Reconciled rather than reported raw, on :meth:`_placement`'s grounds: these are three
        # statements with no lock across them, and a document indexed between the two counts
        # leaves `uncollected` above `total`. The sentences below would then read "3 of 2
        # document(s)", and an impossible number in the output an operator pastes into an issue
        # costs more than one figure being a moment stale in a race nobody will see. Taking a
        # lock to make a diagnostic self-consistent would be the tail wagging the dog.
        uncollected = min(uncollected, total)
        facts: dict[str, JsonValue] = {
            "documents": total,
            "collections": len(collections),
            "uncollected": uncollected,
        }
        if not total:
            return r.Check(
                name="collection-membership",
                state="ok",
                detail=f"nothing is indexed, so nothing is outside a collection "
                f"({len(collections)} collection(s) defined)",
                facts=facts,
            )
        if not collections:
            return r.Check(
                name="collection-membership",
                state="degraded",
                detail=(
                    f"this workspace holds {total} document(s) and no collections at all, so "
                    f"every collection-scoped search refuses rather than running and nothing "
                    f"else reports it. That is the correct state for a corpus nobody organizes "
                    f"by collection, and it is also what a document store rebuilt or restored "
                    f"without its collections looks like — the two are indistinguishable from "
                    f"here, which is why this is reported rather than judged. List what should "
                    f"be there; `manicule collection create <name> --uri-prefix <path>` puts a "
                    f"rule back, and the documents join it without being re-indexed."
                ),
                facts=facts,
                remedy="manicule collection list",
            )
        if not uncollected:
            return r.Check(
                name="collection-membership",
                state="ok",
                detail=f"every one of {total} document(s) is held by at least one of "
                f"{len(collections)} collection(s)",
                facts=facts,
            )
        return r.Check(
            name="collection-membership",
            state="ok",
            detail=(
                f"{uncollected} of {total} document(s) belong to none of this workspace's "
                f"{len(collections)} collection(s), so a scoped search reaches less of the "
                f"corpus than an unscoped one. Ordinary where collections are partial and "
                f"deliberate; `manicule collection orphans` names the documents, and reports "
                f"rather than removes unless asked to."
            ),
            facts=facts,
        )

    async def _connectors_check(self) -> r.Check:
        """Documents filed under a connector *type* while an instance of that type is configured.

        Before #94, ``Connector.name`` was the component name, so ``[connectors.team-handbook]``
        stored ``source = "confluence-snapshot"``. It is now the instance name — which changes
        what ``document_id(workspace_id, source, source_id)`` derives from, for exactly those
        corpora. This is the check that tells an operator before their next sync does.

        **``degraded``, not ``failing``, and the distinction is deliberate.** Nothing is broken:
        the documents are indexed, searchable and correctly cited, and every query over them
        works. What is true is that their identity is about to change, which is a thing to act on
        rather than a fault to repair — the same reading the vocabulary check applies to a
        capability that is absent rather than damaged. ``failing`` would be defensible if a
        silent overwrite had *already* happened, but that requires two instances of one type to
        have both synced, which the pre-#94 code made impossible: they shared one global root and
        therefore one document set. So the damage this warns about is prospective, and
        ``degraded`` says so.

        **The remedy named here is one that has been run.** Reconciliation is deliberately not
        offered as a way to clear these. ``manicule connector reconcile`` enumerates one *instance*
        and diffs the documents filed under that instance's name; the documents this check finds
        are filed under the connector *type's* name, which no instance's inventory contains, so
        a pass would neither find nor remove them.
        """
        configured = self.settings.connectors
        if not configured:
            return r.Check(
                name="connectors",
                state="ok",
                detail="no sources configured",
                facts={"affected": []},
            )
        # Only an instance whose name differs from its type moves. `[connectors.filesystem]
        # type = "filesystem"` stored `source = "filesystem"` before and stores it now, so its
        # documents keep their ids and reporting it would be a warning about nothing.
        renamed = {
            settings.type: name
            for name, settings in sorted(configured.items())
            if name != settings.type
        }
        if not renamed:
            return r.Check(
                name="connectors",
                state="ok",
                detail="every configured source is named after its own type, so no document "
                "identity depends on the change in #94",
                facts={"affected": []},
            )
        try:
            store = await self._backend.documents()
            stale = {
                type_name: count
                for type_name in renamed
                if (count := await store.count_documents(source=type_name))
            }
        except Exception as exc:  # noqa: BLE001 - the exception is the diagnosis
            return r.Check(
                name="connectors",
                state="unknown",
                detail=f"the corpus could not be examined: {type(exc).__name__}: {exc}",
                facts={"error_type": type(exc).__name__},
            )
        if not stale:
            return r.Check(
                name="connectors",
                state="ok",
                detail="no documents are filed under a connector type name",
                facts={"affected": []},
            )
        listed = ", ".join(
            f"{name!r} ({count} document(s))" for name, count in sorted(stale.items())
        )
        instances = ", ".join(f"{renamed[name]!r}" for name in sorted(stale))
        first = sorted(stale)[0]
        return r.Check(
            name="connectors",
            state="degraded",
            detail=(
                f"{listed} are filed under a connector *type* name, while the source(s) "
                f"configured for those types are named {instances}. manicule now records a "
                f"document's source as the configured instance, so the next sync will index "
                f"these pages again under new ids and leave the existing rows behind — the "
                f"corpus will appear to have doubled, and nothing will report an error. "
                f"Inspect them with `manicule document list --source {first}`, and remove each "
                f"with `manicule document delete <id>` before or after re-syncing. `connector "
                f"reconcile` does not reach them: it only compares documents filed under an "
                f"instance's own name."
            ),
            facts=cast(
                "dict[str, JsonValue]",
                {
                    "affected": sorted(stale),
                    "documents": sum(stale.values()),
                    "instances": sorted(renamed[name] for name in stale),
                },
            ),
            # Populated for the same reason `facts` is: `detail` is a sentence, and a surface
            # that wants to offer the action should not have to find it inside one. The
            # permissions check sets both and this is the other check with a command to give.
            remedy=f"manicule document list --source {first}",
        )

    async def _reconciliation_checks(self) -> tuple[r.Check, r.Check]:
        """``reconciliation-overdue`` and ``reconciliation-proposals``, from one read.

        Both names are contracts a monitor selects on. They are two checks rather than one
        because they need different people: an overdue pass wants a server running (or a
        command typed), and a waiting proposal wants somebody to look at a source and answer.
        A single check reporting either would make the cheaper problem hide the dearer one.

        Counts and connector *names* only. A connector's name is configuration the operator
        wrote; the ids of the documents a proposal would delete are not here and never were.
        """
        try:
            standings = {
                name: await self._reconciliation_standing(name)
                for name, configured in sorted(self.settings.connectors.items())
                if configured.enabled
            }
        except Exception as exc:  # noqa: BLE001 - the exception is the diagnosis
            detail = f"the corpus could not be examined: {type(exc).__name__}: {exc}"
            facts: dict[str, JsonValue] = {"error_type": type(exc).__name__}
            return (
                r.Check(name="reconciliation-overdue", state="unknown", detail=detail, facts=facts),
                r.Check(
                    name="reconciliation-proposals", state="unknown", detail=detail, facts=facts
                ),
            )
        return self._overdue_check(standings), self._proposals_check(standings)

    def _overdue_check(self, standings: dict[str, ReconciliationStanding]) -> r.Check:
        """Which enabled connectors have gone more than twice their interval unreconciled."""
        overdue = {
            name: state
            for name, state in standings.items()
            if state.overdue(interval_s=self.reconcile_interval_s(name))
        }
        if not overdue:
            return r.Check(
                name="reconciliation-overdue",
                state="ok",
                detail=(
                    "deletion detection is keeping up for every enabled source that holds documents"
                    if standings
                    else "no enabled sources configured"
                ),
                facts={"overdue": []},
            )
        listed = ", ".join(
            f"{name!r} ({_last_pass(state)}, every {self.reconcile_interval_s(name):g}s)"
            for name, state in overdue.items()
        )
        first = next(iter(overdue))
        return r.Check(
            name="reconciliation-overdue",
            state="degraded",
            detail=(
                f"deletion detection is more than twice its interval late for {listed}. "
                f"Until a pass runs, a document deleted at its source stays searchable here. "
                f"A running `manicule serve` does this on its own; otherwise run "
                f"`manicule connector reconcile {first}`."
            ),
            facts=cast(
                "dict[str, JsonValue]",
                {"overdue": sorted(overdue), "count": len(overdue)},
            ),
            remedy=f"manicule connector reconcile {first}",
        )

    def _proposals_check(self, standings: dict[str, ReconciliationStanding]) -> r.Check:
        """Which connectors have a deletion the ceiling refused, waiting for a person."""
        waiting = {name: state for name, state in standings.items() if state.proposal_pending}
        if not waiting:
            return r.Check(
                name="reconciliation-proposals",
                state="ok",
                detail="no deletion proposal is waiting for confirmation",
                facts={"waiting": [], "missing": 0},
            )
        listed = ", ".join(
            f"{name!r} ({state.proposal_missing} of {state.proposal_live} live document(s))"
            for name, state in waiting.items()
        )
        first = next(iter(waiting))
        return r.Check(
            name="reconciliation-proposals",
            state="degraded",
            detail=(
                f"deletion proposals above the ceiling are waiting: {listed}. Nothing has been "
                f"deleted and the documents stay searchable. If the source really lost them, "
                f"`manicule connector reconcile {first} --confirm` deletes exactly those; if the "
                f"source is what is wrong, `--discard` keeps them. `manicule connector list` "
                f"shows the counts."
            ),
            facts=cast(
                "dict[str, JsonValue]",
                {
                    "waiting": sorted(waiting),
                    "missing": sum(state.proposal_missing for state in waiting.values()),
                },
            ),
            remedy="manicule connector list",
        )

    async def _gmail_credential_check(self) -> r.Check:
        """Whether every Gmail source has a credential that works for the mailbox it names.

        **Asks Google, which is why it is its own check.** A revoked grant is invisible in
        configuration: the variables are set and the file validates. The only way to know is to
        spend one refresh, and a mailbox pinned to the wrong account shows only at the first
        ``users.getProfile``. So for each enabled Gmail source this resolves the credential,
        refreshes it and compares the mailbox it reads with the configured ``account`` — the same
        :meth:`~manicule.connectors.credentials.RefreshTokenCredential.confirm_mailbox` the
        connector runs before it is handed out (``docs/connectors/gmail.md`` §1.2, §1.4), so what
        this reports is what the next sync would meet.

        **Named ``gmail-credential`` and not ``sessions`` or ``connectors``** because it answers a
        different question from each. ``sessions`` is what the server holds in memory; this is
        what a secret store holds. ``connectors`` is whether a source has run; this runs nothing.
        Monitors select on a name, and one that meant two things would watch the wrong one.

        **States.** ``failing`` when the next sync would stop on a credential: a secret that is
        absent, a grant that is revoked, an OAuth client Google rejects, or a token that belongs to
        another mailbox. ``degraded`` when Google could not be asked, which says nothing about the
        credential. Neither the detail nor the facts carries an address, a token or a secret —
        they carry source names and fixed outcome words, because ``doctor`` output is read by more
        people than the mailbox is.
        """
        from manicule.connectors.config import GMAIL_CONNECTOR_NAME  # noqa: PLC0415

        # Options over the type's global defaults, as the container merges them: a `client_id`
        # set under `plugins.config."connector.gmail"` is in force for the connector, so a check
        # reading only the instance's own options would skip a source the factory would build.
        defaults = self.settings.component_config("connector", GMAIL_CONNECTOR_NAME)
        sources = sorted(
            (name, {**defaults, **configured.options})
            for name, configured in self.settings.connectors.items()
            if configured.type == GMAIL_CONNECTOR_NAME and configured.enabled
        )
        # Concurrently: each source can wait out Google's timeout twice, and a deployment with
        # several would otherwise hold `doctor` for the sum of them.
        found = await asyncio.gather(
            *(_observed_gmail_outcome(name, options) for name, options in sources)
        )
        outcomes = {name: word for (name, _), (word, _) in zip(sources, found, strict=True)}
        age = max((seen for _, seen in found), default=0.0)
        fresh = age == 0.0

        # The same two facts the `component:*` checks carry (`runtime.py`): a result reused from
        # a moment ago says how old it is, instead of presenting an old green as a new one.
        facts = cast(
            "dict[str, JsonValue]",
            {
                "sources": dict(sorted(outcomes.items())),
                "observed_seconds_ago": round(age, 3),
                "freshly_measured": fresh,
            },
        )
        stale = "" if fresh else f" (observed {age:.0f}s ago)"
        if not outcomes:
            return r.Check(
                name="gmail-credential",
                state="ok",
                detail="no enabled source reads a Gmail mailbox",
                facts=facts,
            )
        broken = {name: why for name, why in sorted(outcomes.items()) if why != "ok"}
        if not broken:
            return r.Check(
                name="gmail-credential",
                state="ok",
                detail=(
                    f"{_listed(outcomes)} refresh(es) a Gmail access token and read the "
                    f"configured mailbox{stale}"
                ),
                facts=facts,
            )
        first, why = next(iter(broken.items()))
        sentences = {
            "invalid_options": "has options that do not validate",
            "dependency_missing": "cannot run because the HTTP client is not installed",
            "missing_secret": (
                "has no client secret or refresh token in its configuration or environment"
            ),
            "different_mailbox": "holds a credential for a different mailbox than its account",
            "grant_revoked": "has a refresh token Google no longer honors",
            "credential_rejected": "was refused by Google (the OAuth client or the grant)",
            "unreachable": "could not be checked because Google did not answer",
        }
        problems = "; ".join(f"{name!r} {sentences[reason]}" for name, reason in broken.items())
        only_unreachable = all(reason == "unreachable" for reason in broken.values())
        if why == "dependency_missing":
            remedy = "pip install 'manicule[connectors]'"
        elif why == "invalid_options":
            remedy = (
                "fix the source's options: account and client_id are required, and a key "
                "the connector does not define is refused (docs/connectors/gmail.md §1.3)"
            )
        elif why == "missing_secret":
            remedy = (
                "set client_secret and refresh_token, or the variables named in the source's "
                "options (docs/connectors/gmail.md §1.3)"
            )
        elif why == "unreachable":
            remedy = "check the machine can reach Google, then run `manicule doctor` again"
        else:
            remedy = (
                f"run `manicule connector login {first}` as the account it is configured for, "
                f"then supply the token it writes as the source's refresh_token "
                f"(docs/connectors/gmail.md §1.3)"
            )
        return r.Check(
            name="gmail-credential",
            state="degraded" if only_unreachable else "failing",
            detail=f"{problems}. Nothing was read from any mailbox.{stale}",
            facts=facts,
            remedy=remedy,
        )

    async def _outlook_credential_check(self) -> r.Check:
        """Whether every Outlook source has a credential that works for the mailbox it names.

        The counterpart of ``gmail-credential`` and for the same reasons (see that check): a
        revoked grant is invisible in configuration, so for each enabled Outlook source this
        resolves the credential, refreshes it and compares the mailbox it reads with the
        configured ``account``: the same
        :meth:`~manicule.connectors.outlook_auth.OutlookCredential.confirm_mailbox` the connector
        runs before it is handed out (``docs/connectors/outlook.md`` §1.2, §1.4).

        **Its name is a contract**, as every check's is: monitors select on it.

        **States.** ``failing`` when the next sync would stop on a credential: a token that is
        absent, a grant that is revoked or now needs an interactive step, an app registration
        Microsoft rejects, or a token for another mailbox. ``degraded`` when Microsoft could not
        be asked, which says nothing about the credential. Neither the detail nor the facts
        carries an address, a token or a secret: only source names and fixed outcome words.
        """
        from manicule.connectors.outlook_config import OUTLOOK_CONNECTOR_NAME  # noqa: PLC0415

        defaults = self.settings.component_config("connector", OUTLOOK_CONNECTOR_NAME)
        sources = sorted(
            (name, {**defaults, **configured.options})
            for name, configured in self.settings.connectors.items()
            if configured.type == OUTLOOK_CONNECTOR_NAME and configured.enabled
        )
        found = await asyncio.gather(
            *(_observed_outlook_outcome(name, options) for name, options in sources)
        )
        outcomes = {name: word for (name, _), (word, _) in zip(sources, found, strict=True)}
        age = max((seen for _, seen in found), default=0.0)
        fresh = age == 0.0
        facts = cast(
            "dict[str, JsonValue]",
            {
                "sources": dict(sorted(outcomes.items())),
                "observed_seconds_ago": round(age, 3),
                "freshly_measured": fresh,
            },
        )
        stale = "" if fresh else f" (observed {age:.0f}s ago)"
        if not outcomes:
            return r.Check(
                name="outlook-credential",
                state="ok",
                detail="no enabled source reads an Outlook mailbox",
                facts=facts,
            )
        broken = {name: why for name, why in sorted(outcomes.items()) if why != "ok"}
        if not broken:
            return r.Check(
                name="outlook-credential",
                state="ok",
                detail=(
                    f"{_listed(outcomes)} refresh(es) a Graph access token and read the "
                    f"configured mailbox{stale}"
                ),
                facts=facts,
            )
        first, why = next(iter(broken.items()))
        sentences = {
            "invalid_options": "has options that do not validate",
            "dependency_missing": "cannot run because the HTTP client is not installed",
            "missing_secret": "has no refresh token in its configuration, file or environment",
            "different_mailbox": "holds a credential for a different mailbox than its account",
            "grant_revoked": "has a refresh token Microsoft no longer honors",
            "credential_rejected": "was refused by Microsoft (the app registration or the grant)",
            "unreachable": "could not be checked because Microsoft did not answer",
            "token_not_persisted": (
                "has no refresh_token_file, so a rotated refresh token is lost when the process "
                "stops and the stored one expires on its original clock"
            ),
            "token_file_unwritable": (
                "names a refresh_token_file whose directory cannot be written, so a rotated "
                "refresh token cannot be kept and the stored one expires on its original clock"
            ),
        }
        problems = "; ".join(f"{name!r} {sentences[reason]}" for name, reason in broken.items())
        only_unreachable = all(
            reason in {"unreachable", "token_not_persisted", "token_file_unwritable"}
            for reason in broken.values()
        )
        if why == "dependency_missing":
            remedy = "pip install 'manicule[connectors]'"
        elif why in {"token_not_persisted", "token_file_unwritable"}:
            remedy = (
                "give the source a refresh_token_file in a directory the server can write (a "
                "Kubernetes Secret volume is read-only: mount a writable volume for the token), "
                "then run `manicule connector login` into it (docs/connectors/outlook.md §1.2)"
            )
        elif why == "invalid_options":
            remedy = (
                "fix the source's options: account, tenant_id and client_id are required, and a "
                "key the connector does not define is refused (docs/connectors/outlook.md §1.3)"
            )
        elif why == "missing_secret":
            remedy = (
                "set refresh_token, refresh_token_file or the variable named in the source's "
                "options (docs/connectors/outlook.md §1.3)"
            )
        elif why == "unreachable":
            remedy = "check the machine can reach Microsoft, then run `manicule doctor` again"
        else:
            remedy = (
                f"run `manicule connector login {first}` as the account it is configured for, "
                f"then supply the token it writes as the source's refresh_token_file "
                f"(docs/connectors/outlook.md §1.3)"
            )
        return r.Check(
            name="outlook-credential",
            state="degraded" if only_unreachable else "failing",
            detail=f"{problems}. Nothing was read from any mailbox.{stale}",
            facts=facts,
            remedy=remedy,
        )

    async def _sessions_check(self) -> r.Check:
        """Whether the server holds a Confluence session for every source that needs one.

        **The check a restart makes necessary.** A session lives in the server's memory and
        nowhere else, so launchd restarting the process — a crash, a logout, a reboot — ends every
        one of them, and the next scheduled sync fails to authenticate at whatever hour the
        schedule comes round. Before this, the only trace of that was a line on the server's
        stderr; ``doctor`` reported a healthy installation, because from every angle it looked at,
        it was one.

        **It asks the server rather than answering for itself, and that is the whole difficulty.**
        ``manicule doctor`` runs in the process somebody typed it in — the operation is read-only,
        so it takes no lock and is not proxied — and that process holds no sessions and never
        will. Reading its own vault would report "no session" always: alarming, never
        informative, and quickly ignored. So the question goes over the control socket to the
        process that has the answer.

        Except when this *is* that process. Served manicule answers ``doctor`` over MCP and over
        the HTTP route, and there the vault in front of it is the one the syncs read, so it is
        read directly. The two are told apart by which vault holds something, which needs no flag
        and no second source of truth: nothing but a server ever holds a session, so a non-empty
        vault means this process is the server. A *server holding none* — the case this check is
        for — falls through to the socket and is answered, correctly, by itself.

        Four states, and none of them is ``failing``: nothing is broken, and a corpus that syncs
        by token or by filesystem is unaffected. A session that has to be re-taken is a thing to
        do rather than a fault to repair, which is the reading
        :meth:`_connectors_check` applies for the same reason.
        """
        from manicule.connectors.config import (  # noqa: PLC0415 - no HTTP stack at import
            CONNECTOR_NAME,
            AuthMethod,
            ConfluenceConfig,
        )
        from manicule.connectors.sessions import authority_key, default_store  # noqa: PLC0415

        wanted: dict[str, str] = {}
        for name, configured in sorted(self.settings.connectors.items()):
            if configured.type != CONNECTOR_NAME or not configured.enabled:
                continue
            try:
                config = ConfluenceConfig.model_validate(configured.options)
            except ValidationError:
                # Configuration that will not validate is `_configuration_check`'s finding and
                # not this one's. Reporting it twice, in different words, sends an operator to
                # fix a session for a source whose real problem is a setting.
                continue
            if config.auth_method is AuthMethod.BROWSER_SESSION:
                wanted[name] = authority_key(config.base_url)
        if not wanted:
            return r.Check(
                name="sessions",
                state="ok",
                detail="no configured source authenticates with a Confluence browser session",
                facts={"sources": []},
            )

        held = default_store().holding()
        where = "this process, which holds them"
        if not held:
            asked = await self._sessions_from_the_server()
            if asked is None:
                return r.Check(
                    name="sessions",
                    state="degraded",
                    detail=(
                        f"{_listed(wanted)} authenticate(s) with a Confluence browser session, "
                        f"and no manicule server is running to hold one. Nothing is synced on a "
                        f"schedule while there is no server. Start one with `manicule serve`, "
                        f"then sign in with "
                        f"`manicule connector login {sorted(wanted)[0]} --browser`."
                    ),
                    facts=cast(
                        "dict[str, JsonValue]",
                        {"sources": sorted(wanted), "held": [], "server": False},
                    ),
                    remedy="manicule serve",
                )
            held, where = asked, "the running server, over its control socket"

        missing = sorted(name for name, key in wanted.items() if key not in held)
        facts = cast(
            "dict[str, JsonValue]",
            {
                "sources": sorted(wanted),
                # The instances a session is held for, and never a cookie: this is the fact a
                # machine reading `--json` wants, and the account is in `detail` for the person
                # who wants to know *whose* session is signed in.
                "held": sorted(held),
                "missing": missing,
                "server": True,
                "read_from": where,
            },
        )
        if missing:
            first = missing[0]
            return r.Check(
                name="sessions",
                state="degraded",
                detail=(
                    f"the manicule server holds no Confluence session for {_listed(missing)}, so "
                    f"the next scheduled sync of {'it' if len(missing) == 1 else 'each'} stops "
                    f"without contacting the instance. This is what a restart looks like — "
                    f"sessions live in the "
                    f"server's memory and do not survive one — rather than a fault, and it is "
                    f"not an outage at the instance: nothing has been asked of it. Sign in again "
                    f"with `manicule connector login {first} --browser`; manicule never asks for "
                    f"the password and never sees it."
                ),
                facts=facts,
                remedy=f"manicule connector login {first} --browser",
            )
        signed_in = ", ".join(
            f"{name} as {held[key] or 'an unnamed account'}" for name, key in sorted(wanted.items())
        )
        return r.Check(
            name="sessions",
            state="ok",
            detail=f"a Confluence session is held for {signed_in}, read from {where}",
            facts=facts,
        )

    async def _sessions_from_the_server(self) -> dict[str, str] | None:
        """What the running server says it is holding, or ``None`` when there is no server.

        Every failure reaching a socket reads as "no server", and that is deliberate rather than
        swallowed: a socket that is there and unusable, a server one version behind that does not
        know the frame, a connection that dies — the operator's next step in all of them is the
        same as for a server that is not running, and ``manicule connector sync`` already reports
        the unusable-socket case in its own words with its own remedy. A diagnostic producing
        four sentences here would be four sentences for one thing to do.
        """
        from manicule.app import control  # noqa: PLC0415 - only this check crosses the socket

        try:
            path = control.socket_path(self.settings.data_dir)
            if not control.is_serving(path):
                return None
            answered = await control.connect(path, control.Held(), on_progress=_ignored)
        except (ManiculeError, ValueError, OSError):
            return None
        data = answered.get("data")
        if not answered.get("ok") or not isinstance(data, dict):
            return None
        rows = data.get("held")
        if not isinstance(rows, list):
            return None
        held: dict[str, str] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            base_url = row.get("base_url")
            if isinstance(base_url, str):
                held[base_url] = _text(row.get("account"))
        return held

    async def _security_alerts_check(self) -> r.Check:
        """Whether any recorded security alert is still waiting for a person to look at it.

        ``degraded``, not ``failing``: an alert names a pattern worth attention, not evidence
        that this installation is broken — the corpus and every check above this one can be
        perfectly healthy while an address hammers authentication. The remedy names the exact
        commands to review and clear it, on the rule every other remedy here follows.
        """
        try:
            store = await self._backend.security_alerts()
            _rows, total = await store.list_alerts(unacknowledged_only=True, limit=1, offset=0)
        except Exception as exc:  # noqa: BLE001 - the exception is the diagnosis
            # `doctor` is run when storage is broken; one check that cannot read must report
            # that, not take every other check's answer down with it.
            return r.Check(
                name="security_alerts",
                state="unknown",
                detail=f"security alerts could not be read: {type(exc).__name__}: {exc}",
                facts={"error_type": type(exc).__name__},
            )
        if total == 0:
            return r.Check(
                name="security_alerts",
                state="ok",
                detail="no unacknowledged security alerts",
                facts={"unacknowledged": 0},
            )
        return r.Check(
            name="security_alerts",
            state="degraded",
            detail=f"{total} unacknowledged security alert(s)",
            facts={"unacknowledged": total},
            remedy="manicule auth alerts; manicule auth ack-alert <id>",
        )

    async def _document_identity_check(self) -> r.Check:
        """Documents keyed on where they sit while the file beside them declares a page id.

        A local file's identity used to be its resolved path, always. It is now the ``source_id``
        a :mod:`~manicule.connectors.sidecar` manifest declares, where one does — so that a mirror
        reorganized from by-space to by-tree updates its pages instead of replacing every one of
        them with a new document. Documents ingested before that keep the old identity until the
        next sync, and the next sync moves them. This is the dry run that says so first.

        **It is a stronger position than #98's and the difference is worth stating.** That change
        had nothing in the database recording which connector instance a row came from, so a
        migration would have had to guess and none shipped. Here the mapping is a fact already
        stored: ``documents.source_id`` holds the old identity and the provenance record's own
        ``source_id`` holds the new one, written by the same fetch, for exactly the rows that
        move and no others. Every field below is read rather than estimated.

        **Chunks and vectors cannot be reused, and not only because the ids move.** ``chunk_id``
        derives from ``document_id``, so every chunk id changes — but even re-keyed they would be
        wrong, because the documents whose identity moves are precisely the documents whose
        *parse* changes: an enriched export stops going through the HTML parser and starts going
        through the storage parser, which produces different blocks and therefore different text.
        The re-embedding is unavoidable, so a migration would buy the curation rather than the
        compute, and this check says that plainly rather than implying a cheaper option exists.

        **``degraded``, not ``failing``**, on #98's reading: the documents are indexed, searchable
        and correctly cited, and every query over them works. What is true is that their identity
        is about to change.
        """
        try:
            store = await self._backend.documents()
            # `list_documents` rather than `select_documents`: this is the read every surface
            # uses, so the check runs against the same scoping and the same workspace filter a
            # listing does. The repair selector is a different surface with different predicates
            # and none of them is the one being asked about here.
            documents = await store.list_documents(limit=_IDENTITY_SCAN)
        except Exception as exc:  # noqa: BLE001 - the exception is the diagnosis
            return r.Check(
                name="document-identity",
                state="unknown",
                detail=f"the corpus could not be examined: {type(exc).__name__}: {exc}",
                facts={"error_type": type(exc).__name__},
            )
        # What identities are actually in use, so that a page-keyed document is recognized as the
        # twin of the path-keyed one beside it rather than as an unrelated row.
        claimed = {document.source_id for document in documents}
        moving = [
            document
            for document in documents
            if (declared := _declared(document))
            and declared != document.source_id
            and not _identity_deliberately_unapplied(document, claimed=claimed)
        ]
        if not moving:
            return r.Check(
                name="document-identity",
                state="ok",
                detail=(
                    "no documents are indexed, so no identity can be about to change"
                    if not documents
                    # "None affected" and "none looked at past ten thousand" are different
                    # answers, and a check that gave the first when it meant the second would be
                    # a clean bill of health for a corpus nobody examined.
                    else "every document is already keyed on the identity its source declares"
                    if len(documents) < _IDENTITY_SCAN
                    else f"the first {_IDENTITY_SCAN} documents are already keyed on the "
                    f"identity their sources declare"
                ),
                # `truncated` on the ok path as well as the degraded one. The prose above already
                # distinguishes "none" from "none in the first ten thousand"; a caller reading
                # `facts` got `affected: 0` and no way to tell which sentence produced it.
                facts={
                    "affected": 0,
                    "examined": len(documents),
                    "truncated": len(documents) >= _IDENTITY_SCAN,
                },
            )
        first = moving[0]
        return r.Check(
            name="document-identity",
            state="degraded",
            detail=(
                f"{len(moving)} document(s) are still keyed on their file's path while the "
                f"manifest beside each one declares an identity of its own — {first.source_id!r} "
                f"declares {first.provenance.source.source_id!r}. "  # pyright: ignore[reportOptionalMemberAccess]
                f"Documents ingested before the identity change are re-keyed in place when this "
                f"database migrates, taking their chunks, versions, glossary entries, collection "
                f"membership and tags with them. These were left alone because their declared "
                f"identity is already held by another document, and moving onto an occupied key "
                f"would overwrite a row nothing can restore. Two rows now stand for one page and "
                f"the path-keyed one will never update, by whichever of two routes it got here: "
                f"where two files declare one id, each is re-indexed under its own path on every "
                f"sync; where a manifest applied the identity after the page had already been "
                f"indexed, the path-keyed row stops being discovered at all, so no sync refreshes "
                f"it and no sync removes it. Nothing is lost meanwhile — both are "
                f"indexed, searchable and correctly cited. Compare them with "
                f"`manicule document list --source {first.source}`, remove whichever is the "
                f"stale copy with `manicule document delete <id>`, or correct the manifest that "
                f"declares the wrong page id and sync again. There is no bulk remedy for this "
                f"and none is implied"
                # The list below is capped, and the cap is stated *here* rather than left to be
                # inferred from a length. `affected` and `len(documents)` disagreeing is how a
                # script that iterated the sample deletes some of the corpus and reports success
                # — the `documents` array is the only machine-readable enumeration this check
                # offers, so a caller has to be told when it is not the whole of it.
                + (
                    # `--limit` is named because it is not optional in practice: the listing
                    # defaults to 50, and a corpus with this many affected rows has more than
                    # that. Emitting the command without it was this message's own first draft,
                    # and running it returned 50 of 80 rows and 10 of 40 affected — the same
                    # class of untrue instruction the sidecar remediation was fixed for.
                    f". Listed below: {min(len(moving), _IDENTITY_SAMPLE)} of {len(moving)}. This "
                    f"diagnostic is a sample; `manicule document list --source {first.source} "
                    f"--limit {max(len(documents) * 2, 100)} --json` lists the corpus itself, and "
                    f"the affected rows are the ones whose provenance source_id differs from "
                    f"their source_id. Raise --limit past your corpus size — it defaults to 50"
                    if len(moving) > _IDENTITY_SAMPLE
                    else ""
                )
                + (
                    # Ordering, not remediation. At export scale this state is reached one row
                    # per page, and per-document removal is what there is; the cheap fix is to
                    # not arrive here, which is a thing to say before the next corpus rather than
                    # after this one.
                    ". Converting an export *before* its first sync avoids this entirely: the "
                    "manifest is read at the first discovery and no path-keyed row is ever "
                    "created"
                    if _sidecar_ordering_would_have_helped(moving)
                    else ""
                )
                + "."
            ),
            facts=cast(
                "dict[str, JsonValue]",
                {
                    "affected": len(moving),
                    "listed": min(len(moving), _IDENTITY_SAMPLE),
                    "examined": len(documents),
                    "truncated": len(documents) >= _IDENTITY_SCAN,
                    "chunks_reusable": False,
                    "vectors_reusable": False,
                    "citations_change": True,
                    "documents": [
                        {
                            "source": document.source,
                            "old_source_id": document.source_id,
                            "old_document_id": document.id,
                            "new_source_id": document.provenance.source.source_id,  # pyright: ignore[reportOptionalMemberAccess]
                            "new_document_id": document_id_of(
                                self.settings.workspace,
                                document.source,
                                document.provenance.source.source_id,  # pyright: ignore[reportOptionalMemberAccess]
                            ),
                            "uri": document.uri,
                        }
                        # Bounded, and the bound is named in `affected` rather than hidden: a
                        # corpus of ten thousand mirrored pages would otherwise put ten thousand
                        # rows into a diagnostic somebody runs to read a sentence.
                        for document in moving[:_IDENTITY_SAMPLE]
                    ],
                },
            ),
            remedy=f"manicule document list --source {first.source}",
        )

    async def _extractable_text_check(self) -> r.Check:
        """Sources whose documents are mostly text nothing could read out of them.

        **The mechanism that makes an out-of-scope decision revisitable rather than forgotten.**
        ``no_extractable_text`` is a first-class status precisely so that a document with nothing
        readable in it is visible rather than indexed as an empty success
        (``docs/parsing.md`` §6.5), and a handful of them is ordinary — a spacer image, a blank
        page. A *share* of them is a different fact: past a few per cent the likely explanation
        is that the corpus is scanned, and the answer to a scanned corpus is OCR, which manicule
        does not do ([#23](https://github.com/mgd43b/manicule/issues/23)).

        So this is the trigger that ticket names, and the reason it is a check rather than a note
        in a document: nobody reads a document to discover that the thing they are looking at is
        the thing it describes. ``degraded`` rather than ``failing`` because nothing is damaged —
        the documents are stored, correctly, with the right status, and are selectable for
        re-parse the day an engine exists. What is absent is a capability.

        Counted in the database per source rather than by walking the corpus, so a large index
        costs two counts per configured connector.
        """
        try:
            store = await self._backend.documents()
            sources = sorted(self.settings.connectors)
            # Gathered rather than awaited one at a time: the counts are independent, and a
            # comprehension full of `await` turns an installation's connector count into that
            # many serialized round trips for a check whose whole output is one sentence.
            counted = await asyncio.gather(
                *(
                    asyncio.gather(
                        store.count_documents(source=source),
                        store.count_documents(
                            source=source, statuses=(DocumentStatus.NO_EXTRACTABLE_TEXT,)
                        ),
                    )
                    for source in sources
                )
            )
            measured = {
                source: (empty, total)
                for source, (total, empty) in zip(sources, counted, strict=True)
                if total
            }
        except Exception as exc:  # noqa: BLE001 - the exception is the diagnosis
            return r.Check(
                name="extractable-text",
                state="unknown",
                detail=f"the corpus could not be examined: {type(exc).__name__}: {exc}",
                facts={"error_type": type(exc).__name__},
            )
        over = {
            source: counts
            for source, counts in measured.items()
            if counts[0] / counts[1] > SCANNED_CORPUS_RATIO
        }
        share: dict[str, JsonValue] = {
            source: round(empty / total, 4) for source, (empty, total) in measured.items()
        }
        if not over:
            return r.Check(
                name="extractable-text",
                state="ok",
                detail=(
                    "no sources are configured, so there is no corpus to measure"
                    if not sources
                    else "every configured source is empty, so there is no corpus to measure"
                    if not measured
                    else "every source yields text from all but a small share of its documents"
                ),
                facts={
                    "sources": len(sources),
                    "measured": len(measured),
                    "threshold": SCANNED_CORPUS_RATIO,
                    "share": share,
                },
            )
        named = ", ".join(
            f"{source} ({empty}/{total})" for source, (empty, total) in sorted(over.items())
        )
        return r.Check(
            name="extractable-text",
            state="degraded",
            detail=(
                f"more than {SCANNED_CORPUS_RATIO:.0%} of the documents in {named} yielded no "
                f"extractable text. A few such documents are ordinary; this many usually means "
                f"the source is scanned, and manicule does not do OCR — so that content is "
                f"stored and not searchable. The documents are kept with their status, so "
                f"nothing is lost and they are selectable for re-parse if that changes."
            ),
            facts={
                "sources": len(sources),
                "measured": len(measured),
                "threshold": SCANNED_CORPUS_RATIO,
                "share": share,
            },
            remedy=(
                f"manicule document list --source {sorted(over)[0]} "
                f"# then read a few: if they are scans, #23 is the ticket"
            ),
        )

    async def _document_content_check(self) -> r.Check:
        """Documents whose identity was repaired and whose stored text has not been rebuilt yet.

        **The window this exists to make visible.** Re-keying a document moves its row; it does
        not re-read the file. So between the migration and the next sync a re-keyed enriched page
        has its correct identity and its *old chunks* — the generic-HTML parse of the wrapper,
        metadata banner and all. The corpus still returns exactly the content this whole change
        exists to keep out of it.

        Deleting the chunks in the migration would be worse: it removes content before its
        replacement exists, and a page that answers nothing is a worse answer than a page that
        answers stalely. So the intermediate state is kept and **stated**, which is the difference
        between a design and a trap. An operator who runs a migration, sees it succeed and stops
        would otherwise have a corpus with the original defect and nothing anywhere saying so.

        **It clears itself.** The migration records the ``content_hash`` it saw, and only for
        documents whose parse actually changes; this compares that against the live column, so the
        moment a sync re-ingests the page with its extracted body the two differ and the finding
        is gone. A document whose parse is unaffected — a mirrored PDF with a manifest — carries
        no marker and is never reported, because it owes nothing.
        """
        try:
            store = await self._backend.documents()
            documents = await store.list_documents(limit=_IDENTITY_SCAN)
        except Exception as exc:  # noqa: BLE001 - the exception is the diagnosis
            return r.Check(
                name="document-content",
                state="unknown",
                detail=f"the corpus could not be examined: {type(exc).__name__}: {exc}",
                facts={"error_type": type(exc).__name__},
            )
        # The same bound the identity check reads, reported the same way. This check is the one
        # that had it nowhere: neither its prose nor its facts said the scan stopped, so a corpus
        # of a million rows reported "no document is serving stale text" having looked at one per
        # cent of it. Both states report it, because a bounded count is bounded whether it came
        # back zero or not.
        truncated = len(documents) >= _IDENTITY_SCAN
        bound = f" among the first {_IDENTITY_SCAN} documents examined" if truncated else ""
        waiting = [document for document in documents if _awaiting_reparse(document)]
        if not waiting:
            return r.Check(
                name="document-content",
                state="ok",
                detail=(
                    "no documents are indexed, so none can be serving text from before their "
                    "identity was repaired"
                    if not documents
                    else f"no document is serving text from before its identity was repaired{bound}"
                ),
                facts={
                    "awaiting_reparse": 0,
                    "examined": len(documents),
                    "truncated": truncated,
                },
            )
        sources = sorted({document.source for document in waiting})
        return r.Check(
            name="document-content",
            state="degraded",
            detail=(
                f"{len(waiting)} document(s){bound} were re-keyed onto the identity their source "
                f"declares and have not been re-read since. Their identity is correct and their "
                f"stored text is not: it is the parse from before the storage body was routed to "
                f"the storage parser, so it still carries the exporter's metadata banner and its "
                f"macros still read as prose. Nothing is broken and nothing is missing — the "
                f"pages are indexed, searchable and correctly cited — but they answer with text "
                f"this build would not produce. Run "
                f"{', '.join(f'`manicule connector sync {name}`' for name in sources)} to rebuild "
                f"it, or `manicule index <path>` for a directory that is not a configured source. "
                f"This clears itself once they are re-read."
            ),
            facts=cast(
                "dict[str, JsonValue]",
                {
                    "awaiting_reparse": len(waiting),
                    "examined": len(documents),
                    "truncated": truncated,
                    "sources": sources,
                    "documents": [
                        {"source": document.source, "source_id": document.source_id}
                        for document in waiting[:_IDENTITY_SAMPLE]
                    ],
                },
            ),
            remedy=f"manicule connector sync {sources[0]}",
        )

    async def _wiki_provenance_check(self) -> r.Check:
        """Live-wiki documents indexed before the connector recorded what the source said.

        **What is missing is one field, and it is the one that cannot be recovered locally.** A
        document ingested before this connector wrote provenance still holds its page id, its
        canonical URI, its fetched version, its media type and its hierarchy — six of the seven
        fields, all of them already in the row. It does not hold ``modified_at``, which was never
        stored anywhere, and which is precisely the field a durable citation needs and a local
        clock must never supply. So the record is not reconstructed here: a partial one, written
        with the timestamp left null, is indistinguishable at every surface from a page whose
        source genuinely reported no modification time. That is a worse outcome than the gap,
        because it is a gap that claims to be an answer.

        **A refetch is therefore required, and a routine sync will not perform one.** An
        unchanged page is unreachable twice over: the watermark means discovery never enumerates
        it, and the version-token comparison means it would skip without a fetch even if it were
        enumerated. ``manicule reindex`` cannot help either — it re-parses retained bytes and
        touches no network. So the honest instruction is a full resync of the source, and this
        check says that rather than implying something cheaper exists.

        **It reports and changes nothing.** ``doctor --fix`` seeds grammars and vocabularies:
        local, cheap, idempotent. Re-fetching a remote wiki is none of those, and arming it from
        a health command is exactly the recrawl-behind-a-routine-operation this repository's
        connector documentation warns against. The count is what an operator needs to decide;
        the decision stays theirs.

        ``degraded`` rather than ``failing``: every one of these documents is indexed,
        searchable and correctly cited from its ordinary fields. What they cannot do is carry a
        claim-level source citation.
        """
        # Local, like every other reference to this module in this file: it is the registered
        # name of the live connector, and importing it eagerly would pull connector
        # configuration into a process that may never sync anything.
        from manicule.connectors.config import CONNECTOR_NAME  # noqa: PLC0415

        live = sorted(
            name
            for name, connector in self.settings.connectors.items()
            if connector.type == CONNECTOR_NAME
        )
        if not live:
            # Plainly, and with no mention of records or migrations. Somebody running `doctor`
            # on an installation that has never pointed at a wiki is not an audience for either.
            return r.Check(
                name="wiki-provenance",
                state="ok",
                detail="no live Confluence source is configured",
            )
        try:
            store = await self._backend.documents()
            documents = await store.list_documents(limit=_IDENTITY_SCAN)
        except Exception as exc:  # noqa: BLE001 - the exception is the diagnosis
            return r.Check(
                name="wiki-provenance",
                state="unknown",
                detail=f"the corpus could not be examined: {type(exc).__name__}: {exc}",
                facts={"error_type": type(exc).__name__},
            )
        # The same bound the identity and content checks read, reported the same way. A count
        # that stopped early and did not say so is a clean bill of health over one per cent of a
        # corpus, and both states report it because bounded is bounded either way.
        truncated = len(documents) >= _IDENTITY_SCAN
        bound = f" among the first {_IDENTITY_SCAN} documents examined" if truncated else ""
        # Only documents carrying **no record at all**. One that carries a stated refusal is a
        # different finding with a different repair — the source declared something a citation
        # will not render — and re-fetching it would produce the same refusal again.
        sources = set(live)
        missing = [
            document
            for document in documents
            if document.source in sources and document.provenance is None
        ]
        if not missing:
            return r.Check(
                name="wiki-provenance",
                state="ok",
                detail=(
                    f"every live Confluence document carries an authoritative source record{bound}"
                ),
                facts=cast(
                    "dict[str, JsonValue]",
                    {"sources": live, "examined": len(documents), "truncated": truncated},
                ),
            )
        affected = sorted({document.source for document in missing})
        return r.Check(
            name="wiki-provenance",
            state="degraded",
            detail=(
                f"{len(missing)} document(s) from {', '.join(affected)} were indexed before this "
                f"connector recorded what the source said about them{bound}. They are searchable "
                f"and correctly cited from their own fields; what they cannot supply is a "
                f"claim-level citation carrying the page's version and modification time. The "
                f"modification time was never stored locally and must not be invented, so these "
                f"pages have to be fetched again. **A routine incremental sync will not do it**: "
                f"the stored watermark means discovery does not enumerate a page nobody has "
                f"edited, and its version token is unchanged, so it would skip without a fetch "
                f"even if it were enumerated. Re-sync {affected[0]} in full."
            ),
            facts=cast(
                "dict[str, JsonValue]",
                {
                    "missing_provenance": len(missing),
                    "sources": affected,
                    "examined": len(documents),
                    "truncated": truncated,
                    "documents": [
                        {"source": document.source, "source_id": document.source_id}
                        for document in missing[:_IDENTITY_SAMPLE]
                    ],
                },
            ),
            remedy=f"resync {affected[0]} in full — see docs/connectors/confluence.md §2.2",
        )

    async def _vector_integrity_check(self) -> r.Check:
        """Whether the stored vectors are still the numbers that were written.

        **Counted, never recomputed.** ``doctor`` is what somebody runs when a machine is
        misbehaving, and a check that hashed every vector in the corpus would make the
        diagnostic itself the slowest thing on the machine. What this reports is coverage — how
        many rows carry a checksum — which is the question an upgrade is asking, and it names
        the command that recomputes for the operator who wants the stronger answer.

        Three states, and the middle one is the reason this check exists at all:

        ``ok``
            Every row carries a checksum, or the backend keeps none and says so.

        ``degraded``
            Rows predating the contract remain. They are readable and correct as far as anything
            here knows; what is true is that nothing has vouched for their numbers. That is a
            thing to finish rather than a fault to repair, which is the same reading the
            connector check applies to a rename that has not happened yet.

        ``failing``
            A point's checksum record was refused, for one of two causes. Counting finds the
            first by reading the two payload fields and no vector: a point carrying only half of
            its record, a checksum without its version or a version without its checksum, which
            nothing can be compared against. A recomputation finds that and the second, numbers
            on disk that no longer match the checksum written beside them. ``status`` and this
            check only count, so the first is the one they can reach; the wording says which
            cause was found rather than claiming a comparison nobody made, and a refusal is
            never rendered as a coverage percentage.
        """
        try:
            maintenance = await self._backend.maintenance()
            coverage = await maintenance.vector_checksum_coverage()
        except Exception as exc:  # noqa: BLE001 - the exception is the diagnosis
            return r.Check(
                name="vector_integrity",
                state="unknown",
                detail=f"the vector store could not be examined: {type(exc).__name__}: {exc}",
                facts={"error_type": type(exc).__name__},
            )
        if coverage is None:
            return r.Check(
                name="vector_integrity",
                state="ok",
                detail=(
                    f"the configured vector store ({self.settings.storage.vector_db}) records "
                    f"no vector checksums, so there is no numerical-integrity coverage to keep"
                ),
                facts={"supported": False},
            )
        # Counts only, on this surface as on every other. No checksum value, no vector
        # component, no chunk id: `doctor --json` is what somebody pastes into an issue.
        facts: dict[str, JsonValue] = {
            "supported": True,
            "rows": coverage.rows,
            "recorded": coverage.recorded,
            "unverified": coverage.unverified,
            "failed": coverage.failed,
            "recomputed": coverage.recomputed,
        }
        if coverage.failed:
            # Two causes reach here and they are not the same finding. Counting reads two payload
            # fields and compares nothing, so what it can report is a point whose record is
            # half written; only a recomputation can say the numbers no longer match. Naming
            # the cause found, rather than the more alarming of the two, keeps the remedy
            # honest: a half-written record is not evidence that any vector changed.
            malformed = coverage.failures.get("malformed", 0)
            mismatched = coverage.failures.get("mismatched", 0)
            other = max(0, coverage.failed - malformed - mismatched)
            causes: list[str] = []
            if malformed:
                shape = (
                    "a checksum record that is not well formed (a checksum or its version "
                    "missing, or a checksum that is not a digest)"
                    if coverage.recomputed
                    else "only half of their checksum record (a checksum with no version, or a "
                    "version with no checksum)"
                )
                causes.append(f"{malformed} carry {shape}, so nothing can be compared")
            if mismatched:
                causes.append(
                    f"{mismatched} no longer match the checksum written beside them: the "
                    f"numbers on disk changed without their checksum changing with them"
                )
            if other:
                causes.append(
                    f"{other} were refused for another reason that "
                    f"`manicule vector-checksum --verify` names"
                )
            return r.Check(
                name="vector_integrity",
                state="failing",
                detail=(
                    f"{coverage.failed} stored vector(s) failed the numerical-integrity check: "
                    f"{'; '.join(causes)}. No identity or fingerprint check can see this."
                ),
                facts=facts,
                remedy="manicule vector-checksum --verify",
            )
        if coverage.unverified:
            return r.Check(
                name="vector_integrity",
                state="degraded",
                detail=(
                    f"{coverage.unverified} of {coverage.rows} stored vector(s) predate vector "
                    f"checksums and carry none. They are readable; nothing has established "
                    f"that their numbers are what was written, and nothing retroactively can. "
                    f"A bounded backfill gives them a checksum from here forward."
                ),
                facts=facts,
                remedy="manicule vector-checksum --yes",
            )
        if not coverage.scanned:
            return r.Check(
                name="vector_integrity",
                state="ok",
                detail="no vectors are stored yet, so there is nothing to cover",
                facts=facts,
            )
        return r.Check(
            name="vector_integrity",
            state="ok",
            detail=(
                f"all {coverage.rows} stored vector(s) carry a checksum. "
                f"`manicule vector-checksum --verify` recomputes them; this counts them."
            ),
            facts=facts,
        )

    async def _vector_backend_check(self) -> r.Check:
        """Whether the live generation pointer means anything to the configured backend.

        ``index_state.vector_table`` holds either a space name or a ``reembed-…`` generation
        pointer, and a generation pointer names a *directory* under the embedded store's root.
        Only the embedded backend has generations, so the pointer surviving a move to another
        backend leaves a corpus whose recorded index identity names something the configured
        store has never heard of.

        ``manicule migrate-vectors`` retargets it, so reaching this means the backend was
        changed without the vectors being moved — which is a legitimate thing to do, and the
        reason this is ``degraded`` rather than ``failing``: search works, the next ingest
        corrects the pointer, and in between every surface that reports which space is live
        reports a directory instead. ``runtime`` refuses a derived reset outright in this
        state, which is the failure an operator otherwise meets first and with less context.
        """
        configured = self.settings.storage.vector_db
        try:
            store = await self._backend.documents()
            pointer = (await store.index_fingerprints()).vector_table
        except Exception as exc:  # noqa: BLE001 - the exception is the diagnosis
            return r.Check(
                name="vector_backend",
                state="unknown",
                detail=f"index state could not be read: {type(exc).__name__}: {exc}",
                facts={"error_type": type(exc).__name__},
            )
        facts: dict[str, JsonValue] = {"vector_db": configured, "vector_table": pointer}
        stranded = (
            pointer is not None
            and pointer.startswith("reembed-")
            and configured != VECTOR_STORE_NAME
        )
        if stranded:
            return r.Check(
                name="vector_backend",
                state="degraded",
                detail=(
                    f"this workspace's live index is recorded as {pointer!r}, which names a "
                    f"generation directory belonging to the embedded store, but "
                    f"storage.vector_db is {configured!r}. The backend was changed without the "
                    f"vectors being carried across, so the recorded identity describes storage "
                    f"the configured backend does not have."
                ),
                facts=facts,
                remedy="manicule migrate-vectors",
            )
        return r.Check(
            name="vector_backend",
            state="ok",
            detail=(
                f"the live index pointer is consistent with the configured vector store "
                f"({configured})."
            ),
            facts=facts,
        )

    async def _legacy_snapshot_migration_check(self) -> r.Check:
        """Whether retained originals from before snapshots existed all have an owner yet.

        The pass runs in the background of a serving process and never gates opening the store,
        readiness or a read, so being mid-way is the expected state after an upgrade on an old
        corpus and is ``ok``. It is ``degraded`` only when work remains and nothing is doing it
        (no live lease), which means no serving writer is running it. Read from durable rows,
        so a separate reader process sees what the serving writer is doing. Counts and booleans
        only; never a connector name, source id or path.
        """
        from manicule.storage.docstore import SqliteDocStore  # noqa: PLC0415
        from manicule.storage.legacy_snapshots import (  # noqa: PLC0415
            DEFAULT_PAGE_SIZE,
            legacy_snapshot_status,
        )

        try:
            store = await self._backend.documents()
            if not isinstance(store, SqliteDocStore):
                return r.Check(
                    name="legacy-snapshot-migration",
                    state="ok",
                    detail="not applicable: this document store has no pre-snapshot originals",
                    facts={"applicable": False},
                )
            status = await legacy_snapshot_status(store)
        except Exception as exc:  # noqa: BLE001 - the exception is the diagnosis
            return r.Check(
                name="legacy-snapshot-migration",
                state="unknown",
                # The class only. A storage exception's message can carry a path, a statement
                # or a bound value, and `doctor` is reachable through the read-only MCP tool.
                detail=f"migration state could not be read ({type(exc).__name__})",
                facts={"error_type": type(exc).__name__},
            )
        facts: dict[str, JsonValue] = {
            "pending_connectors": status.pending_connectors,
            "running": status.running,
            "journaled": status.journaled,
        }
        if status.complete:
            return r.Check(
                name="legacy-snapshot-migration",
                state="ok",
                detail="no retained original is waiting for snapshot ownership",
                facts=facts,
            )
        at_least = "at least " if status.pending_connectors >= DEFAULT_PAGE_SIZE else ""
        pending = f"{at_least}{status.pending_connectors} source(s) still hold retained originals"
        if status.running:
            return r.Check(
                name="legacy-snapshot-migration",
                state="ok",
                detail=(
                    f"a migration lease is held, so a background pass is giving retained "
                    f"originals from before snapshots an owner: {pending}, and "
                    f"{status.journaled} document(s) are recorded so far. This is expected "
                    f"after an upgrade on an old corpus; serving and reads are unaffected. A "
                    f"lease outlives a writer that just stopped by up to five minutes, so a "
                    f"count that does not move for longer than that means no pass is running."
                ),
                facts=facts,
            )
        return r.Check(
            name="legacy-snapshot-migration",
            state="degraded",
            detail=(
                f"{pending}, and no background pass is running: it waits for a serving writer. "
                f"{status.journaled} document(s) are recorded so far and a pass resumes where "
                f"it stopped. Nothing blocks reads meanwhile."
            ),
            facts=facts,
            remedy=(
                "start the server with manicule serve (it runs the pass in the background and "
                "resumes where it stopped); nothing blocks reads meanwhile"
            ),
        )

    async def _index_check(self) -> r.Check:
        try:
            store = await self._backend.documents()
            fingerprints = await store.index_fingerprints()
            documents = await store.count_documents()
            ingestion = await self._backend.ingestion()
            inspect_physical = getattr(ingestion, "physical_index_fingerprint", None)
            physical_embed = (
                await inspect_physical()
                if fingerprints.is_empty and inspect_physical is not None
                else None
            )
            if fingerprints.is_empty and physical_embed is None:
                configured_embed = configured_chunk = ""
            else:
                configured_embed, configured_chunk = await ingestion.configured_index_fingerprints()
        except Exception as exc:  # noqa: BLE001 - the exception is the diagnosis
            return r.Check(
                name="index",
                state="failing",
                detail=f"{type(exc).__name__}: {exc}",
                facts={"error_type": type(exc).__name__},
            )
        if fingerprints.is_empty:
            if documents == 0 and physical_embed is not None and physical_embed != configured_embed:
                return r.Check(
                    name="index",
                    state="degraded",
                    detail=(
                        "the empty workspace retains physical vector fingerprint metadata "
                        "without a matching relational index identity"
                    ),
                    facts={
                        "documents": 0,
                        "vector_table": None,
                        "stale_empty_identity": True,
                        "physical_fingerprint_mismatch": True,
                    },
                    remedy="manicule reset-index --yes",
                )
            return r.Check(
                name="index",
                state="ok" if documents == 0 else "degraded",
                detail=(
                    "empty index, ready for a first ingest"
                    if documents == 0
                    else f"{documents} document(s) but no recorded fingerprints"
                ),
                # No remedy. "Documents but no fingerprints" is a state whose repair depends on
                # how it was reached, and a `remedy` naming a command with a `<path>` in it is
                # neither runnable by a script nor certain to be the right advice.
                facts={"documents": documents, "vector_table": None},
            )
        embed_mismatch = bool(
            fingerprints.embed is not None
            and configured_embed
            and fingerprints.embed.canonical() != configured_embed
        )
        chunk_mismatch = bool(
            fingerprints.chunk is not None
            and configured_chunk
            and fingerprints.chunk.canonical() != configured_chunk
        )
        if documents == 0 and (embed_mismatch or chunk_mismatch):
            return r.Check(
                name="index",
                state="degraded",
                detail=(
                    "the empty workspace retains an obsolete derived fingerprint that would "
                    "reject the configured first ingest"
                ),
                facts={
                    "documents": 0,
                    "vector_table": fingerprints.vector_table or None,
                    "stale_empty_identity": True,
                },
                remedy="manicule reset-index --yes",
            )
        if embed_mismatch or chunk_mismatch:
            return _unwritable_index_check(
                documents=documents,
                vector_table=fingerprints.vector_table or None,
                embedding=(fingerprints.embed, configured_embed) if embed_mismatch else None,
                chunking=(fingerprints.chunk, configured_chunk) if chunk_mismatch else None,
            )
        return r.Check(
            name="index",
            state="ok",
            detail=f"{documents} document(s) in {fingerprints.vector_table or 'no vector table'}",
            facts={"documents": documents, "vector_table": fingerprints.vector_table or None},
        )

    async def _glossary_check(self) -> r.Check:
        """Whether the corpus's definitions came from the detector that is installed.

        **The check that makes a clean ``doctor`` mean what a reader assumes it means.** Before
        it, every fingerprint this command reported was about parsing, chunking or embedding,
        so an index whose glossary was three detector versions out of date passed with nothing
        amber anywhere — and the assumption a green result invites is precisely that the index
        is current, not that three of its four stages are.

        **``degraded``, not ``failing``, and the same reading the document-content check
        applies.** Nothing is broken: the documents are indexed, the definitions are cited to
        passages that resolve, and every query works. What is true is that some of those
        definitions were produced by rules this build has since corrected, which is a thing to
        act on rather than a fault to repair. The remedy is one command, it touches no network
        and no model, and it is named.

        **Detection switched off is ``ok``, and reported as the deliberate state it is.** An
        operator who has turned the detector off while investigating it does not need a health
        check telling them so in amber every time they run it; what they need is for the state
        to be visible, which is what the detail line does.
        """
        try:
            ingestion = await self._backend.ingestion()
            detector = await ingestion.glossary_fingerprint()
            store = await self._backend.documents()
            # A count over an indexed column. `doctor` is run to read a sentence, and a check
            # that read the corpus's vocabulary to decide whether the vocabulary is current
            # would cost the thing it is asking about.
            stale = await store.count_documents(glossary_fp_other_than=detector.canonical())
            unversioned = await store.count_documents(glossary_fp_unrecorded=True)
            documents = await store.count_documents()
        except Exception as exc:  # noqa: BLE001 - the exception is the diagnosis
            return r.Check(
                name="glossary",
                state="unknown",
                detail=f"the corpus could not be examined: {type(exc).__name__}: {exc}",
                facts={"error_type": type(exc).__name__},
            )
        facts: dict[str, JsonValue] = {
            "detector": detector.describe(),
            "enabled": detector.detects,
            "documents": documents,
            "stale": stale,
            "unversioned": unversioned,
        }
        if not detector.detects:
            return r.Check(
                name="glossary",
                state="ok",
                detail=(
                    "glossary detection is switched off "
                    "(rag.glossary.detect_on_ingest = false), so definitions already stored "
                    "stay queryable and no new ones are read"
                ),
                facts=facts,
            )
        if not stale:
            return r.Check(
                name="glossary",
                state="ok",
                detail=f"every document's glossary came from {detector.describe()}",
                facts=facts,
            )
        # Two sentences, because they send a reader to two different conclusions. An index that
        # predates the column has never had glossary lineage at all and needs a one-time
        # migration — a fact about the upgrade rather than about the detector. An index that has
        # it and disagrees is ordinary staleness after a rule change. Reporting the first as the
        # second tells somebody their detector moved when what actually happened is that they
        # upgraded, and the number would look alarming in proportion to how long they have been
        # running manicule.
        if unversioned == stale:
            detail = (
                f"{unversioned} of {documents} document(s) carry no glossary lineage at all, "
                f"which is what an index created before glossary state was versioned looks "
                f"like. Their definitions are whatever detector produced them and nothing "
                f"recorded which. This is a one-time migration rather than a fault: run "
                f"`manicule document reindex --stale-glossary`, which recomputes them from the "
                f"chunks already stored and runs no parser, no connector and no embedder."
            )
        else:
            detail = (
                f"{stale} of {documents} document(s) hold glossary entries the installed "
                f"detector did not produce"
                + (f", {unversioned} of them never versioned at all" if unversioned else "")
                + ". Their definitions are cited and resolvable and may simply be right — but "
                "they came out of rules this build has changed, and nothing else notices: a "
                "detector change moves no parse, chunk or embedding fingerprint, so a sync "
                "skips these documents and every other check here passes. Run "
                "`manicule document reindex --stale-glossary`, which reads stored chunks and "
                "runs no parser, no connector and no embedder."
            )
        return r.Check(
            name="glossary",
            state="degraded",
            detail=detail,
            facts=facts,
            remedy="manicule document reindex --stale-glossary",
        )

    async def _grammar_check(self, *, fix: bool = False) -> r.Check:
        """Whether the declared code grammars are on this machine — and, with ``fix``, seed them.

        The grammars are **not in the grammar pack's wheel**: it downloads them per language on
        first use, so a fresh install has none and every source file it is offered is refused
        (``docs/parsing.md`` §8.1). That refusal is deliberate — a silent line-splitting
        fallback is how two machines end up with two chunkings of one corpus — but it is only
        actionable if something says so before a person indexes their code and finds every
        ``.py`` file marked unsupported. This is that something.

        **Degraded rather than failing when grammars are absent**, and the distinction is a
        judgment about what a bad answer means. Nothing here is broken: an installation whose
        corpus is Markdown and PDFs works perfectly with no grammars at all, and reporting a
        red check on it would teach an operator to ignore ``doctor``. What is true is that
        source files will be refused, which is a capability this installation does not
        currently have. The two states that *are* failing are a bundle that is present and
        unusable, and a declared set that does not validate: both are misconfigurations
        somebody made, and both are invisible until something tries to parse code.

        **The configured cache is applied before the question is asked**, which is the whole
        reason this is not two lines. The grammar pack keeps one process-global registry and
        ``doctor`` runs before any parser is constructed, so a check that simply asked would
        answer about the per-user cache while the installation reads an image-local one — and
        would report an image full of grammars as empty. That is the same shape as the macOS
        cache-redirect bug this area has already been burned by, so the configuration is
        applied here explicitly, with the values the parser itself would use. It is the same
        call the parser's own factory makes with the same values read from the same settings,
        so a ``doctor`` run alongside an ingest repoints nothing: the cost of the overlap is
        that the pack's per-language parser cache is rebuilt, not that it is rebuilt differently.

        Args:
            fix: Seed what is missing before reporting, from the offline bundle first and the
                network only for what the bundle did not supply. A failed seed is ``failing``
                rather than ``degraded``: a repair was asked for and did not happen.

        Returns:
            One check. It never raises — every way this can go wrong is a diagnosis, and a
            ``doctor`` that crashed on a broken bundle would be a diagnostic that only works
            on a healthy machine.
        """
        return await asyncio.to_thread(self._inspect_grammars, fix=fix)

    def _inspect_grammars(self, *, fix: bool) -> r.Check:
        """The blocking half of :meth:`_grammar_check`, off the event loop.

        Blocking because it lists a directory, reads a bundle manifest, and — under ``fix`` —
        copies libraries or fetches a release. The import is lazy for the reason every parsing
        import in this file is: an installation without the parsing extra still runs ``doctor``,
        and it must not be the command that discovers the extra is missing by failing to start.
        """
        from manicule.parsers import grammar_bundle, grammars  # noqa: PLC0415 - a parsing extra

        try:
            config = self._source_code_config()
        except ValidationError as exc:
            return r.Check(
                name="grammars",
                state="failing",
                detail=(
                    f'the code parser\'s configuration (plugins.config."parser.sourcecode") '
                    f"does not validate, so nothing can say which grammars this installation "
                    f"needs: {exc}"
                ),
            )

        seeded: tuple[str, ...] = ()
        try:
            languages = grammars.validate_languages(config.languages)
            grammars.configure_pack(
                languages,
                cache_dir=config.grammar_cache_dir,
                manifest_url=config.grammar_manifest_url,
            )
            # `locate` rather than `resolve`: it answers "is there a bundle here at all" from
            # an environment variable and a module spec, where resolving reads the manifest and
            # stats every library in it. That matters because the browser surface renders this
            # check on a page, and `bundle_status` below reads the bundle anyway — so resolving
            # here would read it twice per request to say one thing.
            located = grammar_bundle.locate()
            missing = grammars.missing_grammars(languages)
            if missing and fix:
                seeded = grammars.prefetch(languages)
                # Asked of the cache again rather than taken from what the seed returned. The
                # pack's own prefetch reports success for a language in its process-global
                # registry whatever the configured cache holds, which is how an image ships
                # with no grammars in it and is told it succeeded.
                missing = grammars.missing_grammars(languages)
            # Quoted when it is actionable — something is absent, or a bundle is installed and
            # is therefore a fact about this machine worth stating. On a healthy install with no
            # bundle it is three lines of advice about a thing nobody needs, and this check is
            # read on a page. A bundle that is present and unusable raises out of here, which is
            # the one case where "no bundle" would be a lie.
            offline = grammars.bundle_status() if missing or located is not None else ""
        except ImportError:
            return r.Check(
                name="grammars",
                state="unknown",
                detail=(
                    "the parsing extra is not installed, so there are no grammars to check "
                    "and no source file would be parsed here. Install `manicule[parsers]`."
                ),
            )
        except ManiculeError as exc:
            # ConfigError for a language key that is not in the manifest, GrammarBundleError
            # for a bundle that is installed and wrong, GrammarFetchError for a seed that
            # could not complete. Each already says what to do about itself.
            return r.Check(name="grammars", state="failing", detail=str(exc))

        cache = grammars.cache_directory()
        if missing:
            # The action first, then the detail, and the offline-bundle paragraph only when a
            # bundle is actually installed. On a fresh machine this fired with the fix buried
            # mid-sentence between all twenty-four language names and three lines about
            # building a bundle on another host — advice for an air-gapped operator, shown to
            # everyone who had simply not run `init` yet. A host with no route to anything
            # reaches the *failing* branch above, whose message carries the search path.
            over = len(missing) - LANGUAGES_NAMED
            named = ", ".join(missing[:LANGUAGES_NAMED]) + (f" and {over} more" if over > 0 else "")
            carried = f" — {offline}" if located is not None else ""
            return r.Check(
                name="grammars",
                state="degraded",
                detail=(
                    f"run `manicule doctor --fix` to seed {len(missing)} missing grammar(s) "
                    f"into {r.redacted_path(cache)}: {named}. Until then a document in one of "
                    f"those languages is refused rather than line-split{carried}"
                ),
                facts={
                    "cache": r.redacted_path(cache),
                    "missing": list(missing),
                    "declared": len(languages),
                },
                remedy="manicule doctor --fix",
            )
        settled = f"seeded {list(seeded)}; " if seeded else ""
        carried = f"; {offline}" if offline else ""
        return r.Check(
            name="grammars",
            state="ok",
            detail=(
                f"{settled}{len(languages)} declared grammar(s) in {r.redacted_path(cache)} "
                f"({grammars.PACK_DISTRIBUTION} {grammars.pack_version()}){carried}"
            ),
            facts={
                "cache": r.redacted_path(cache),
                "missing": [],
                "declared": len(languages),
                "seeded": list(seeded),
            },
        )

    async def _vocabulary_check(self, *, fix: bool = False) -> r.Check:
        """Whether the BPE vocabularies this installation counts tokens with are on it.

        ``tiktoken`` ships none in its wheel: every encoding it knows is a file on a blob
        store, fetched on first use (``docs/retrieval.md`` §7.2). manicule will not make that
        fetch while answering a question, so an installation that never pre-seeded is one that
        indexes a corpus perfectly and then refuses every ``search`` — the failure split across
        two moments, the second one unexplained. This is what says so at the first moment.

        **Failing rather than degraded, and the difference from :meth:`_grammar_check` is the
        whole reason to state it.** Missing grammars are degraded because there are
        installations for which their absence costs nothing: a corpus of Markdown and PDFs
        works perfectly without one, and a red check on a healthy machine teaches an operator
        to ignore ``doctor``. No such installation exists here. Every context is measured with
        this vocabulary whatever the corpus is made of, so a machine without it cannot answer
        a question at all — this is not a healthy machine being marked red, it is a broken one
        being marked broken, and the objection the grammar check is answering does not arise.

        The other two failing states are the same two, for the same reasons: a bundle that is
        present and unusable, and a configured encoding no installed ``tiktoken`` defines —
        both misconfigurations somebody made, and both invisible until a query.

        Args:
            fix: Seed what is missing before reporting, from the offline bundle first and the
                network only for what the bundle did not supply.

        Returns:
            One check. It never raises: a ``doctor`` that crashed on a broken bundle would be
            a diagnostic that only works on a healthy machine.
        """
        return await asyncio.to_thread(self._inspect_vocabularies, fix=fix)

    def _inspect_vocabularies(self, *, fix: bool) -> r.Check:
        """The blocking half of :meth:`_vocabulary_check`, off the event loop.

        Blocking, and not trivially: answering "is every vocabulary here" reads each file and
        checks it against the digest ``tiktoken`` declares, because a cache entry with the
        right name and the wrong bytes is one ``tiktoken`` deletes and re-fetches — which on a
        host that cannot fetch is a refusal that an existence check would have called healthy.
        That is 5 MB of hashing; under ``fix`` it may also copy from a bundle or download.

        The import is lazy for the reason every optional import in this file is: an
        installation without the retrieval extra still runs ``doctor``, and this must not be
        the check that discovers the extra is missing by failing to start.
        """
        from manicule import vocabularies  # noqa: PLC0415 - a retrieval extra
        from manicule.vocabularies import bundle as vocabulary_bundle  # noqa: PLC0415

        seeded: tuple[str, ...] = ()
        try:
            wanted = vocabularies.required_encodings(self.settings.rag.context.encoding)
            # `locate` rather than `resolve`, for the reason `_inspect_grammars` gives: it
            # answers "is there a bundle here at all" from an environment variable and a module
            # spec, where resolving reads the manifest — and `bundle_status` below reads it
            # anyway when there is something worth saying.
            located = vocabulary_bundle.locate()
            missing = vocabularies.missing_vocabularies(wanted)
            if missing and fix:
                seeded = vocabularies.prefetch(wanted)
                # Asked of the cache again rather than taken from what the pre-seed returned.
                # `prefetch` checks itself, and a check that trusted the repair it had just
                # asked for would report success for the one failure this area exists to catch.
                missing = vocabularies.missing_vocabularies(wanted)
            offline = vocabularies.bundle_status() if missing or located is not None else ""
        except ImportError:
            return r.Check(
                name="vocabularies",
                state="unknown",
                detail=(
                    "the retrieval extra is not installed, so there is no token counter here "
                    "to give a vocabulary to. Install `manicule[retrieval]`."
                ),
            )
        except ManiculeError as exc:
            # ConfigError for a configured encoding no installed tiktoken defines — a model
            # name in `rag.context.encoding` is the specific mistake docs/retrieval.md §7.2
            # asks the fitter never to accept — VocabularyBundleError for a bundle that is
            # installed and wrong, VocabularyFetchError for a pre-seed that could not
            # complete. Each already says what to do about itself.
            return r.Check(name="vocabularies", state="failing", detail=str(exc))

        cache = vocabularies.cache_directory()
        where = r.redacted_path(cache)
        if missing:
            return r.Check(
                name="vocabularies",
                state="failing",
                detail=(
                    f"no vocabulary for {list(missing)} in {where}, so every search refuses "
                    f"rather than downloading one mid-question. Run `manicule doctor --fix` "
                    f"to seed them — {offline}"
                ),
                facts={"cache": where, "missing": list(missing), "wanted": list(wanted)},
                remedy="manicule doctor --fix",
            )
        settled = f"seeded {list(seeded)}; " if seeded else ""
        carried = f"; {offline}" if offline else ""
        here = (
            f"{settled}{len(wanted)} vocabulary(ies) {list(wanted)} in {where} "
            f"(tiktoken {vocabularies.tiktoken_version()})"
        )
        # Present, and in a directory the operating system reclaims. `ok` there would be a
        # check reporting health about a machine that will refuse every question the week
        # after a temp sweep, with nothing having changed and nothing having said so — a check
        # whose name outruns what it verifies. Degraded rather than failing: it works today,
        # and the remedy is a setting rather than a repair.
        if vocabularies.is_impermanent(cache):
            return r.Check(
                name="vocabularies",
                state="degraded",
                detail=(
                    f"{here}, which is under the system temporary directory and is reclaimed "
                    f"on a schedule. Everything works until it is swept, and then every "
                    f"search refuses. Point {vocabularies.CACHE_DIR_ENV} at a durable "
                    f"directory — with it unset manicule uses "
                    f"{r.redacted_path(vocabularies.default_cache_directory())}{carried}"
                ),
                facts={"cache": where, "missing": [], "wanted": list(wanted), "durable": False},
                remedy=(
                    f"{vocabularies.CACHE_DIR_ENV}="
                    f"{r.redacted_path(vocabularies.default_cache_directory())}"
                ),
            )
        return r.Check(
            name="vocabularies",
            state="ok",
            detail=f"{here}{carried}",
            facts={
                "cache": where,
                "missing": [],
                "wanted": list(wanted),
                "durable": True,
                "seeded": list(seeded),
            },
        )

    async def _model_check(self, *, provider: str | None = None) -> r.Check:
        """Whether the embedding weights are on this machine, and what it costs if not.

        **The one artifact nothing pre-seeds, and this is the check that says so.** Grammars
        and vocabularies are seeded by ``init`` because they are megabytes; the weights are
        1.1 GB on MLX and 2.3 GB as an ONNX export, and refusing to work until somebody has
        downloaded one would turn "install manicule and point it at a directory" into an
        errand. So the download happens on the path that needs it — inside the first ``index``
        — and the whole cost of that decision lands in one place: a first ingest that pauses
        for minutes with a third-party progress bar and no explanation. This is the sentence
        that makes the pause expected instead of a hang.

        **``ok`` when they are absent, which is the point rather than a lapse.** A machine
        that has not downloaded a model yet is not a broken machine, and a red check on a
        healthy install is how an operator learns to stop reading ``doctor``. There is exactly
        one state here that is genuinely broken and it is the one that is failing: weights
        absent on an install that has told the hub it may not look, which cannot answer a
        question and will not say so until somebody asks one.

        **It never touches the network** — see :func:`manicule.embedding.runtimes.hub.is_cached`.
        A diagnostic that fetched a gigabyte to report on a gigabyte would be absurd.

        Args:
            provider: The embedder to report on, for the caller that has just chosen one and
                not yet reloaded configuration — ``init``. Defaults to the configured one.

        Returns:
            One check. It never raises: like every other check here, a broken installation has
            to be diagnosable by the command that diagnoses it.
        """
        return await asyncio.to_thread(self._inspect_models, provider=provider)

    def _embedder_config_model(self, provider: str) -> type[BaseModel] | None:
        """The configuration model the named embedder registered, or ``None``.

        ``None`` means "nothing installed provides this embedder, or it declared no
        configuration model" — both of which leave the caller with no settings to validate and
        nothing to say about the artifact beyond the defaults.
        """
        discovery = self._backend.discovery
        if discovery is None:
            return None
        try:
            record = discovery.registry.record(keys.EMBEDDER.named(provider))
        except UnknownComponentError:
            return None
        return record.config_model

    def _weights_plan(self, provider: str | None) -> WeightsPlan | None:
        """The artifact the configured backend will load, or ``None`` with no embedding extra."""
        from manicule.embedding.artifacts import (  # noqa: PLC0415 - an extra
            WeightsPlan,
            builtin_model_revision,
            planned_weights,
        )
        from manicule.embedding.cards import CARD_FILES  # noqa: PLC0415 - an extra
        from manicule.embedding.config import EmbedderConfig  # noqa: PLC0415 - an extra
        from manicule.embedding.runtimes.hub import (  # noqa: PLC0415 - an extra
            cached_revision,
        )

        settings = self.settings
        chosen = provider or settings.embedding.provider
        model = settings.embedding.model
        configured_model_revision = settings.embedding.revision
        model_revision = configured_model_revision or builtin_model_revision(model)
        if Path(model).expanduser().is_dir() and model_revision is not None:
            error = (
                f"embedding.model {model!r} is local, so embedding.revision cannot identify "
                "it. Remove the revision; local inputs use a content digest."
            )
            return WeightsPlan(
                provider=chosen,
                repo=model,
                patterns=(),
                present=False,
                error=error,
            )
        weights = ""
        try:
            raw = settings.component_config("embedder", chosen)
            # Validate against the model the backend **registered**, not against a name this
            # function knows. Backends ship their own `EmbedderConfig` subclass from their own
            # distribution — `manicule-mlx` adds a Metal cache bound — and `extra="forbid"`
            # means validating one of those against the base model fails on its own setting. An
            # earlier version branched on the literals "mlx" and "onnx", so it could only ever
            # be right about the backends that happened to be in-tree the day it was written.
            #
            # When the registry cannot answer — no discovery, or an embedder nothing installed
            # provides — fall back to the two fields this function actually reads rather than
            # skipping validation. Those live on the base model, so a mutable `weights_revision`
            # is still refused; what is given up is only the rejection of a *foreign* key, which
            # is a different diagnostic's job. Skipping instead would make `doctor` quietly
            # weaker exactly where it has least information.
            model_for_config = self._embedder_config_model(chosen)
            if model_for_config is None:
                base = set(EmbedderConfig.model_fields)
                config: EmbedderConfig = EmbedderConfig.model_validate(
                    {key: value for key, value in raw.items() if key in base}
                )
            else:
                validated = model_for_config.model_validate(raw)
                if not isinstance(validated, EmbedderConfig):
                    # A registered model that is not an `EmbedderConfig` cannot carry
                    # `weights`/`weights_revision`, so there is no plan to make from it.
                    return planned_weights(chosen, model, model_revision=model_revision)
                config = validated
            weights = config.weights
            revision = config.weights_revision
            if (
                not Path(model).expanduser().is_dir()
                and builtin_model_revision(model) is None
                and not (
                    model_revision
                    and len(model_revision) == _IMMUTABLE_COMMIT_LENGTH
                    and all(character in "0123456789abcdef" for character in model_revision)
                )
            ):
                model_revision = cached_revision(model, CARD_FILES, model_revision)
            return planned_weights(
                chosen,
                model,
                model_revision=model_revision,
                override=weights,
                revision=revision,
            )
        except ImportError:
            return None
        except (ConfigError, ValidationError) as exc:
            return WeightsPlan(
                provider=chosen,
                repo=weights or settings.embedding.model,
                patterns=(),
                present=False,
                error=str(exc),
            )

    def _inspect_models(self, *, provider: str | None) -> r.Check:
        """The blocking half of :meth:`_model_check`: one cache probe, off the event loop."""
        return _weights_check(self._weights_plan(provider))

    def _source_code_config(self) -> SourceCodeConfig:
        """The code parser's configuration, validated the way the parser's own factory does.

        Read from settings rather than defaulted, because the declared language set and both
        grammar overrides are configuration: a container image points the cache inside the
        image and an air-gapped site points the manifest at a mirror, and a diagnostic that
        checked manicule's defaults would be describing a different installation.
        """
        from manicule.parsers.config import SourceCodeConfig as Model  # noqa: PLC0415 - see above

        return Model.model_validate(self.settings.plugins.config.get("parser.sourcecode", {}))

    # --- configuration --------------------------------------------------------------------

    async def config_get(self, key: str = "") -> r.ConfigValue:
        """Read the effective configuration, redacted.

        Redacted always, and not as a courtesy: this is what an MCP tool returns to an
        assistant, so returning live secrets would hand out every API key and signing key to
        anything holding a tool call.

        Raises:
            UnknownEntityError: No such setting.
        """
        redacted = self.settings.redacted()
        if not key:
            return r.ConfigValue(key="", value=redacted, source=str(config_file()))
        value: JsonValue = redacted
        for part in _config_key_parts(key):
            if not isinstance(value, dict) or part not in value:
                msg = f"no such setting: {key!r}"
                raise UnknownEntityError(msg)
            value = value[part]
        return r.ConfigValue(key=key, value=value, source=str(config_file()))

    async def config_set(self, key: str, value: str, *, as_text: bool = False) -> r.ConfigChange:
        """Write one setting to the config file, having validated the whole tree with it.

        ``value`` is parsed as JSON first and kept as a string when that fails, so
        ``rag.cache.enabled false`` sets a boolean and ``llm.model qwen2.5:14b`` sets a
        string without anybody quoting anything.

        A secret is refused rather than written. Credentials belong in the environment, where
        they are not copied into backups, exports or version control by accident.

        Raises:
            ConfigError: The key names no setting, the value does not validate, or the key is
                a credential.
        """
        if not key:
            msg = "config set needs a dotted key, for example 'rag.profile'"
            raise ConfigError(msg)
        parts = _config_key_parts(key)
        # Resolved against the model rather than guessed from the last segment. The name
        # rule refused five ordinary numeric settings — `llm.token_safety_factor` and
        # friends — as credentials, and admitted `hash_salt`, which is a real one.
        if secret_setting(parts):
            msg = (
                f"{key!r} is a credential. Set it in the environment instead — the config "
                f"file is copied into backups and exports, and a secret written here goes "
                f"with them."
            )
            raise ConfigError(msg)
        # `as_text` for a caller that already knows the value is a string. `_parse_value`
        # guesses, which is right at a terminal — `false` should mean the boolean — and wrong
        # for a name: a workspace called `2024` came back as the integer 2024 and then failed
        # validation, so a workspace that exists could not be switched to.
        parsed: JsonValue = value if as_text else _parse_value(value)
        if parsed is None:
            # `null` parses as JSON and then reaches TOML, which has no null, and the writer
            # raised an unhandled `TypeError` naming a type nobody typed. A refusal instead,
            # saying the thing that actually restores a default.
            msg = (
                f"{key!r} cannot be set to null: the configuration file is TOML, which has no "
                f"null. Remove the key from {config_file()} to restore its default."
            )
            raise ConfigError(msg)
        previous = await self._current_value(parts)

        path = config_file()

        # The whole read-modify-validate-write runs in a worker thread. It is blocking file
        # I/O in an async method, and pydantic-settings re-reads the file and the environment
        # while validating, so this is more than the one write it looks like.
        def mutate(document: dict[str, Any]) -> None:
            _assign(document, parts, parsed)
            _validate_structural_chunker_config(document, parts)

        await asyncio.to_thread(_update_config, path, mutate)
        # The key only, never the value: a value can be a credential even when the name is not
        # one `secret_setting` recognizes, and the audit trail is exactly the durable, exported
        # artifact `secret_setting` exists to keep secrets out of.
        await self._audit("config.changed", details={"key": key})
        return r.ConfigChange(key=key, previous=previous, value=parsed, path=str(path))

    async def _current_value(self, parts: Sequence[str]) -> JsonValue:
        value: JsonValue = self.settings.redacted()
        for part in parts:
            if not isinstance(value, dict) or part not in value:
                return None
            value = value[part]
        return value

    # --- workspaces -----------------------------------------------------------------------

    async def workspace_list(self) -> r.WorkspaceList:
        """Every workspace this installation knows about.

        Counts are reported for the active workspace only. This handle is scoped to one
        tenant, and counting another's documents through it would be the breach the scope
        exists to prevent — reported as a number rather than as text, but a read all the same.

        **The active workspace's mode is the configuration's; every other one's is the mode it
        was last opened for writing under.** Configuration is what decides how this process
        behaves, so it is the true answer for the workspace being served. For the rest there is
        no process to ask, and the record a writer left on the workspace's row is the only
        answer there is.
        """
        maintenance = await self._backend.maintenance()
        store = await self._backend.documents()
        rows = await maintenance.workspaces()
        known = {row[0] for row in rows}
        if self.workspace not in known:
            rows = [*rows, (self.workspace, self.workspace, self.settings.mode.value)]
        summaries: list[r.WorkspaceSummary] = []
        for identifier, name, recorded in sorted(rows):
            active = identifier == self.workspace
            summaries.append(
                r.WorkspaceSummary(
                    id=identifier,
                    name=name,
                    mode=self.settings.mode.value if active else recorded,
                    active=active,
                    documents=await self._document_total(store) if active else None,
                )
            )
        return r.WorkspaceList(
            active=self.workspace, count=len(summaries), workspaces=tuple(summaries)
        )

    async def workspace_switch(
        self, name: str, *, create: bool = False, mode: str | None = None
    ) -> r.WorkspaceSwitched:
        """Record a different active workspace in the config file, and optionally its mode.

        It takes effect on the next start, and deliberately not on this one: half a process
        holding handles scoped to the old workspace and half to the new one is exactly the
        state in which a cross-tenant read stops being impossible.

        ``mode`` — ``personal`` or ``team`` — is written in the same edit as the workspace, so
        the file never names one without the other. It is installation configuration rather
        than a property stored on the workspace: the next writer to open the workspace records
        it on the workspace's row, which is where ``workspace list`` reads it back from.

        Raises:
            ConfigError: The name is empty, or ``mode`` is not one manicule has.
            UnknownEntityError: No such workspace, and ``create`` was not asked for.
        """
        wanted = name.strip()
        if not wanted:
            msg = "a workspace name cannot be empty"
            raise ConfigError(msg)
        chosen: Mode | None = None
        if mode is not None:
            try:
                chosen = Mode(mode.strip().lower())
            except ValueError as exc:
                allowed = ", ".join(item.value for item in Mode)
                msg = f"no such mode {mode!r}. Available: {allowed}"
                raise ConfigError(msg) from exc
        maintenance = await self._backend.maintenance()
        known = {row[0] for row in await maintenance.workspaces()}
        if wanted not in known and not create:
            listed = ", ".join(sorted(known)) or "none"
            msg = f"no workspace named {wanted!r}. Known: {listed}. Pass create to make it."
            raise UnknownEntityError(msg)
        previous = self.workspace
        if chosen is None:
            change = await self.config_set("workspace", wanted, as_text=True)
            await self._audit(
                "workspace.switched", details={"previous": previous, "active": wanted}
            )
            return r.WorkspaceSwitched(previous=previous, active=wanted, path=change.path)
        path = config_file()

        def mutate(document: dict[str, Any]) -> None:
            document["workspace"] = wanted
            document["mode"] = chosen.value

        await asyncio.to_thread(_update_config, path, mutate)
        await self._audit(
            "workspace.switched",
            details={"previous": previous, "active": wanted, "mode": chosen.value},
        )
        detail = ""
        if chosen is Mode.TEAM and self.settings.security.auth.mode is AuthMode.NONE:
            # Recorded anyway, because the edit is valid configuration: team mode with
            # authentication off is refused where a socket is made, not in the file. Saying so
            # now spares the operator finding out from the next `manicule serve`.
            detail = (
                "team mode with security.auth.mode = 'none' cannot be served: every caller must "
                "present a credential. Set security.auth.mode to 'api_key' or 'oauth' before "
                "the next start."
            )
        return r.WorkspaceSwitched(
            previous=previous, active=wanted, path=str(path), mode=chosen.value, detail=detail
        )

    # --- plugins --------------------------------------------------------------------------

    async def plugin_list(
        self, *, registry: bool = False, query: str | None = None
    ) -> r.PluginList:
        """What is installed, and — when configuration allows it — what is offered.

        ``query`` filters the **offered** list by name or summary, case-insensitively. It is
        here rather than in a surface because a filter written twice is a filter that answers
        differently on two surfaces, and this one decides what an operator is shown before
        they choose something to install.
        """
        discovery = self._backend.discovery
        plugins: tuple[r.PluginSummary, ...] = ()
        disabled: tuple[str, ...] = ()
        if discovery is not None:
            by_plugin: dict[str, list[r.ComponentSummary]] = {}
            for record in discovery.registry.records():
                by_plugin.setdefault(record.plugin, []).append(
                    r.ComponentSummary(
                        kind=record.kind.value,
                        name=record.name,
                        plugin=record.plugin,
                        summary=record.summary,
                    )
                )
            plugins = tuple(
                r.PluginSummary(
                    name=manifest.name,
                    version=manifest.version,
                    core_version=manifest.core_version,
                    summary=manifest.summary,
                    enabled=True,
                    components=tuple(by_plugin.get(manifest.name, ())),
                )
                for manifest in discovery.manifests
            )
            disabled = discovery.disabled

        available: tuple[r.AvailablePlugin, ...] = ()
        error = ""
        settings = self.settings
        if registry:
            if not settings.plugins.allow_install:
                error = (
                    "plugins.allow_install is false, so the community registry is not "
                    "consulted. A plugin runs with this process's full authority, so "
                    "browsing a list of them is opt-in."
                )
            else:
                installed = {plugin.name for plugin in plugins}
                available, error = await _fetch_registry(settings.plugins.registry_url, installed)
                if query:
                    needle = query.casefold()
                    available = tuple(
                        entry
                        for entry in available
                        if needle in entry.name.casefold() or needle in entry.summary.casefold()
                    )
        return r.PluginList(
            count=len(plugins),
            plugins=plugins,
            disabled=disabled,
            available=available,
            registry_url=settings.plugins.registry_url,
            registry_error=error,
        )

    async def plugin_add(self, name: str) -> r.PluginChanged:
        """Enable an installed plugin.

        **manicule never installs one.** Installing a plugin runs its code with this
        process's full authority (``CONTRIBUTING.md``), and a surface an assistant can call
        unattended must not be able to fetch and execute a package. A plugin that is not
        installed is reported with the command that would install it, and nothing is run.

        Raises:
            UnknownEntityError: Nothing installed provides it, and the registry does not list
                it either.
        """
        discovery = self._backend.discovery
        installed = _installed_plugins(discovery)
        if name not in installed:
            available, _ = (
                await _fetch_registry(self.settings.plugins.registry_url, installed)
                if self.settings.plugins.allow_install
                else ((), "")
            )
            offered = next((entry for entry in available if entry.name == name), None)
            if offered is None:
                known = ", ".join(sorted(installed)) or "none"
                msg = (
                    f"no plugin named {name!r} is installed. Installed: {known}. Install the "
                    f"distribution that provides it and run this again."
                )
                raise UnknownEntityError(msg)
            return r.PluginChanged(
                name=name,
                enabled=False,
                installed=False,
                detail=(
                    f"{name} is offered by the registry but is not installed. Install it with "
                    f"`uv tool install --with {offered.package or name} manicule`, then run "
                    f"this again. manicule does not run a package manager for you: a plugin "
                    f"runs with this process's full authority."
                ),
            )
        change = await self._set_plugin_lists(name, enabled=True)
        await self._audit("plugin.added", details={"name": name})
        return r.PluginChanged(
            name=name, enabled=True, installed=True, path=change, detail="enabled at next start"
        )

    async def plugin_remove(self, name: str) -> r.PluginChanged:
        """Disable a plugin. The distribution stays installed and is not touched.

        Raises:
            UnknownEntityError: Nothing installed provides it.
        """
        discovery = self._backend.discovery
        installed = _installed_plugins(discovery)
        if discovery is not None and name not in installed:
            known = ", ".join(sorted(installed)) or "none"
            msg = f"no plugin named {name!r} is installed. Installed: {known}"
            raise UnknownEntityError(msg)
        change = await self._set_plugin_lists(name, enabled=False)
        await self._audit("plugin.removed", details={"name": name})
        return r.PluginChanged(
            name=name,
            enabled=False,
            installed=True,
            path=change,
            detail="disabled at next start; the distribution is untouched",
        )

    async def _set_plugin_lists(self, name: str, *, enabled: bool) -> str:
        path = config_file()
        await asyncio.to_thread(_update_config, path, _plugin_mutation(name, enabled=enabled))
        return str(path)

    # --- api keys -------------------------------------------------------------------------

    async def api_key_create(
        self,
        name: str,
        *,
        role: str = "member",
        expires_days: int | None = None,
        allowed_ips: Sequence[str] = (),
        rate_limit: int | None = None,
        user: str | None = None,
    ) -> r.ApiKeyIssued:
        """Mint an API key for this workspace.

        **For somebody else only with** ``user``, **and only by an administrator or the local
        operator.** ``user`` names a member by id, address or handle; the key is theirs, capped
        at their role like any owned key, and it is how a person gets a second key, or the first
        one the operator's unowned keys never gave them. Everyone else mints for themselves.

        **Ownership and the role cap, decided from** :func:`~manicule.app.caller.current`.
        **A person's key is theirs**, whatever their role: ``user_id`` is the minter, so their
        membership can demote or revoke it — a disabled administrator's keys go with them, and a
        key they mint reaches no workspace they were not admitted to. An administrator may mint
        any role; anyone else only at or below their own, so a member cannot hand out an admin
        key. **Only the operator at this machine mints an unowned key** (``user_id`` ``None``,
        the convention :class:`~manicule.storage.models.ApiKey` records for it), and so does a
        key that operator minted, acting as their delegate — which is what makes "an unowned key
        speaks for the operator" true rather than assumed. A non-admin caller with no
        ``user_id`` at all — a member or viewer key that is itself unowned — cannot mint
        anything: there would be
        nobody for the new key to belong to, and minting an unowned key from a non-admin
        authority would let it outlive the very membership that justified it.

        Raises:
            ConfigError: The name is empty, the role is not one manicule has, an entry in
                ``allowed_ips`` is not an address or a CIDR range, or ``rate_limit`` is not a
                positive number of requests per minute.
            PolicyError: The caller may not mint a key at all, or not one with this role.
        """
        label = name.strip()
        if not label:
            msg = "an API key needs a name, so that it can be revoked without guessing"
            raise ConfigError(msg)
        chosen = _role(role)
        if rate_limit is not None and rate_limit < 1:
            msg = f"rate_limit must be at least 1 request per minute, got {rate_limit}"
            raise ConfigError(msg)
        cidrs = _validated_cidrs(allowed_ips)
        caller = current()
        if user is None:
            owner = _key_owner_for(caller, chosen)
        else:
            if not (caller.is_local or caller.holds(Role.ADMIN)):
                msg = "only an administrator or the local operator may mint a key for somebody else"
                raise PolicyError(msg)
            member = await self._member(user)
            if member.disabled:
                msg = (
                    f"{member.id} is disabled, and a key minted for a disabled person would "
                    f"never work. Enable them first."
                )
                raise PolicyError(msg)
            owner = member.id
        keys = await self._backend.keys()
        summary, secret = await keys.issue(
            label,
            role=chosen.value,
            expires_days=expires_days,
            user_id=owner,
            allowed_ips=cidrs,
            rate_limit=rate_limit,
        )
        # The record, never the secret. An audit trail that quoted the credential it was
        # recording the creation of would be a copy of every key ever minted.
        await self._audit(
            "api_key.created",
            details={
                "id": summary.id,
                "name": summary.name,
                "role": summary.role,
                "owner": summary.user_id,
                "allowed_ips": list(summary.allowed_ips),
                "rate_limit": summary.rate_limit,
            },
        )
        return r.ApiKeyIssued(key=summary, secret=secret)

    async def api_key_list(self) -> r.ApiKeyList:
        """Keys in this workspace: every one for an admin or the local operator, else only the
        caller's own.

        Never a secret — only digests are stored.
        """
        caller = current()
        if caller.is_local or caller.holds(Role.ADMIN):
            keys = await self._backend.keys()
            listed = tuple(await keys.list_keys())
        elif caller.user_id:
            keys = await self._backend.keys()
            listed = tuple(await keys.list_keys(owner=caller.user_id))
        else:
            # A non-admin caller with no user_id — an unowned key's own holder — owns nothing.
            listed = ()
        return r.ApiKeyList(count=len(listed), keys=listed)

    async def api_key_revoke(self, name_or_id: str) -> r.ApiKeyRevoked:
        """Revoke a key: any key in this workspace for an admin or the local operator, else only
        one the caller owns.

        Raises:
            UnknownEntityError: No key by that name or id **in this workspace**, or it exists
                but belongs to somebody else — reported identically, so a non-admin caller
                cannot use this to discover what keys other people hold.
        """
        caller = current()
        keys = await self._backend.keys()
        if caller.is_local or caller.holds(Role.ADMIN):
            summary = await keys.revoke(name_or_id)
        elif caller.user_id:
            summary = await keys.revoke(name_or_id, restrict_to_owner=caller.user_id)
        else:
            # A non-admin caller with no user_id owns nothing, ever.
            msg = f"no API key named {name_or_id!r} in workspace {self.workspace!r}"
            raise UnknownEntityError(msg)
        await self._audit("api_key.revoked", details={"id": summary.id, "name": summary.name})
        return r.ApiKeyRevoked(id=summary.id, name=summary.name, revoked=True)

    # --- operations the command line owns -------------------------------------------------

    async def backup(
        self, target: Path | str, *, allow_insecure_target: bool = False
    ) -> r.BackupReport:
        """Take a consistent copy of the data directory.

        Refuses a group- or world-readable target unless ``allow_insecure_target`` says
        otherwise, for the reason ``docs/storage.md`` §7.1 gives and ``doctor``'s permissions
        check already acts on: a snapshot is a verbatim copy of every indexed document, and
        backup is the routine operation, so an unprotected one is the likeliest way that copy
        ends up somewhere it should not be.
        """
        maintenance = await self._backend.maintenance()
        manifest = await maintenance.backup(
            _local(target), allow_insecure_target=allow_insecure_target
        )
        files = _as_list(manifest.get("files"))
        return r.BackupReport(
            path=str(_local(target)),
            created_at=_text(manifest.get("created_at")),
            files=len(files),
            bytes=sum(_int(entry.get("size")) for entry in files if isinstance(entry, dict)),  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]
            # `alembic_revision` is what the manifest calls it. Read by the key the writer
            # uses rather than by the name this payload gives it, because a key that is
            # merely plausible reads as `null` and nothing says the lookup missed.
            schema_revision=_text_or_none(manifest.get("alembic_revision")),
            counts={
                str(key): _int(count) for key, count in _as_mapping(manifest.get("counts")).items()
            },
        )

    async def restore(self, source: Path | str, *, force: bool = False) -> r.RestoreReport:
        """Put a backup back over the data directory."""
        maintenance = await self._backend.maintenance()
        manifest = await maintenance.restore(_local(source), force=force)
        return r.RestoreReport(
            path=str(_local(source)),
            data_dir=str(self.settings.data_dir),
            files=len(_as_list(manifest.get("files"))),
        )

    async def export_corpus(
        self, target: Path | str, *, allow_insecure_target: bool = False
    ) -> r.ExportReport:
        """Write a portable archive: retained bytes and metadata, never chunks or vectors.

        An archive that carried chunks would carry an index built by another chunker and
        another embedder, and dropping it into a store whose fingerprints say otherwise is
        the silent-mismatch failure the fingerprints exist to prevent. The importing
        installation re-derives both.

        A group- or world-readable target is refused, with the same escape hatch ``backup``
        has and for the same reason it has one: an operator writing an archive onto a volume
        whose permissions are somebody else's decision has a real errand, and refusing it
        outright only moves the copy to a `cp -r` that nothing checks and nothing records.
        """
        maintenance = await self._backend.maintenance()
        documents, chunks = await maintenance.export_corpus(
            _local(target), allow_insecure_target=allow_insecure_target
        )
        return r.ExportReport(path=str(_local(target)), documents=documents, chunks=chunks)

    async def import_corpus(self, source: Path | str, *, force: bool = False) -> r.IngestReport:
        """Ingest an exported archive, re-deriving chunks and vectors here.

        **Collection placement is left unmeasured here, and that is the honest answer rather
        than a gap.** ``connector`` on an import is the literal string ``"import"`` — a label
        for the run — while every entry is ingested under the source the archive recorded for
        it, and an archive may carry several. Counting ``source = "import"`` would match no
        document at all and report ``0`` in no collection, which is the *healthy* answer to a
        question that was never asked: exactly the confident zero ``None`` exists to keep out
        of this field. A per-source total would mean threading the manifest's source set out
        through the ingest port, and the question an operator has after restoring an archive is
        about the workspace rather than about one of its sources — which is what ``doctor``'s
        ``collection-membership`` check answers, over all of it.
        """
        started = time.monotonic()
        path = _local(source)
        if not await asyncio.to_thread(path.exists):
            msg = f"no such archive: {path}"
            raise UnknownEntityError(msg)
        ingestion = await self._backend.ingestion()
        imported = await ingestion.import_archive(path, force=force)
        payload = _ingest_payload(imported, started)
        if (
            payload.retry_required
            and payload.incomplete_reason is not None
            and payload.incomplete_reason.type == "CapacityRefusedError"
            and not force
        ):
            payload = payload.model_copy(
                update={
                    "incomplete_reason": payload.incomplete_reason.model_copy(
                        update={
                            "hint": (
                                "Free durable ingest capacity or raise the configured limit, "
                                "then retry this archive import with force enabled."
                            )
                        }
                    )
                }
            )
        return payload

    async def reset_index(self) -> r.ResetReport:
        """Delete derived chunks and vectors while retaining durable source snapshots.

        Disruptive until an offline rebuild republishes search state, so the CLI requires
        ``--yes``. The MCP and HTTP forms expose only the aggregate dry run.
        """
        maintenance = await self._backend.maintenance()
        outcome = await maintenance.reset_index()
        return r.ResetReport(
            documents=outcome.documents,
            chunks=outcome.chunks,
            vectors_removed=bool(
                outcome.vector_rows or outcome.publications or outcome.vector_store_removed
            ),
            vector_rows_removed=outcome.vector_rows,
            publications_removed=outcome.publications,
            memberships_removed=outcome.memberships,
            generations_terminalized=outcome.generations_terminalized,
            vector_store_removed=outcome.vector_store_removed,
            fingerprints_cleared=outcome.fingerprints_cleared,
            runtime_cache_invalidated=outcome.runtime_cache_invalidated,
            snapshots_retained=outcome.snapshots_retained,
        )

    async def lifecycle_reset_derived(self, *, dry_run: bool = False) -> r.LifecycleReport:
        maintenance = await self._backend.maintenance()
        if dry_run:
            return _lifecycle_plan_report(await maintenance.plan_reset_derived())
        return _lifecycle_outcome_report(await maintenance.reset_derived())

    async def lifecycle_cleanup_generations(self, *, dry_run: bool = False) -> r.LifecycleReport:
        maintenance = await self._backend.maintenance()
        if dry_run:
            return _lifecycle_plan_report(await maintenance.plan_derived_generation_cleanup())
        return _lifecycle_outcome_report(await maintenance.cleanup_derived_generations())

    async def lifecycle_release_history(
        self, cutoff: datetime, *, dry_run: bool = False
    ) -> r.LifecycleReport:
        if cutoff.tzinfo is None or cutoff.utcoffset() is None:
            raise PolicyError("source history retention cutoff must include a UTC offset")
        maintenance = await self._backend.maintenance()
        if dry_run:
            return _lifecycle_plan_report(await maintenance.plan_source_history_release(cutoff))
        return _lifecycle_outcome_report(await maintenance.release_source_history(cutoff))

    async def lifecycle_delete_snapshot(
        self,
        run_id: str,
        *,
        confirmation: str | None = None,
        dry_run: bool = True,
    ) -> r.LifecycleReport:
        maintenance = await self._backend.maintenance()
        if dry_run:
            return _lifecycle_plan_report(await maintenance.plan_snapshot_deletion(run_id))
        if confirmation is None:
            raise PolicyError(
                "snapshot deletion requires the confirmation token printed by its dry run"
            )
        return _lifecycle_outcome_report(
            await maintenance.delete_snapshot(run_id, confirmation=confirmation)
        )

    async def initialize(self, *, force: bool = False) -> r.InitReport:
        """Write a starting configuration, choosing what this machine can actually run.

        The hardware probe picks the embedding backend rather than recommending one, because
        a default that is wrong for the machine is discovered at the first ingest, and by then
        a corpus has been indexed with it.

        **It also pre-seeds the two artifacts no wheel ships**, through the same calls ``doctor
        --fix`` makes, so ``init`` and the repair cannot come to mean different things. The
        grammar pack fetches grammars per language on first use, which would make a file chunk
        one way on a machine that reached the network and another way on a machine that did
        not; ``tiktoken`` fetches its BPE vocabularies the same way, and without one no
        ``search`` can measure a context at all. ``docs/parsing.md`` §8.1 and
        ``docs/retrieval.md`` §7.2 close both by pre-seeding at install time, and ``init`` is
        install time. Each consults its offline bundle first, so a host carrying them needs no
        network here at all.

        A pre-seed that fails is **reported, not raised.** The configuration file is written by
        then, so raising would leave a config on disk and a command that says it failed, and the
        retry would need ``--force``; the notes carry the whole failure, ``doctor`` reports it
        afterwards, and the refusal each absence produces names the command that fixes it. An
        installation with no grammars is a real state — a Markdown corpus never needs one — and
        an installation that cannot reach a blob store is one somebody has to be *told* about
        rather than one this prevents by refusing to finish writing their configuration.
        """
        path = config_file()
        if await asyncio.to_thread(path.exists) and not force:
            msg = f"{path} already exists. Pass force to overwrite it."
            raise ConfigError(msg)
        probe = hardware()
        settings = self.settings
        provider = "mlx" if probe["apple_silicon"] else "onnx"
        await asyncio.to_thread(_update_config, path, _initial_configuration(settings, provider))
        pre_seed = await self._grammar_check(fix=True)
        vocabulary_seed = await self._vocabulary_check(fix=True)
        # Reported, never fetched — and that is a decision rather than an omission. The
        # weights are the one artifact `init` does not seed: they are a gigabyte and upward,
        # and an install step that downloads one before anybody has decided to index anything
        # makes a worse first five minutes than the download itself does. What was missing was
        # the sentence saying it is still to come, and this is that sentence.
        weights = await asyncio.to_thread(self._weights_plan, provider)
        weights_check = _weights_check(weights)
        notes = [
            f"embedding backend {provider!r} chosen for {probe['machine']} on {probe['system']}",
            "bind host written as 127.0.0.1; a wider bind needs auth and an explicit flag",
            f"grammars ({pre_seed.state}): {pre_seed.detail}",
            f"vocabularies ({vocabulary_seed.state}): {vocabulary_seed.detail}",
            f"weights ({weights_check.state}): {weights_check.detail}",
        ]
        return r.InitReport(
            path=str(path),
            data_dir=str(settings.data_dir),
            embedding_provider=provider,
            embedding_model=settings.embedding.model,
            llm_provider=settings.llm.provider,
            llm_model=settings.llm.model,
            hardware=probe,
            notes=tuple(notes),
            # A field rather than something a renderer sniffs out of the note above it. The
            # note is one dim line among five and the pending download is the single fact that
            # changes what the next command feels like, so the surfaces are told it plainly
            # and each decides how loudly to say it. Read off the same plan the note above was
            # built from — one cache probe, two readers — rather than parsed back out of the
            # note: a boolean recovered from prose is a boolean that changes when somebody
            # rewords a sentence.
            weights_pending=weights is not None and not weights.present,
        )

    async def upgrade(
        self, *, version: str | None = None, skip_backup: bool = False
    ) -> r.UpgradeReport:
        """Take a backup and report exactly how to upgrade. It does not run a package manager.

        Upgrading means fetching and executing code. A surface that did that on request would
        be a remote-code-execution path reachable from a command that reads like a version
        bump, and a half-finished install of the thing holding the index is the worst possible
        moment to discover it. So the backup — the part that is dangerous to skip — happens
        here, and the install is a command a person runs.
        """
        target = version or "latest"
        backup_path: str | None = None
        if not skip_backup:
            # Named here and created by whoever writes into it. The service touches no
            # filesystem of its own: `backup` makes the directory and the one above it,
            # both 0700, and a call that never reaches storage — a fake backend, a dry run —
            # must not leave a directory behind to prove it was thinking about one.
            destination = pre_upgrade_destination(self.settings.data_dir, moment=int(time.time()))
            backup_path = (await self.backup(destination)).path
        specifier = f"manicule=={version}" if version else "manicule"
        return r.UpgradeReport(
            current=CORE_VERSION,
            target=target,
            latest=None,
            backup=backup_path,
            performed=False,
            detail=(
                f"run `uv tool install --force {specifier}` to upgrade. manicule does not "
                f"install itself: that is fetching and running code, and a failure part-way "
                f"leaves the installation holding your index broken."
            ),
        )

    # --- conversations --------------------------------------------------------------------

    async def conversation_create(self, *, title: str | None = None) -> r.ConversationSummary:
        """Start a conversation in this workspace, owned by the person who started it."""
        store = await self._backend.conversations()
        identifier = await store.create_conversation(user_id=current().user_id, title=title)
        record = await store.get_conversation(identifier)
        if record is None:  # pragma: no cover - the row was just written
            msg = f"conversation {identifier!r} vanished between creation and reading"
            raise ManiculeError(msg)
        return _conversation(record)

    async def conversation_list(self, *, limit: int = 50, offset: int = 0) -> r.ConversationList:
        """A page of this workspace's live conversations, most recently touched first.

        A caller whose reader set restricts them sees only the conversations they started. A
        conversation is answers, and an answer is text from the documents it was built from, so
        reading somebody else's would read documents through them.
        """
        store = await self._backend.conversations()
        owner = await self._conversation_owner()
        if owner == "":
            found: Sequence[ConversationRecord] = ()
        else:
            found = await store.list_conversations(limit=limit, offset=offset, owner=owner)
        return r.ConversationList(
            count=len(found),
            limit=limit,
            offset=offset,
            conversations=tuple(_conversation(record) for record in found),
        )

    async def conversation_messages(
        self, conversation_id: str, *, limit: int = 50
    ) -> r.ConversationMessages:
        """A conversation's turns, oldest first, as its **owner** reads them.

        Full citations, passage text included. The anonymous projection is a different method
        over a different query, and the two never meet: this one is reached only through a
        workspace-scoped handle.

        Raises:
            UnknownEntityError: No live conversation of that id in this workspace.
        """
        store = await self._backend.conversations()
        readers = await self._reader_set()
        await self._require_conversation(store, conversation_id, readers=readers)
        turns = await self._readable_turns(
            await store.history(conversation_id, limit=limit), readers
        )
        return r.ConversationMessages(
            conversation_id=conversation_id,
            count=len(turns),
            turns=tuple(
                r.ConversationTurn(
                    role=turn.role,
                    content=turn.content,
                    citations=tuple(_citation(citation) for citation in turn.citations),
                )
                for turn in turns
            ),
        )

    async def conversation_rename(self, conversation_id: str, title: str) -> r.ConversationRenamed:
        """Retitle a conversation.

        Raises:
            ConfigError: The title is empty.
            UnknownEntityError: No live conversation of that id in this workspace.
        """
        wanted = title.strip()
        if not wanted:
            msg = "a conversation title cannot be empty"
            raise ConfigError(msg)
        store = await self._backend.conversations()
        await self._require_conversation(store, conversation_id)
        if not await store.rename_conversation(conversation_id, wanted):
            raise _no_conversation(conversation_id, self.workspace)
        return r.ConversationRenamed(conversation_id=conversation_id, title=wanted)

    async def conversation_delete(self, conversation_id: str) -> r.ConversationDeleted:
        """Soft-delete a conversation, which also revokes any share link over it.

        Raises:
            UnknownEntityError: No live conversation of that id in this workspace.
        """
        store = await self._backend.conversations()
        await self._require_conversation(store, conversation_id)
        if not await store.soft_delete_conversation(conversation_id):
            raise _no_conversation(conversation_id, self.workspace)
        await self._audit(
            "conversation.deleted",
            details={"conversation_id": conversation_id},
        )
        return r.ConversationDeleted(conversation_id=conversation_id, deleted=True)

    async def conversation_share(
        self, conversation_id: str, *, ttl_s: int | None = None
    ) -> r.ShareCreated:
        """Mint a share link, and return the only copy of its token.

        Every bound comes from :mod:`manicule.generation.sharing` and the store, not from
        here: sharing must be switched on, the requested lifetime is clamped to
        ``security.sharing.link_ttl_s``, and the store re-checks the ceiling because a
        :class:`~manicule.generation.sharing.ShareLink` is an ordinary value object a caller
        could have built by hand.

        Minting **replaces** any previous link, so the old token stops working immediately and
        the new one is a fresh snapshot.

        Raises:
            PolicyError: ``security.sharing.enabled`` is false.
            ValueError: The requested lifetime is not positive.
            UnknownEntityError: No live conversation of that id in this workspace.
        """
        from manicule.generation.sharing import (  # noqa: PLC0415 - only sharing needs it
            new_share,
            require_sharing_enabled,
        )

        sharing = self.settings.security.sharing
        require_sharing_enabled(sharing.enabled)
        await self._require_no_reader_gates_to_share()
        link = new_share(
            conversation_id,
            ttl_s=ttl_s if ttl_s is not None else sharing.link_ttl_s,
            # Always passed. It was optional once, no production caller supplied it, and the
            # clamp therefore never ran — so a hundred-year link minted cleanly.
            maximum_ttl_s=sharing.link_ttl_s,
        )
        store = await self._backend.conversations()
        if not await store.create_share(link, maximum_ttl_s=sharing.link_ttl_s):
            raise _no_conversation(conversation_id, self.workspace)
        await self._audit(
            "conversation.shared",
            details={"conversation_id": conversation_id, "expires_at": link.expires_at.isoformat()},
        )
        return r.ShareCreated(
            conversation_id=conversation_id,
            token=link.token,
            path=link.path,
            expires_at=link.expires_at.isoformat(),
            shared_at=link.shared_at.isoformat(),
        )

    async def conversation_unshare(self, conversation_id: str) -> r.ShareRevoked:
        """Revoke a share link by clearing the stored hash.

        Raises:
            UnknownEntityError: No conversation of that id in this workspace.
        """
        store = await self._backend.conversations()
        await self._require_conversation(store, conversation_id)
        if not await store.revoke_share(conversation_id):
            raise _no_conversation(conversation_id, self.workspace)
        await self._audit("conversation.unshared", details={"conversation_id": conversation_id})
        return r.ShareRevoked(conversation_id=conversation_id, revoked=True)

    async def shared_conversation(self, token: str) -> r.SharedConversation:
        """Read a shared conversation from its token, as an anonymous viewer.

        **The only path to conversation data that does not require a workspace membership**,
        and it is deliberately shaped so that holding the token is the whole of what it can
        do. The token is hashed before it reaches storage, the store resolves it in one
        statement with expiry, revocation, soft-delete and the snapshot boundary as predicates
        of that same statement, and what comes back is already citation *labels*.

        An unknown token, an expired one, a revoked one, a deleted conversation and sharing
        being switched off all produce the same empty result. Distinguishing them for an
        unauthenticated caller tells them which of their guesses was closest.
        """
        from datetime import UTC, datetime  # noqa: PLC0415 - only this method needs the clock

        from manicule.generation.sharing import hash_token  # noqa: PLC0415

        store = await self._backend.conversations()
        turns = await store.shared_conversation(
            hash_token(token) if token else "",
            now=datetime.now(UTC),
            # Read from configuration on the *read* path, not only at minting: an operator
            # switching sharing off has decided the disclosure already made is the problem.
            # And off while any document here is restricted to some of its readers: a link is
            # read by whoever holds it, so it can honor no reader set, and a link minted before
            # the restriction would otherwise go on serving what it now covers.
            sharing_enabled=self.settings.security.sharing.enabled
            and not await self._reader_gates_in_force(),
        )
        return r.SharedConversation(
            count=len(turns),
            turns=tuple(
                r.SharedTurnPayload(
                    role=turn.role,
                    content=turn.content,
                    citations=tuple(
                        r.SharedCitationLabel(
                            slot=label.slot,
                            title=label.title,
                            heading_path=label.heading_path,
                            location=label.location,
                            verification=label.verification.value,
                        )
                        for label in turn.citations
                    ),
                )
                for turn in turns
            ),
        )

    async def chat_feedback(
        self, message_id: str, *, feedback: str, reason: str | None = None, comment: str = ""
    ) -> r.FeedbackRecorded:
        """Rate one answer.

        Raises:
            ConfigError: The rating or the reason is not one manicule has.
            UnknownEntityError: No such message in this workspace.
        """
        from manicule.generation.ports import Feedback, FeedbackReason  # noqa: PLC0415

        try:
            rating = Feedback(feedback)
        except ValueError as exc:
            allowed = ", ".join(item.value for item in Feedback)
            msg = f"no such feedback {feedback!r}. Available: {allowed}"
            raise ConfigError(msg) from exc
        chosen: FeedbackReason | None = None
        if reason:
            try:
                chosen = FeedbackReason(reason)
            except ValueError as exc:
                allowed = ", ".join(item.value for item in FeedbackReason)
                msg = f"no such feedback reason {reason!r}. Available: {allowed}"
                raise ConfigError(msg) from exc
        store = await self._backend.conversations()
        # A restricted caller rates only answers in conversations they started, and is refused
        # anyone else's with the same words as a message that does not exist.
        owner = await self._conversation_owner()
        if owner == "" or not await store.record_feedback(
            message_id, feedback=rating, reason=chosen, comment=comment, owner=owner
        ):
            msg = (
                f"no message {message_id!r} in workspace {self.workspace!r}. Feedback on an id "
                f"that matched nothing is accepted and never seen again, so it is refused."
            )
            raise UnknownEntityError(msg)
        return r.FeedbackRecorded(message_id=message_id, recorded=True, feedback=rating.value)

    async def _require_conversation(
        self,
        store: Conversing,
        conversation_id: str,
        *,
        readers: frozenset[str] | _Unresolved | None = UNRESOLVED,
    ) -> None:
        """Refuse a conversation that is not there — or, for a restricted caller, not theirs.

        Both refusals are the same refusal, so a restricted caller learns nothing about a
        conversation they may not open by asking for it.
        """
        record = await store.get_conversation(conversation_id)
        owner = await self._conversation_owner(readers)
        if record is None or (owner is not None and record.user_id != owner):
            raise _no_conversation(conversation_id, self.workspace)

    async def _conversation_owner(
        self, readers: frozenset[str] | _Unresolved | None = UNRESOLVED
    ) -> str | None:
        """Whose conversations the caller may open: ``None`` for anyone's, ``""`` for nobody's.

        Anyone's for a caller no reader gate applies to, as before readers existed. Their own,
        for a restricted caller who is a person. Nobody's for a restricted caller who is not —
        a key nobody owns has started no conversation. ``readers`` is the reader set when the
        operation has already resolved it, so it is not resolved twice.
        """
        held = await self._reader_set() if isinstance(readers, _Unresolved) else readers
        if held is None:
            return None
        return current().user_id or ""

    async def _readable_turns(
        self, turns: Sequence[Turn], readers: frozenset[str] | None
    ) -> Sequence[Turn]:
        """The turns of a conversation the caller may read now.

        An answer is withheld whole, its text included, unless every document it was built from
        — every one whose passages reached the model, cited or not — and every document it cites
        is one the caller may read. An answer whose provenance was never recorded is withheld
        too: what it was built from cannot be named, so it cannot be vouched for. A question is
        the asker's own text and is always shown. For a caller no gate applies to, every turn.
        """
        if readers is None:
            return turns
        named = {
            document_id
            for turn in turns
            for document_id in (
                *(citation.document_id for citation in turn.citations),
                *(turn.context_documents or ()),
            )
        }
        store = await self._backend.documents()
        readable = (
            await store.readable_document_ids(named, readers)
            if isinstance(store, ReaderStore)
            else frozenset[str]()
        )

        def shown(turn: Turn) -> bool:
            if turn.role != "assistant":
                return True
            if turn.context_documents is None:
                return False
            built = {*turn.context_documents, *(c.document_id for c in turn.citations)}
            return built <= readable

        return [turn for turn in turns if shown(turn)]

    async def _reader_gates_in_force(self) -> bool:
        """Whether any document of this workspace is restricted to some of its readers."""
        store = await self._backend.documents()
        return isinstance(store, ReaderStore) and await store.has_reader_gates()

    async def _require_no_reader_gates_to_share(self) -> None:
        """Refuse to mint a share link while any document here is restricted.

        Raises:
            PolicyError: A document of this workspace carries a reader gate.
        """
        if await self._reader_gates_in_force():
            msg = (
                "conversations cannot be shared while some of this workspace's documents are "
                "restricted to some of its readers. A share link is read by whoever holds it, "
                "so it cannot honor a reader set."
            )
            raise PolicyError(msg)

    # --- collections ----------------------------------------------------------------------

    async def collection_create(
        self,
        name: str,
        *,
        description: str | None = None,
        rule: CollectionRule | None = None,
    ) -> r.CollectionSummary:
        """Create a collection. A duplicate name is refused rather than merged.

        Raises:
            ValueError: The name is empty once normalized.
            NameInUseError: A collection of that name already exists here.
        """
        store = await self._backend.organization()
        created = _collection(
            await store.create_collection(name, description=description, rule=rule)
        )
        await self._audit(
            "collection.created", details={"collection_id": created.id, "name": created.name}
        )
        return created

    async def collection_list(self) -> r.CollectionList:
        """Every collection in this workspace."""
        store = await self._backend.organization()
        found = await store.list_collections()
        return r.CollectionList(
            count=len(found), collections=tuple(_collection(item) for item in found)
        )

    async def collection_delete(self, collection_id: str) -> r.CollectionDeleted:
        """Delete a collection. The documents in it are untouched.

        Raises:
            UnknownEntityError: No such collection in this workspace.
        """
        store = await self._backend.organization()
        await store.delete_collection(collection_id)
        await self._audit("collection.deleted", details={"collection_id": collection_id})
        return r.CollectionDeleted(collection_id=collection_id, deleted=True)

    async def collection_add(
        self, collection_id: str, document_ids: Sequence[str]
    ) -> r.CollectionMembership:
        """Add documents to a collection.

        Raises:
            UnknownEntityError: No such collection, or a document this workspace cannot see —
                which, for a caller whose reader set restricts them, includes one they may not
                read.
        """
        await self._require_readable_ids(list(document_ids))
        store = await self._backend.organization()
        changed = await store.add_to_collection(collection_id, list(document_ids))
        return r.CollectionMembership(
            collection_id=collection_id, changed=changed, document_ids=tuple(document_ids)
        )

    async def collection_remove(
        self, collection_id: str, document_ids: Sequence[str]
    ) -> r.CollectionMembership:
        """Remove documents from a collection.

        Raises:
            UnknownEntityError: No such collection in this workspace, or a document the caller
                may not read.
        """
        await self._require_readable_ids(list(document_ids))
        store = await self._backend.organization()
        changed = await store.remove_from_collection(collection_id, list(document_ids))
        return r.CollectionMembership(
            collection_id=collection_id, changed=changed, document_ids=tuple(document_ids)
        )

    async def collection_rename(self, collection_id: str, name: str) -> r.CollectionSummary:
        """Rename a collection. Nothing is re-indexed and no membership moves.

        A name is a label on a row. The documents, their chunks and their embeddings are
        reached through ``collection_documents`` and the rule, neither of which mentions the
        name — so renaming cannot invalidate an embedding, and there is deliberately no
        re-index path from here for a later change to accidentally wire one up.

        Raises:
            ValueError: The name is empty once normalized.
            UnknownEntityError: No such collection in this workspace.
            NameInUseError: Another collection here already has that name.
        """
        store = await self._backend.organization()
        return _collection(await store.rename_collection(collection_id, name))

    async def collection_update(
        self, collection_id: str, *, description: str
    ) -> r.CollectionSummary:
        """Set a collection's description, leaving its membership alone.

        **``description`` has no default, and that is the whole point.** It used to default to
        ``None``, which meant every surface could reach this verb without mentioning the field
        — and ``describe_collection`` writes whatever it is given, so ``collection update <id>``
        with no arguments silently erased the description it was named for changing. A verb
        that destroys by omission is one the caller cannot be careful about. Required here, so
        a surface that forgets to pass it fails to call rather than quietly clearing.

        An empty string clears it, and clearing is therefore something asked for rather than
        something that happens. It is stored as ``None`` so that "no description" has one
        spelling on the wire instead of two that render differently.

        Raises:
            UnknownEntityError: No such collection in this workspace.
        """
        store = await self._backend.organization()
        return _collection(await store.describe_collection(collection_id, description or None))

    async def collection_rule_show(self, collection_id: str) -> r.CollectionSummary:
        """Return a collection and its current stored rule without evaluating membership."""
        store = await self._backend.organization()
        collection = await store.get_collection(collection_id)
        if collection is None:
            msg = f"no collection {collection_id!r} in workspace {self.workspace!r}"
            raise UnknownEntityError(msg)
        return _collection(collection)

    async def collection_rule_set(
        self, collection_id: str, rule: CollectionRule
    ) -> r.CollectionSummary:
        """Attach or replace a rule. Membership remains evaluated by the store on reads."""
        store = await self._backend.organization()
        return _collection(await store.set_collection_rule(collection_id, rule))

    async def collection_rule_clear(self, collection_id: str) -> r.CollectionSummary:
        """Remove a rule while preserving every manually added membership."""
        store = await self._backend.organization()
        return _collection(await store.set_collection_rule(collection_id, None))

    async def collection_counts(self, collection_id: str) -> r.CollectionCounts:
        """How many documents and chunks a collection holds, counted now.

        Both numbers are computed rather than stored. A rule-driven collection has no
        materialized membership to count, and a remembered total would keep reporting the day
        it was written.

        Raises:
            UnknownEntityError: No such collection in this workspace.
            CrossWorkspaceError: A document came back whose id was not minted here.
        """
        store = await self._backend.organization()
        collection = await store.get_collection(collection_id)
        if collection is None:
            msg = f"no collection {collection_id!r} in workspace {self.workspace!r}"
            raise UnknownEntityError(msg)

        # Counted by paging the membership rather than by a second ``COUNT`` statement.
        # ``collection_documents`` is built on the one clause that expresses membership —
        # manual rows unioned with whatever the rule selects — and a bespoke counting query
        # would be a second reader of the same rule, free to drift from it. A number that
        # disagrees with the list it claims to count is worse than a slower number.
        chunks = await self._backend.documents()
        readers = await self._reader_set()
        documents = 0
        counted = 0
        offset = 0
        while True:
            # Counted over what the caller may read. A member they may not read is not one they
            # may learn exists, and a total is exactly how they would learn it.
            page = require_readable(
                readers,
                require_owned(
                    self.workspace,
                    await store.collection_documents(
                        collection_id, limit=_COUNT_PAGE, offset=offset, readers=readers
                    ),
                ),
            )
            if not page:
                break
            documents += len(page)
            if isinstance(chunks, CountsDocumentChunks):
                counted += await chunks.count_document_chunks([document.id for document in page])
            else:
                for document in page:
                    counted += await chunks.count_chunks(document.id)
            if len(page) < _COUNT_PAGE:
                break
            offset += len(page)
        return r.CollectionCounts(
            collection_id=collection_id,
            name=collection.name,
            documents=documents,
            chunks=counted,
        )

    async def collection_orphans(self, *, delete: bool = False) -> r.CollectionOrphans:
        """Live documents belonging to no collection, reported and optionally trashed.

        **Reporting is the default and deletion has to be asked for by name.** In a corpus
        where collections are optional, "in no collection" describes most of it, so a verb
        that deleted on sight would be one keystroke from emptying the workspace. The report
        is what a caller sees first, and it names what would go.

        **Deletion is into the trash**, the same soft delete ``document_delete`` performs
        without ``hard``. So this operation removes documents from the live corpus and from
        search, and every one of them can still be restored — which is the difference between
        an explicit cleanup and an irreversible one. Emptying the trash is a separate verb
        that already exists, and it stays separate.

        This is deliberately not on the HTTP API and not an MCP tool. It destroys data, and
        this project keeps that class of operation on the command line, where a person is
        present — the same rule that keeps ``reset-index``, ``backup`` and ``import`` off
        both surfaces.

        Raises:
            CrossWorkspaceError: A document came back whose id was not minted here.
        """
        store = await self._backend.organization()
        documents = await self._backend.documents()
        scope = Filter(workspace_ids=frozenset({self.workspace}))

        # The whole workspace, paged, with no cap. A capped sweep would report a count that
        # is a floor rather than a total, and ``deleted: true`` beside it would say the
        # cleanup was done when it had run out of page. This walks until the corpus ends.
        orphans: list[str] = []
        offset = 0
        while True:
            page = require_owned(
                self.workspace,
                await documents.list_documents(scope, limit=_COUNT_PAGE, offset=offset),
            )
            if not page:
                break
            for document in page:
                if not await store.collections_for(document.id):
                    orphans.append(document.id)
            if len(page) < _COUNT_PAGE:
                break
            offset += len(page)

        if delete:
            for document_id in orphans:
                await documents.soft_delete_document(document_id)
        return r.CollectionOrphans(count=len(orphans), deleted=delete, document_ids=tuple(orphans))

    async def collection_documents(
        self, collection_id: str, *, limit: int = 50, offset: int = 0
    ) -> r.DocumentList:
        """A page of a collection's documents, checked on the way out like every other read.

        Raises:
            UnknownEntityError: No such collection in this workspace.
            CrossWorkspaceError: A document came back whose id was not minted here.
        """
        store = await self._backend.organization()
        if await store.get_collection(collection_id) is None:
            msg = f"no collection {collection_id!r} in workspace {self.workspace!r}"
            raise UnknownEntityError(msg)
        readers = await self._reader_set()
        found = require_readable(
            readers,
            require_owned(
                self.workspace,
                await store.collection_documents(
                    collection_id, limit=limit, offset=offset, readers=readers
                ),
            ),
        )
        return r.DocumentList(
            count=len(found),
            limit=limit,
            offset=offset,
            documents=tuple(_summary(document) for document in found),
        )

    # --- tags -----------------------------------------------------------------------------

    async def tag_create(self, name: str, *, color: str | None = None) -> r.TagSummary:
        """Create a tag, or return the existing one of that name. Idempotent by design.

        Raises:
            ValueError: The name is empty once normalized.
        """
        store = await self._backend.organization()
        return _tag(await store.ensure_tag(name, color=color))

    async def tag_list(self) -> r.TagList:
        """Every tag in this workspace."""
        store = await self._backend.organization()
        found = await store.list_tags()
        return r.TagList(count=len(found), tags=tuple(_tag(item) for item in found))

    async def tag_delete(self, tag_id: str) -> r.TagDeleted:
        """Delete a tag. Documents keep their other tags.

        Raises:
            UnknownEntityError: No such tag in this workspace.
        """
        store = await self._backend.organization()
        await store.delete_tag(tag_id)
        return r.TagDeleted(tag_id=tag_id, deleted=True)

    async def document_tag(self, document_id: str, tag_ids: Sequence[str]) -> r.DocumentTags:
        """Apply tags to a document.

        Raises:
            UnknownEntityError: No such document or tag in this workspace.
        """
        await self._require_document(document_id)
        store = await self._backend.organization()
        changed = await store.tag_document(document_id, list(tag_ids))
        return r.DocumentTags(
            document_id=document_id,
            changed=changed,
            tags=tuple(_tag(item) for item in await store.tags_for(document_id)),
        )

    async def document_untag(self, document_id: str, tag_ids: Sequence[str]) -> r.DocumentTags:
        """Remove tags from a document.

        Raises:
            UnknownEntityError: No such document in this workspace.
        """
        await self._require_document(document_id)
        store = await self._backend.organization()
        changed = await store.untag_document(document_id, list(tag_ids))
        return r.DocumentTags(
            document_id=document_id,
            changed=changed,
            tags=tuple(_tag(item) for item in await store.tags_for(document_id)),
        )

    # --- readers --------------------------------------------------------------------------

    async def reader_group_create(self, name: str) -> r.ReaderGroupSummary:
        """Make an empty reader group.

        Raises:
            PolicyError: The caller is not an administrator.
            NameInUseError: A group by that name exists here already.
        """
        store = await self._reader_admin("create a reader group")
        group = await store.create_reader_group(name)
        await self._audit("readers.group_created", details={"group": group.id})
        return _reader_group(group)

    async def reader_group_list(self) -> r.ReaderGroupList:
        """Every reader group here, and every source granted to any of them.

        Raises:
            PolicyError: The caller is not an administrator.
        """
        store = await self._reader_admin("list reader groups")
        groups = tuple(_reader_group(group) for group in await store.list_reader_groups())
        return r.ReaderGroupList(
            count=len(groups), groups=groups, grants=dict(await store.source_grants())
        )

    async def reader_group_delete(self, group: str) -> r.ReaderGroupDeleted:
        """Delete a reader group no source is granted to.

        Raises:
            PolicyError: The caller is not an administrator, or a source is granted to it.
            UnknownEntityError: No such group here.
        """
        store = await self._reader_admin("delete a reader group")
        deleted = await store.delete_reader_group(group)
        await self._audit("readers.group_deleted", details={"group": deleted.id})
        return r.ReaderGroupDeleted(group=_reader_group(deleted), deleted=True)

    async def reader_group_add(self, group: str, users: Sequence[str]) -> r.ReaderGroupSummary:
        """Put members of this workspace in a reader group.

        Each person is named as :meth:`user_update` names one — an id, a handle, or an address
        that names exactly one member — and every one is resolved before any is added.

        Raises:
            PolicyError: The caller is not an administrator.
            UnknownEntityError: No such group, or a name that is no member of this workspace.
            AmbiguousHandleError: An address names more than one member.
        """
        store = await self._reader_admin("change a reader group")
        members = [(await self._member(user)).id for user in users]
        changed = await store.add_reader_group_members(group, members)
        await self._audit("readers.members_added", details={"group": changed.id, "users": members})
        return _reader_group(changed)

    async def reader_group_remove(self, group: str, users: Sequence[str]) -> r.ReaderGroupSummary:
        """Take members of this workspace out of a reader group.

        Raises:
            PolicyError: The caller is not an administrator.
            UnknownEntityError: No such group, or a name that is no member of this workspace.
            AmbiguousHandleError: An address names more than one member.
        """
        store = await self._reader_admin("change a reader group")
        members = [(await self._member(user)).id for user in users]
        changed = await store.remove_reader_group_members(group, members)
        await self._audit(
            "readers.members_removed", details={"group": changed.id, "users": members}
        )
        return _reader_group(changed)

    async def source_grant(self, source: str, groups: Sequence[str]) -> r.SourceReaders:
        """Restrict a source to the members of ``groups``, in addition to any already granted.

        From the next query on, a document of ``source`` is readable only by a member of a
        group it is granted to.

        Raises:
            PolicyError: The caller is not an administrator.
            ValueError: No source, or no group, was named.
            UnknownEntityError: A group named is not one of this workspace's. Nothing is
                granted.
        """
        store = await self._reader_admin("grant a source")
        named = _source_and_groups(source, groups)
        await self._require_known_source(named)
        granted = await store.grant_source(named, list(groups))
        await self._audit("readers.source_granted", details={"source": named, "groups": granted})
        return r.SourceReaders(source=named, groups=granted, restricted=bool(granted))

    async def source_revoke(self, source: str, groups: Sequence[str]) -> r.SourceReaders:
        """Revoke a source from ``groups``. Revoking its last grant opens it to every reader.

        Raises:
            PolicyError: The caller is not an administrator.
            ValueError: No source, or no group, was named.
            UnknownEntityError: A group named is not one of this workspace's.
        """
        store = await self._reader_admin("revoke a source")
        named = _source_and_groups(source, groups)
        granted = await store.revoke_source(named, list(groups))
        await self._audit("readers.source_revoked", details={"source": named, "groups": granted})
        return r.SourceReaders(source=named, groups=granted, restricted=bool(granted))

    async def _require_known_source(self, source: str) -> None:
        """Refuse a grant on a source this workspace has never heard of.

        A source is known when it is a configured connector instance or when a document here
        names it. A grant on a misspelled source would report the source restricted while every
        document of the real one stayed readable by everyone.

        Raises:
            UnknownEntityError: Neither. The message lists the sources that are known.
        """
        documents = await self._backend.documents()
        known = set(self.settings.connectors) | set(
            (await documents.document_statistics()).get("by_source", {})
        )
        if source not in known:
            listed = ", ".join(repr(name) for name in sorted(known)) or "none"
            msg = (
                f"no source {source!r} in workspace {self.workspace!r}: it is neither a "
                f"configured connector nor the source of any document. Known sources: "
                f"{listed}. A grant on a name nothing uses would restrict nothing."
            )
            raise UnknownEntityError(msg)

    async def _reader_admin(self, action: str) -> ReaderStore:
        """This workspace's reader store, for an administrator.

        Checked here as well as at each surface, for :meth:`_require_admin_to_span`'s reason:
        who may read what is an administrator's decision on every surface at once.

        Raises:
            PolicyError: The caller is not an administrator.
            ConfigError: The document store keeps no reader groups.
        """
        caller = current()
        if not caller.holds(Role.ADMIN):
            held = caller.role.value if caller.role is not None else "none"
            msg = f"to {action} needs the 'admin' role, and this caller holds {held!r}."
            raise PolicyError(msg)
        store = await self._backend.documents()
        if not isinstance(store, ReaderStore):
            msg = (
                f"the configured document store {type(store).__name__} keeps no reader groups, "
                f"so every document it holds is readable by every reader of the workspace."
            )
            raise ConfigError(msg)
        return store

    # --- the trash ------------------------------------------------------------------------

    async def document_trash(self, *, limit: int = 50, offset: int = 0) -> r.TrashList:
        """What is in the trash, longest-deleted first — the order the sweep will take them.

        Raises:
            CrossWorkspaceError: A document came back whose id was not minted here.
        """
        store = await self._backend.organization()
        entries = await store.list_trash(
            grace_s=self.settings.ingest.soft_delete_grace_s, limit=limit, offset=offset
        )
        require_owned(self.workspace, [entry.document for entry in entries])
        entries = await self._readable_entries(entries)
        return r.TrashList(
            count=len(entries),
            limit=limit,
            offset=offset,
            documents=tuple(
                r.TrashedDocument(
                    document=_summary(entry.document),
                    deleted_at=entry.deleted_at.isoformat(),
                    purged=entry.purged,
                    restorable_until=(
                        entry.restorable_until.isoformat() if entry.restorable_until else None
                    ),
                    free_restore=entry.free_restore,
                )
                for entry in entries
            ),
        )

    async def document_restore(self, document_id: str) -> r.DocumentRestored:
        """Take a document out of the trash, and say what that achieved.

        Raises:
            UnknownEntityError: Nothing was restored. The reason is in the message: no such
                document, or one that is not in the trash.
        """
        await self._require_readable_ids([document_id])
        store = await self._backend.organization()
        restoration = await store.restore_document(document_id)
        if not restoration.restored:
            raise UnknownEntityError(restoration.reason)
        return r.DocumentRestored(
            document_id=restoration.document_id,
            restored=True,
            needs_reparse=restoration.needs_reparse,
            reason=restoration.reason,
        )

    async def _readable_entries(self, entries: Sequence[TrashEntry]) -> Sequence[TrashEntry]:
        """The trash entries whose document the caller may read.

        Filtered after the page is read, so a restricted caller's page of the trash can hold
        fewer than ``limit`` entries while more remain. The trash is an administrative view of
        what is about to be purged, and a short page is the honest cost of not naming a
        document the caller may not read; ``count`` reports what the page holds.
        """
        readers = await self._reader_set()
        store = await self._backend.documents()
        if readers is None or not isinstance(store, ReaderStore):
            return entries
        readable = await store.readable_document_ids(
            [entry.document.id for entry in entries], readers
        )
        return [entry for entry in entries if entry.document.id in readable]

    # --- the workbench --------------------------------------------------------------------

    async def workbench(self, document_id: str) -> r.Workbench:
        """One document as it was chunked, for seeing what retrieval actually indexes.

        Read-only and one document at a time. A chunking problem and a retrieval problem look
        identical from a ranked list, and this is the only view that tells them apart.

        Raises:
            UnknownEntityError: No live document with that id in this workspace.
        """
        detail = await self.document_get(document_id, chunks=True)
        return r.Workbench(
            document=detail.document,
            count=len(detail.chunks),
            tokens=sum(chunk.token_count for chunk in detail.chunks),
            blocks=tuple(
                r.WorkbenchBlock(
                    id=chunk.id,
                    position=chunk.position,
                    kind=chunk.kind,
                    heading_path=chunk.heading_path,
                    token_count=chunk.token_count,
                    text=chunk.text,
                    anchor=chunk.anchor,
                )
                for chunk in detail.chunks
            ),
        )

    # --- administration -------------------------------------------------------------------

    async def query_logs(self, *, limit: int = 50, offset: int = 0) -> r.QueryLogPage:
        """A page of retrieval telemetry, newest first.

        Written by :meth:`search` and :meth:`ask_stream`, so the page describes every
        retrieval this installation ran rather than the ones one surface happened to make.
        """
        telemetry = await self._backend.telemetry()
        rows, total = await telemetry.query_logs(limit=limit, offset=offset)
        return r.QueryLogPage(
            total=total,
            count=len(rows),
            limit=limit,
            offset=offset,
            entries=tuple(
                r.QueryLogEntry(
                    id=_text(row.get("id")),
                    query=_text(row.get("query")),
                    profile=_text(row.get("profile")),
                    chunks=_int(row.get("chunks")),
                    confidence=_float_or_none(row.get("confidence")),
                    elapsed_ms=_int_or_none(row.get("elapsed_ms")),
                    created_at=_text(row.get("created_at")),
                )
                for row in rows
            ),
        )

    async def audit_log(
        self, *, limit: int = 50, offset: int = 0, event_type: str | None = None
    ) -> r.AuditPage:
        """A page of the audit trail, newest first.

        ``enabled`` is reported alongside the entries because an empty audit log means two
        different things — nothing happened, or nothing was recorded — and an operator reading
        one needs to know which.
        """
        telemetry = await self._backend.telemetry()
        rows, total = await telemetry.audit_logs(limit=limit, offset=offset, event_type=event_type)
        return r.AuditPage(
            enabled=self.settings.security.audit.enabled,
            total=total,
            count=len(rows),
            limit=limit,
            offset=offset,
            entries=tuple(
                r.AuditEntry(
                    id=_text(row.get("id")),
                    event_type=_text(row.get("event_type")),
                    actor=_text_or_none(row.get("actor")),
                    ip_address=_text_or_none(row.get("ip_address")),
                    details=_json_object(row.get("details")),
                    created_at=_text(row.get("created_at")),
                )
                for row in rows
            ),
        )

    async def security_alerts(
        self, *, unacknowledged_only: bool = False, limit: int = 50, offset: int = 0
    ) -> r.SecurityAlertList:
        """A page of recorded security alerts, newest first.

        Recorded independently of ``security.audit.enabled`` — see
        :meth:`record_security_alert` — so this list is not empty just because auditing is off.
        """
        store = await self._backend.security_alerts()
        rows, total = await store.list_alerts(
            unacknowledged_only=unacknowledged_only, limit=limit, offset=offset
        )
        return r.SecurityAlertList(
            total=total,
            count=len(rows),
            limit=limit,
            offset=offset,
            unacknowledged_only=unacknowledged_only,
            alerts=tuple(
                r.SecurityAlert(
                    id=_text(row.get("id")),
                    kind=_text(row.get("kind")),
                    subject=_text(row.get("subject")),
                    details=_json_object(row.get("details")),
                    created_at=_text(row.get("created_at")),
                    acknowledged_at=_text_or_none(row.get("acknowledged_at")),
                    acknowledged_by=_text_or_none(row.get("acknowledged_by")),
                )
                for row in rows
            ),
        )

    async def security_alert_acknowledge(self, alert_id: str) -> r.SecurityAlertAcknowledged:
        """Mark one alert acknowledged, recording who did it.

        Raises:
            UnknownEntityError: No such alert in this workspace.
        """
        store = await self._backend.security_alerts()
        actor = current().actor
        row = await store.acknowledge_alert(alert_id, by=actor)
        if row is None:
            msg = f"no security alert {alert_id!r} in workspace {self.workspace!r}"
            raise UnknownEntityError(msg)
        await self._audit("security.alert_acknowledged", details={"id": alert_id})
        return r.SecurityAlertAcknowledged(id=alert_id, acknowledged=True, acknowledged_by=actor)

    async def search_quality(self) -> r.SearchQuality:
        """What the evaluation harness has recorded, rendered by the harness itself.

        This reports; it does not measure. :mod:`manicule.evaluation` is the only thing in
        this project that decides whether one retrieval configuration beats another, and a
        second scoring path reachable over HTTP would be a number nobody could reconcile with
        the one the harness produces.

        A report built from an **example** query set is returned with ``is_evidence`` false
        and the harness's own caveat attached. An example query set is an illustration of the
        instrument, and presenting one as a measurement is the failure the harness exists to
        prevent.
        """
        from manicule.evaluation.errors import EvaluationError  # noqa: PLC0415 - only here
        from manicule.evaluation.preference import PreferenceStore  # noqa: PLC0415
        from manicule.evaluation.report import ILLUSTRATIVE, build_report  # noqa: PLC0415

        path = self.settings.data_dir / "evaluation" / "preferences.jsonl"
        store = PreferenceStore(path)
        records = await asyncio.to_thread(lambda: list(store.records()))
        if not records:
            return r.SearchQuality(
                available=False,
                path=str(path),
                caveat=(
                    f"no preference judgments have been recorded at {path}. Retrieval quality "
                    f"is measured by running the pairwise harness against a query set; there "
                    f"is no number to report until somebody has judged some pairs."
                ),
            )
        try:
            report = await asyncio.to_thread(build_report, records)
        except EvaluationError as exc:
            return r.SearchQuality(
                available=True,
                path=str(path),
                records=len(records),
                caveat=(
                    f"{len(records)} judgment(s) were recorded and no report can be built "
                    f"from them: {exc}"
                ),
            )
        return r.SearchQuality(
            available=True,
            is_evidence=report.is_evidence,
            caveat="" if report.is_evidence else ILLUSTRATIVE,
            path=str(path),
            left_label=report.left_label,
            right_label=report.right_label,
            query_set=report.query_set,
            records=report.total,
            judged=report.judged,
            report=report.render(),
        )

    async def plugin_health(self) -> r.PluginHealthReport:
        """Installed plugins, with the health of whatever each one has constructed.

        A component that has not been built yet is ``unknown`` rather than ``ok``. The
        distinction is the whole value of the report: a plugin nothing has asked for has not
        been proved healthy, and saying it is would be a diagnostic that measured nothing.
        """
        discovery = self._backend.discovery
        checks = {check.name: check for check in await self._backend.component_checks()}
        listed = await self.plugin_list()
        health: list[r.PluginHealth] = []
        for plugin in listed.plugins:
            states = [
                checks[f"component:{component.kind}:{component.name}"]
                for component in plugin.components
                if f"component:{component.kind}:{component.name}" in checks
            ]
            worst: r.CheckState = "unknown" if not states else "ok"
            details: list[str] = []
            for check in states:
                if _severity(check.state) > _severity(worst):
                    worst = check.state
                if check.detail:
                    details.append(f"{check.name}: {check.detail}")
            health.append(
                r.PluginHealth(
                    name=plugin.name,
                    version=plugin.version,
                    enabled=plugin.enabled,
                    components=len(plugin.components),
                    state=worst,
                    detail=(
                        "; ".join(details)
                        or "nothing this plugin registered has been constructed yet"
                    ),
                )
            )
        return r.PluginHealthReport(
            count=len(health),
            plugins=tuple(health),
            disabled=listed.disabled if discovery is not None else (),
        )

    # --- identity -------------------------------------------------------------------------

    async def authenticate(self, secret: str, *, address: str = "") -> r.Identity:
        """Turn a presented API key into an identity, or say plainly that it is not one.

        The whole decision lives here rather than in the surface that received the header, so
        the CLI, the MCP server and the HTTP API cannot disagree about what a valid key is.
        A key is only ever usable in the workspace it was minted for: the store is scoped, and
        a key from another tenant simply does not resolve.

        When ``security.auth.mode`` is ``none`` this reports an unauthenticated identity
        rather than inventing one — and it is the bind policy, not this method, that stops an
        unauthenticated installation being reachable from anywhere but loopback.

        Args:
            address: The presenting client's address, passed to
                :meth:`~manicule.app.ports.Keys.verify` so a key with a non-empty
                ``allowed_ips`` is refused from anywhere else.
        """
        mode = self.settings.security.auth.mode
        if mode is AuthMode.NONE:
            return r.Identity(
                authenticated=False, mode=mode.value, role="", workspace=self.workspace
            )
        if not secret:
            return r.Identity(
                authenticated=False, mode=mode.value, role="", workspace=self.workspace
            )
        keys = await self._backend.keys()
        summary = await keys.verify(secret, address=address)
        if summary is None:
            return r.Identity(
                authenticated=False, mode=mode.value, role="", workspace=self.workspace
            )
        return r.Identity(
            authenticated=True,
            mode=mode.value,
            role=summary.role,
            key_id=summary.id,
            key_name=summary.name,
            workspace=summary.workspace,
            via="key",
            user_id=summary.user_id or "",
            user_email=summary.user_email or "",
            user_name=summary.user_name or "",
            rate_limit=summary.rate_limit,
        )

    async def charge_failed_authentication(self, address: str) -> RateDecision:
        """Charge one wrong credential to ``address`` and count it toward a brute-force alert.

        The one place a guess is accounted for, whether the credential arrived in a header (the
        HTTP middleware) or in a sign-in request's body (:meth:`sign_in_with_key`). Returns the
        failed-authentication decision: ``allowed`` while the address is within budget.
        """
        decision = self.rate_limiter.charge_failed_auth(address)
        await self.record_security_alert(self.alert_monitor.record_failed_auth(address))
        return decision

    def failed_authentication_retry_after_s(self) -> float:
        """Seconds until the calling address could afford another failed authentication.

        For the ``Retry-After`` of a sign-in the service refused as rate limited: the envelope
        carries the sentence, not the number, and a body-borne credential has no middleware
        around it to add the header.
        """
        return self.rate_limiter.failed_auth_allowed(current().address).retry_after_s

    async def record_failed_authentication(self, *, credential_kind: str) -> None:
        """Audit a presented credential that did not authenticate.

        Never the credential's value — only which *kind* it was (``bearer`` or ``x-api-key``)
        — and the address is whatever :func:`~manicule.app.caller.current` reports, which the
        surface has already set with :func:`~manicule.app.caller.acting_as` before calling this.
        """
        await self._audit("auth.failed", details={"credential_kind": credential_kind})

    async def auth_providers(self) -> r.AuthProviders:
        """Which identity providers are configured, by name and type only.

        Never a client secret and never a redirect that was not configured. When the mode is
        not ``oauth`` the list is empty and ``detail`` says why, rather than advertising a
        login route that would refuse every attempt.
        """
        auth = self.settings.security.auth
        if auth.mode is not AuthMode.OAUTH:
            if key_sign_in_enabled(self.settings):
                return r.AuthProviders(
                    mode=auth.mode.value,
                    count=0,
                    key_login_path=KEY_SIGN_IN_PATH,
                    password_login_path=PASSWORD_SIGN_IN_PATH,
                    detail=(
                        "a browser signs in with a handle and password at "
                        f"POST {PASSWORD_SIGN_IN_PATH}, or by presenting one of a person's API "
                        f"keys at POST {KEY_SIGN_IN_PATH}; a program presents the key in a "
                        "header."
                    ),
                )
            return r.AuthProviders(
                mode=auth.mode.value,
                count=0,
                detail=(
                    f"security.auth.mode is {auth.mode.value!r}, so no interactive login is "
                    f"offered. Authenticate with an API key, set "
                    f"security.auth.session_secret to let a browser sign in with one, or "
                    f"configure OAuth."
                ),
            )
        # Only the providers that apply to *this* workspace. One configured for another
        # workspace is refused at its login path here, so listing it would advertise a sign-in
        # this process will not perform.
        applicable = applicable_providers(self.settings)
        return r.AuthProviders(
            mode=auth.mode.value,
            count=len(applicable),
            providers=tuple(provider.type for provider in applicable),
            login_paths=tuple(LOGIN_PATH.format(provider=provider.type) for provider in applicable),
        )

    # --- people and sessions --------------------------------------------------------------

    def sign_in_provider(self, provider_type: str) -> OAuthProvider:
        """The configured provider a browser may sign in through here, by type.

        Not an operation — it returns configuration, and the surface that asks is the one about
        to speak the provider's protocol. It is on the service so that *which* provider applies
        to this workspace is decided in one place: a login route that consulted the provider
        list itself would be a second opinion about it.

        Raises:
            UnknownEntityError: No provider of that type applies to this workspace, or sign-in
                is not the configured mode. One refusal for both, because the difference is not
                the caller's business.
        """
        provider = provider_for(self.settings, provider_type)
        if provider is None:
            msg = f"there is no sign-in through {provider_type!r} for workspace {self.workspace!r}"
            raise UnknownEntityError(msg)
        return provider

    async def sign_in(self, provider_type: str, profile: Profile) -> r.SignedIn:
        """Admit a person an identity provider has vouched for, and start their session.

        **Admission is decided on every sign-in, not only the first.** The provider's allowlist
        is consulted as it stands now, so removing an address stops that person here the next
        time; a disabled membership is refused whatever the allowlist says; and only then is the
        person recorded, made a member if they were not one — in the provider's role, that once
        — and given a session.

        The refusal says which of three categories applied and no more: see
        :class:`~manicule.core.errors.SignInRefusedError`.

        **What the audit trail keeps of a refusal is the provider and the category — never the
        address.** A refused address belongs to somebody who is not a member and never agreed to
        be recorded by this installation, and a trail is kept indefinitely and read by every
        administrator; the client address the row already carries says where the attempt came
        from. A successful sign-in names the person by id, which is what every other row that
        person causes will name them by.

        Raises:
            UnknownEntityError: No provider of that type applies here.
            SignInRefusedError: The person is not admitted, their address is unverified where
                one is required, or their membership is disabled.
        """
        provider = self.sign_in_provider(provider_type)
        if profile.provider != provider.type:
            msg = (
                f"a {profile.provider!r} identity was presented to the {provider.type!r} "
                f"sign-in; nothing was recorded"
            )
            raise ConfigError(msg)
        refusal = admission(provider, profile)
        users = await self._backend.users()
        if refusal is None:
            existing = await users.member_by_subject(profile.provider, profile.subject)
            if existing is not None and existing.disabled:
                refusal = Refusal.DISABLED
        if refusal is not None:
            await self._audit(
                "auth.login_refused",
                details={"provider": provider.type, "reason": refusal.value},
            )
            raise SignInRefusedError(REFUSALS[refusal], reason=refusal.value)
        member = await users.admit(profile, role=provider.role.value)
        self._require_member_here(member)
        session_id, expires_at, token = await users.begin_session(
            member.id, max_age_s=self.settings.security.auth.session_max_age_s
        )
        await self._audit(
            "auth.login",
            details={"user_id": member.id, "provider": provider.type, "session_id": session_id},
            actor=member.id,
        )
        return r.SignedIn(user=member, session_id=session_id, expires_at=expires_at, token=token)

    def _require_browser_sign_in(self) -> None:
        """Refuse a handle-and-password or key sign-in where no browser could be handed a cookie.

        Raises:
            UnknownEntityError: The mode is not ``api_key``, or no ``session_secret`` exists.
        """
        if not key_sign_in_enabled(self.settings):
            msg = (
                "signing in to a browser with a password or an API key is not available here. "
                "It needs security.auth.mode = 'api_key' and security.auth.session_secret set "
                f"to at least {MIN_SESSION_SECRET} characters; run `manicule doctor` to see "
                "which."
            )
            raise UnknownEntityError(msg)

    async def sign_in_with_key(self, secret: str) -> r.SignedIn:
        """Exchange an API key a person owns for a browser session.

        **The key stays the credential; the session is how a browser holds it.** A browser cannot
        attach a header to a page load, so a person presents one of their keys once and is handed
        a cookie from then on. The session is bound to the key: its role is the key's (capped by
        the person's, as the key's own would be), it is refused from addresses the key is, and
        it ends when the key is revoked or expires.

        The refusal for a key that does not work is one sentence for every way that can happen —
        unknown, revoked, expired, disabled owner, wrong address — for the reason
        :meth:`~manicule.app.ports.Keys.verify` gives. A key that works but belongs to nobody
        gets its own, because by then the caller has proved they hold it and the fix is theirs
        to ask for.

        Raises:
            UnknownEntityError: Signing in with a key is not available here: the mode is not
                ``api_key``, or no ``session_secret`` exists to sign the cookie.
            SignInRefusedError: The key is not usable, or is not a person's.
        """
        self._require_browser_sign_in()
        identity = await self.authenticate(secret, address=current().address)
        if not identity.authenticated:
            # A wrong key here is a guess, exactly as a wrong header is, and is charged to the
            # same per-address bucket and counted toward the same brute-force alert. The
            # middleware does this for headers; a key in a request body is only seen here.
            guessing = await self.charge_failed_authentication(current().address)
            if not guessing.allowed:
                msg = (
                    f"too many failed authentications from this address; retry in "
                    f"{guessing.retry_after_s:.0f}s"
                )
                raise RateLimitedError(msg, retry_after_s=guessing.retry_after_s)
            await self._audit(
                "auth.login_refused", details={"provider": "key", "reason": "key_not_usable"}
            )
            msg = (
                "that key was not accepted. It may be mistyped, revoked, expired, or limited to "
                "other addresses. Ask an administrator for a new one."
            )
            raise SignInRefusedError(msg, reason="key_not_usable")
        if not identity.user_id:
            await self._audit(
                "auth.login_refused", details={"provider": "key", "reason": "key_has_no_owner"}
            )
            msg = (
                "that key belongs to the installation rather than to a person, so it cannot "
                "start a browser session. Ask an administrator for your own: `manicule auth "
                "add-user <handle>` creates a person with a first key, and `manicule auth "
                "create-key <name> --user <handle>` mints another for one who exists."
            )
            raise SignInRefusedError(msg, reason="key_has_no_owner")
        member = await self._member(identity.user_id)
        users = await self._backend.users()
        session_id, expires_at, token = await users.begin_session(
            member.id,
            max_age_s=self.settings.security.auth.session_max_age_s,
            key_id=identity.key_id,
        )
        await self._audit(
            "auth.login",
            details={
                "user_id": member.id,
                "provider": "key",
                "key_id": identity.key_id,
                "session_id": session_id,
            },
            actor=member.id,
        )
        return r.SignedIn(user=member, session_id=session_id, expires_at=expires_at, token=token)

    async def authenticate_session(self, token: str, *, address: str = "") -> r.Identity:
        """Turn a browser's session token into an identity, or say plainly that it is not one.

        The session counterpart of :meth:`authenticate`, and deliberately the same shape: every
        way a session can be unusable — unknown, revoked, expired, another workspace's, a
        disabled person's — is one ``None`` from the store and one unauthenticated identity
        here. The role is the membership's as it stands now, read in the same statement, so a
        demotion takes effect on the demoted person's very next request.

        Only where a browser can sign in at all — see :func:`~manicule.app.people.honors_sessions`.
        Under any other configuration there is no sign-in, so a session cookie left over from
        before a configuration change is not a credential this installation accepts.

        Args:
            address: The presenting client's address. Held against ``allowed_ips`` for a session
                a key started, which is only as usable as the key was.
        """
        mode = self.settings.security.auth.mode
        unauthenticated = r.Identity(
            authenticated=False, mode=mode.value, role="", workspace=self.workspace
        )
        if not honors_sessions(self.settings) or not token:
            return unauthenticated
        users = await self._backend.users()
        member = await users.resolve_session(token, address=address)
        # The store's predicate is what refuses another workspace's session. This is the check
        # on the way out, against the row in hand, and it fails closed: a member from anywhere
        # else is an unauthenticated caller, not an error the caller could learn from.
        if member is None or member.workspace != self.workspace or member.disabled:
            return unauthenticated
        return r.Identity(
            authenticated=True,
            mode=mode.value,
            role=member.role,
            workspace=member.workspace,
            via="session",
            # The key a session started from, when one did: the request is charged to that
            # key's bucket at that key's own limit, so exchanging a capped key for a browser
            # does not lift the cap.
            key_id=member.session_key_id,
            user_id=member.id,
            user_email=member.email,
            user_name=member.name,
            rate_limit=member.session_rate_limit,
        )

    async def sign_out(self, token: str) -> r.SignedOut:
        """End one browser session on the server.

        Revoked rather than merely forgotten by the browser: a copy of the cookie taken before
        the sign-out stops working at the same moment the original does. Succeeds whether or
        not the token named a live session, because signing out twice is not an error.
        """
        ended = False
        if token:
            users = await self._backend.users()
            ended = await users.end_session(token)
        if ended:
            await self._audit("auth.logout", details={})
        return r.SignedOut(ended=ended)

    async def user_list(self) -> r.UserList:
        """Every member of this workspace, with how many browsers each is signed in with."""
        users = await self._backend.users()
        members = tuple(await users.list_members())
        for member in members:
            self._require_member_here(member)
        return r.UserList(
            count=len(members),
            admins=sum(1 for member in members if member.role == "admin" and not member.disabled),
            users=members,
        )

    async def user_update(
        self, user: str, *, role: str | None = None, disabled: bool | None = None
    ) -> r.UserUpdated:
        """Change one member's role, their standing, or both, as one change.

        Three rules, all here so that every surface has all three:

        * **A workspace that has an enabled administrator keeps one.** A change that would take
          the last one away is refused, with what to do instead. The command line gets the same
          refusal: the operator at a terminal can always promote somebody first, so the rule
          costs them an ordering rather than an ability.
        * **Nobody disables themselves.** A disable ends every session the person holds, the
          one making the request included, and revokes every key they minted — a click on one's
          own row that no longer has anybody present to undo it. Demoting oneself is allowed,
          because handing administration to somebody else is legitimate and the first rule
          already stops it from leaving nobody in charge.
        * **Disabling takes the person's credentials with it**, sessions and keys together, in
          the store's one transaction.

        Raises:
            ConfigError: Neither a role nor a standing was given, or the role is not one
                manicule has.
            UnknownEntityError: No member matches ``user`` in this workspace.
            AmbiguousHandleError: An address matched more than one member.
            PolicyError: The change would leave no enabled administrator, or a person tried
                to disable themselves.
        """
        if role is None and disabled is None:
            msg = "nothing to change: give a role, a standing (disabled or enabled), or both"
            raise ConfigError(msg)
        wanted = _role(role) if role is not None else None
        users = await self._backend.users()
        member = await self._member(user)
        caller = current()
        if disabled and caller.user_id == member.id:
            msg = (
                "you cannot disable your own membership: it would end the session making this "
                "request and revoke every key you minted, with nobody signed in to undo it. Ask "
                "another administrator, or run `manicule auth disable-user` at the command line."
            )
            raise PolicyError(msg)
        was_admin = member.role == Role.ADMIN.value and not member.disabled
        new_role = wanted.value if wanted is not None else member.role
        new_disabled = disabled if disabled is not None else member.disabled
        stays_admin = new_role == Role.ADMIN.value and not new_disabled
        if was_admin and not stays_admin and await users.count_admins() <= 1:
            raise PolicyError(LAST_ADMIN.format(who=member.id, workspace=self.workspace))
        change = await users.update_member(
            member.id, role=wanted.value if wanted is not None else None, disabled=disabled
        )
        self._require_member_here(change.member)
        if change.member.role != change.previous_role:
            await self._audit(
                "user.role_changed",
                details={
                    "user_id": change.member.id,
                    "from": change.previous_role,
                    "to": change.member.role,
                },
            )
        if change.member.disabled and not change.previously_disabled:
            await self._audit(
                "user.disabled",
                details={
                    "user_id": change.member.id,
                    "sessions_revoked": change.sessions_revoked,
                    "keys_revoked": change.keys_revoked,
                },
            )
        elif change.previously_disabled and not change.member.disabled:
            await self._audit("user.enabled", details={"user_id": change.member.id})
        return r.UserUpdated(
            user=change.member,
            previous_role=change.previous_role,
            previously_disabled=change.previously_disabled,
            sessions_revoked=change.sessions_revoked,
            keys_revoked=change.keys_revoked,
        )

    async def user_create(
        self, handle: str, *, role: str = "member", password: str | None = None
    ) -> r.UserCreated:
        """Create a person in this workspace, with a password or with the first key they use.

        The handle is folded to lower case and is how the person is named from then on, at the
        command line and in ``PATCH /api/v1/auth/users/{user}``, in place of an address, and is
        what they type to sign in. Creating a handle an identity provider cannot collide with is
        what the ``local`` provider is for.

        **With a ``password``** the person signs in with it and mints their own keys from the
        browser; no key is made for them. **Without one** a first key is minted and returned
        once, for the administrator to hand over, because a person with neither can do nothing.
        Either way a password can be set later with :meth:`user_set_password`.

        Raises:
            ConfigError: The handle is empty or not made of lower-case letters, digits, ``.``,
                ``_`` and ``-``, the role is not one manicule has, or the password is not
                acceptable. Nothing is created in any of those cases.
            NameInUseError: A person with this handle is already a member here.
        """
        name = handle.strip().lower()
        if not HANDLE.fullmatch(name):
            msg = (
                f"{handle!r} is not a usable handle: use 1 to 64 lower-case letters, digits, "
                f"'.', '_' or '-', starting with a letter or digit"
            )
            raise ConfigError(msg)
        chosen = _role(role)
        stored = await self._hashed(password) if password is not None else None
        users = await self._backend.users()
        if await users.member_by_subject(LOCAL, name) is not None:
            msg = f"{name!r} is already a member of workspace {self.workspace!r}"
            raise NameInUseError(msg)
        member = await users.admit(
            Profile(provider=LOCAL, subject=name, name=name), role=chosen.value, must_be_new=True
        )
        self._require_member_here(member)
        await self._audit(
            "user.created",
            details={
                "user_id": member.id,
                "provider": LOCAL,
                "role": member.role,
                "password": stored is not None,
            },
        )
        if stored is not None:
            await users.set_password(member.id, stored)
            return r.UserCreated(user=await self._member(member.id))
        issued = await self.api_key_create(f"{name}-key", role=member.role, user=member.id)
        return r.UserCreated(user=member, key=issued.key, secret=issued.secret)

    async def _hashed(self, password: str) -> str:
        """The stored form of an acceptable password.

        Raises:
            ConfigError: The password is too short, too long, or only whitespace.
        """
        problem = passwords.refusal(password)
        if problem is not None:
            raise ConfigError(problem.message)
        return await passwords.hash_password(password)

    async def user_set_password(self, user: str, password: str) -> r.PasswordSet:
        """Set a local person's password, as an administrator.

        For a person who has none, or who has forgotten theirs: there is no emailed reset link,
        because manicule sends no mail, so recovery is an administrator choosing a new one and
        handing it over. Every browser the person was signed in with ends, so whoever held the
        old password is out. Their API keys are untouched.

        **No one is made to change it.** The person is told to, and :meth:`password_change` is
        theirs to use; nothing enforces it. See the decision recorded in ``docs/surfaces.md``.

        Raises:
            UnknownEntityError: ``user`` names nobody here.
            PolicyError: ``user`` is a person an identity provider vouches for. They have no
                password here; their provider has theirs.
            ConfigError: The password is not acceptable.
        """
        member = await self._member(user)
        if member.provider != LOCAL:
            msg = (
                f"{member.id} signs in through {member.provider}, which holds their password; "
                "only a person created here has one to set"
            )
            raise PolicyError(msg)
        stored = await self._hashed(password)
        users = await self._backend.users()
        await users.set_password(member.id, stored)
        await self._audit("user.password_set", details={"user_id": member.id})
        return r.PasswordSet(user=await self._member(member.id))

    async def _reserve_password_attempt(self) -> None:
        """Spend one failed-authentication token **before** a password is checked.

        Charged up front rather than after a failure, so a burst of concurrent guesses cannot
        all pass a budget that none of them has yet spent, each then waiting its turn to be
        hashed. A correct password is refunded (:meth:`_refund_password_attempt`). This makes a
        password the one credential a spent address is refused for even when it is correct; see
        :meth:`~manicule.app.throttle.RateLimiter.refund_failed_auth`.

        Raises:
            RateLimitedError: The address has no allowance left.
        """
        decision = self.rate_limiter.charge_failed_auth(current().address)
        if not decision.allowed:
            msg = (
                f"too many failed authentications from this address; retry in "
                f"{decision.retry_after_s:.0f}s"
            )
            raise RateLimitedError(msg, retry_after_s=decision.retry_after_s)

    def _refund_password_attempt(self) -> None:
        self.rate_limiter.refund_failed_auth(current().address)

    async def _password_failed(self, *, provider: str) -> SignInRefusedError:
        """Account for one wrong password and return the refusal to raise.

        The token was already spent by :meth:`_reserve_password_attempt`; this counts the
        failure toward the same ``brute_force`` alert a wrong key is. The sentence is the same
        for an unknown handle, a person with no password and a wrong password.
        """
        await self.record_security_alert(self.alert_monitor.record_failed_auth(current().address))
        await self._audit(
            "auth.login_refused", details={"provider": provider, "reason": "bad_credentials"}
        )
        msg = "that handle and password were not accepted"
        return SignInRefusedError(msg, reason="bad_credentials")

    async def sign_in_with_password(self, handle: str, password: str) -> r.SignedIn:
        """Sign a person created here in, with their handle and password.

        **One refusal for every way this fails** — no such handle, an identity-provider person,
        no password set, a disabled membership, a wrong password — and the same work for each:
        the hash is checked against a decoy when there is nothing to check against, so neither
        the words nor the time say which it was.

        An address that has used up its failed-authentication allowance is refused *before* the
        password is checked, which makes this the one credential a correct answer can be turned
        away for. See :meth:`~manicule.app.throttle.RateLimiter.failed_auth_allowed`. There is
        no per-person lockout: it would let anyone who knows a handle lock that person out.

        Raises:
            UnknownEntityError: Browser sign-in is not available here (see
                :func:`~manicule.app.people.key_sign_in_enabled`).
            RateLimitedError: This address has too many recent failures.
            SignInRefusedError: The handle and password were not accepted.
        """
        self._require_browser_sign_in()
        await self._reserve_password_attempt()
        name = handle.strip().lower()
        users = await self._backend.users()
        found = [
            member
            for member in await users.find_members(name)
            if member.provider == LOCAL and member.name == name and not member.disabled
        ]
        member = found[0] if len(found) == 1 else None
        stored = await users.password_hash_for(member.id) if member is not None else None
        # Always checked, against a decoy when there is nothing real, so no refusal is faster
        # than another.
        matched = await passwords.verify(password, stored)
        if member is None or not matched:
            raise await self._password_failed(provider="password")
        session_id, expires_at, token = await users.begin_session(
            member.id, max_age_s=self.settings.security.auth.session_max_age_s
        )
        if await users.password_hash_for(member.id) != stored:
            # A reset landed while the password was being hashed. It ended the sessions that
            # existed then, not this one, so this one ends here.
            await users.end_session(token)
            raise await self._password_failed(provider="password")
        self._refund_password_attempt()
        await self._audit(
            "auth.login",
            details={"user_id": member.id, "provider": "password", "session_id": session_id},
            actor=member.id,
        )
        return r.SignedIn(user=member, session_id=session_id, expires_at=expires_at, token=token)

    async def password_change(self, current_password: str, new_password: str) -> r.SignedIn:
        """Change the signed-in caller's own password, and start them a fresh session.

        **Needs the current password**, so a left-open browser or a stolen cookie cannot set a
        new one, and it needs a session that a password could have started: not a presented
        API key (a key is for programs, and one leaked must not be able to take the account
        over), and not a session a key started. Every other browser the person holds ends, and
        the caller gets a new session in their place, which the surface sets as the cookie.

        A wrong current password is charged exactly as a wrong sign-in is.

        Raises:
            PolicyError: The caller is not a signed-in person, or came in with a key.
            RateLimitedError: This address has too many recent failures.
            SignInRefusedError: The current password was not accepted.
            ConfigError: The new password is not acceptable.
        """
        caller = current()
        if caller.user_id is None or caller.key_id is not None:
            msg = "changing a password needs a browser signed in with that password"
            raise PolicyError(msg)
        await self._reserve_password_attempt()
        users = await self._backend.users()
        stored = await users.password_hash_for(caller.user_id)
        if not await passwords.verify(current_password, stored):
            raise await self._password_failed(provider="password")
        try:
            replacement = await self._hashed(new_password)
        except ConfigError:
            # The current password was right: an unacceptable new one is not a failed sign-in.
            self._refund_password_attempt()
            raise
        if not await users.set_password(
            caller.user_id, replacement, expected=stored, require_expected=True
        ):
            # Reset while this was hashing: what was verified is no longer the password.
            raise await self._password_failed(provider="password")
        member = await self._member(caller.user_id)
        session_id, expires_at, token = await users.begin_session(
            member.id, max_age_s=self.settings.security.auth.session_max_age_s
        )
        if await users.password_hash_for(member.id) != replacement:
            # A reset landed between the write and this session: it ended the sessions that
            # existed then, not this one, so this one ends here.
            await users.end_session(token)
            raise await self._password_failed(provider="password")
        self._refund_password_attempt()
        await self._audit("user.password_changed", details={"user_id": member.id}, actor=member.id)
        return r.SignedIn(user=member, session_id=session_id, expires_at=expires_at, token=token)

    async def user_set_role(self, user: str, role: str) -> r.UserUpdated:
        """Change one member's role. See :meth:`user_update` for the rules it is held to."""
        return await self.user_update(user, role=role)

    async def user_disable(self, user: str) -> r.UserUpdated:
        """Disable one member, ending their sessions and revoking their keys at once."""
        return await self.user_update(user, disabled=True)

    async def user_enable(self, user: str) -> r.UserUpdated:
        """Enable a disabled member again, in the role they had.

        Their sessions and keys stay revoked: re-enabling a person restores their membership,
        not credentials they may have lost control of. They sign in again and mint new keys.
        """
        return await self.user_update(user, disabled=False)

    async def user_sign_out(self, user: str) -> r.UserSignedOut:
        """End every browser session one member holds in this workspace.

        For a lost laptop or a shared machine: the person stays a member and may sign in again.
        Their API keys are untouched — a key is revoked by name, on its own.
        """
        users = await self._backend.users()
        member = await self._member(user)
        revoked = await users.end_sessions(member.id)
        await self._audit(
            "user.signed_out", details={"user_id": member.id, "sessions_revoked": revoked}
        )
        refreshed = member.model_copy(update={"sessions": 0})
        return r.UserSignedOut(user=refreshed, sessions_revoked=revoked)

    async def _member(self, user: str) -> r.UserSummary:
        """The one member of this workspace that ``user`` names, by id or by address.

        Raises:
            UnknownEntityError: Nothing matched, among this workspace's members.
            AmbiguousHandleError: An address matched more than one member — two accounts at
                two providers can report the same one — and each candidate's id is listed.
        """
        wanted = user.strip()
        users = await self._backend.users()
        found = list(await users.find_members(wanted))
        for member in found:
            self._require_member_here(member)
        exact = [member for member in found if member.id == wanted]
        if exact:
            return exact[0]
        if not found:
            msg = f"no member {wanted!r} in workspace {self.workspace!r}"
            raise UnknownEntityError(msg)
        if len(found) > 1:
            candidates = ", ".join(f"{member.id} ({member.provider})" for member in found)
            msg = (
                f"{wanted!r} is the address of {len(found)} members of workspace "
                f"{self.workspace!r}: {candidates}. Name one by its id."
            )
            raise AmbiguousHandleError(msg)
        return found[0]

    def _require_member_here(self, member: r.UserSummary) -> None:
        """Refuse a membership of another workspace on its way out of the service.

        The people store scopes every statement by workspace, and that is where isolation is
        enforced. This reads the row in hand, so a store that lost its predicate is refused
        loudly rather than answering a question about somebody else's workspace.

        Raises:
            CrossWorkspaceError: It is another workspace's.
        """
        if member.workspace != self.workspace:
            msg = (
                f"the people store returned a membership of another workspace to workspace "
                f"{self.workspace!r}. This is a store that ignored its scope; nothing was "
                f"returned."
            )
            raise CrossWorkspaceError(msg)

    # --- helpers --------------------------------------------------------------------------

    async def _require_document(self, document_id: str) -> None:
        """Prove a document is live, this tenant's and readable before anything is attached."""
        store = await self._backend.documents()
        document = await self._visible(await store.get_document(document_id))
        if document is None:
            msg = f"no live document {document_id!r} in workspace {self.workspace!r}"
            raise UnknownEntityError(msg)
        require_owns(self.workspace, document)

    async def _audit(
        self, event_type: str, *, details: Mapping[str, object], actor: str | None = None
    ) -> None:
        """Record one security-relevant event, when auditing is switched on.

        Gated here rather than in the writer, so that "auditing is off" is a decision made
        once against configuration instead of a condition every call site repeats — and the
        admin surface reports the same switch alongside the entries, so an empty trail is
        never mistaken for a quiet one.

        **Who and from where come from** :func:`~manicule.app.caller.current`, the caller the
        surface that authenticated this request said it was acting for with
        :func:`~manicule.app.caller.acting_as`. Every row carries them: a trail whose rows name
        nobody exists without answering the one question an audit trail is for. ``actor``
        overrides the who for the one event whose subject is not yet the caller: a sign-in,
        where the request arrived anonymous and the row is about the person it admitted.
        """
        audit = self.settings.security.audit
        if not audit.enabled:
            return
        if audit.events and event_type not in audit.events:
            return
        caller = current()
        telemetry = await self._backend.telemetry()
        # Deliberately **not** wrapped the way `_record_query` is. An audit entry that cannot
        # be written must fail the operation it was auditing: a trail with holes in it is worse
        # than none, because the holes are invisible and the operation reported success.
        await telemetry.record_audit(
            event_type,
            details=details,
            actor=actor or caller.actor,
            ip_address=caller.address or None,
        )

    async def record_security_alert(self, event: AlertEvent | None) -> None:
        """Persist, log and audit one alert :attr:`alert_monitor` decided to fire.

        Recorded even when auditing is off — the ``security_alerts`` row and the warning log
        are the alert; ``security.alert`` in the audit trail is a second, optional view of the
        same fact and follows ``audit.enabled`` like everything else :meth:`_audit` writes.

        Args:
            event: ``None`` when nothing crossed a threshold, which every ``record_*`` method on
                :class:`~manicule.app.alerts.AlertMonitor` returns far more often than not — a
                caller passes whatever came back without checking first, on the same rule
                :meth:`_audit` follows for "is auditing on".
        """
        if event is None:
            return
        store = await self._backend.security_alerts()
        alert_id = await store.record_alert(event.kind, event.subject, details=event.details)
        # WARNING, not ERROR: nothing has failed. A pattern worth a person's attention is not
        # a defect in this installation, and neither the subject nor the details carry document
        # text or a credential — see `AlertEvent`.
        _log.warning(
            "security alert %s: kind=%s subject=%s details=%s",
            alert_id,
            event.kind,
            event.subject,
            event.details,
        )
        await self._audit(
            "security.alert",
            details={"id": alert_id, "kind": event.kind, "subject": event.subject, **event.details},
        )

    async def _record_content_read(self, document_id: str) -> None:
        """Instrument one read of a document's actual content: :meth:`document_get` with
        ``chunks=True`` and :meth:`document_resolve` with ``content=True`` — the two places
        manicule hands a caller a document's stored text or bytes, rather than a title, a
        status, or a ranked passage.

        **Search hits are deliberately not instrumented.** Search returns short passages
        ranked for relevance, which is the corpus's core function rather than an export;
        counting every hit here would flag ordinary use as a security event, and would fire in
        proportion to how often somebody searches rather than to how much of the corpus they
        have actually read.

        **The local operator is not monitored for export volume.** They already hold every
        authority the command line gives them, including ``manicule export``, so flagging their
        own reads is noise with no security value — there is no boundary here for an alert to
        be evidence of crossing. The audit trail still records the read regardless of who made
        it: ``document.accessed`` is gated by ``security.audit.enabled`` like every other event,
        never by who the caller is.
        """
        await self._audit("document.accessed", details={"document_id": document_id})
        caller = current()
        if caller.is_local:
            return
        event = self.alert_monitor.record_document_read(caller.actor, document_id)
        await self.record_security_alert(event)

    async def _record_query(
        self, query: Query, retrieved: RetrievalResult, *, started: float
    ) -> None:
        """Write one retrieval into ``query_logs``.

        In the service rather than in a surface: this is the row the admin surface pages
        through, and telemetry that only records the traffic of whichever surface remembered to
        write it describes nothing.

        **A failure here does not fail the query.** Retrieval is a read; recording it is a
        write, and on SQLite that write can lose to a lock or a busy timeout. Letting it
        propagate would mean a search that worked yesterday returns 500 today because an
        *observability* insert could not get the writer — a read made conditional on a write.
        It is logged at warning rather than swallowed, so a telemetry backend that has stopped
        working is visible instead of merely quiet.
        """
        try:
            telemetry = await self._backend.telemetry()
            confidence = retrieved.confidence
            await telemetry.record_query(
                query.text,
                profile=query.profile.value,
                chunk_ids=[candidate.chunk.id for candidate in retrieved.context.passages],
                confidence=confidence.score if confidence else None,
                elapsed_ms=_millis(started),
            )
        except (ManiculeError, ValueError, OSError) as exc:
            # The query text is deliberately not in the message. It is user content, and a
            # log line is exactly where `security.storage.redact_logs_content` says it must
            # not appear.
            _log.warning("could not record query telemetry: %s: %s", type(exc).__name__, exc)

    def _query(
        self,
        text: str,
        *,
        limit: int,
        profile: str | None,
        sources: Sequence[str] = (),
        media_types: Sequence[str] = (),
        collection_ids: Sequence[str] = (),
        workspaces: Sequence[str] = (),
        readers: frozenset[str] | None,
    ) -> Query:
        """Build a query already carrying this workspace — or the ones an administrator named.

        ``readers`` is the caller's reader set (:meth:`_reader_set`), and it has no default for
        the reason the workspace has none: a query that can be built without it is a query that
        can be run without it. ``None`` is a caller no gate applies to, and it is an answer
        :meth:`_reader_set` gives rather than an omission.

        The filter has no default workspace and cannot be built without one, so there is no
        path from here to an unscoped search. ``workspaces`` is set only by
        :meth:`_search_across`, after the caller's authority and the configured bound have both
        been checked; empty, the query carries this workspace and nothing else.

        ``collection_ids`` are ids, already resolved from whatever the caller named by
        :meth:`_collection_scope`. Resolution happens before this rather than inside it
        because a name that names nothing must refuse the search, and a query builder that
        cannot reach the store could only drop it.
        """
        stripped = text.strip()
        if not stripped:
            msg = "a query cannot be empty"
            raise ConfigError(msg)
        chosen = self.settings.rag.profile
        if profile is not None:
            try:
                chosen = RetrievalProfile(profile)
            except ValueError as exc:
                allowed = ", ".join(item.value for item in RetrievalProfile)
                msg = f"no such profile {profile!r}. Available: {allowed}"
                raise ConfigError(msg) from exc
        return Query(
            text=stripped,
            limit=limit,
            profile=chosen,
            filter=Filter(
                workspace_ids=frozenset(workspaces or (self.workspace,)),
                sources=frozenset(sources),
                media_types=frozenset(media_types),
                collection_ids=frozenset(collection_ids),
                readers=readers,
            ),
        )

    async def _generation(self) -> int | None:
        """The store's generation now, so a refusal on the way out can tell a race from a leak."""
        return _generation_of(await self._backend.documents())

    async def _reader_set(self) -> frozenset[str] | None:
        """The caller's reader set in this workspace (:mod:`manicule.core.readers`).

        See :func:`_reader_set_of`, which is the rule; this is it for the workspace served.
        """
        return await _reader_set_of(await self._backend.documents())

    async def _visible(self, document: Document | None) -> Document | None:
        """``document`` if the caller may read it, and ``None`` if not — exactly as if absent.

        For the operations that name one document by id. Two checks, as everywhere else: the
        store is asked again with the caller's reader set as a predicate, and the gates the
        document comes back carrying are then read on the row in hand. ``None`` rather than a
        refusal of its own, because a refusal worded differently from "there is no such
        document" would tell the caller that there is one.
        """
        if document is None:
            return None
        readers = await self._reader_set()
        if readers is None:
            return document
        store = await self._backend.documents()
        listed = (await _documents_in(store, self.workspace, [document.id], readers=readers)).get(
            document.id
        )
        if listed is None or not admits(readers, listed.access):
            return None
        return listed

    async def _visible_all(
        self, documents: Sequence[Document], readers: frozenset[str] | None
    ) -> list[Document]:
        """The documents of ``documents`` the caller may read, as :meth:`_visible` decides.

        One store read for all of them rather than one each, under a reader set already
        resolved.
        """
        if readers is None:
            return list(documents)
        store = await self._backend.documents()
        listed = await _documents_in(
            store, self.workspace, [document.id for document in documents], readers=readers
        )
        return [
            listed[document.id]
            for document in documents
            if document.id in listed and admits(readers, listed[document.id].access)
        ]

    async def _require_readable_source(self, source: str) -> None:
        """Refuse to write into a source the caller may not read.

        Authoring reports whether a slug is already taken and can overwrite what holds it, so a
        caller writing into a source restricted away from them would learn what it holds and
        could replace text they may not read.

        Raises:
            PolicyError: The source is granted to reader groups the caller is in none of.
        """
        readers = await self._reader_set()
        store = await self._backend.documents()
        if readers is None or not isinstance(store, ReaderStore):
            return
        if not await store.may_read_source(source, readers):
            msg = (
                f"source {source!r} is restricted to reader groups this caller is not in, so "
                f"this caller cannot write into it: authoring reads what a slug already holds."
            )
            raise PolicyError(msg)

    async def _require_readable_ids(self, document_ids: Sequence[str]) -> None:
        """Refuse an operation naming a document the caller may not read, as if it were absent.

        Raises:
            UnknownEntityError: Worded as the store words a document it cannot see, and naming
                only ids the caller sent.
        """
        readers = await self._reader_set()
        if readers is None or not document_ids:
            return
        store = await self._backend.documents()
        if not isinstance(store, ReaderStore):  # pragma: no cover - no gates without one
            return
        readable = await store.readable_document_ids(document_ids, readers)
        missing = [document_id for document_id in document_ids if document_id not in readable]
        if missing:
            named = ", ".join(repr(document_id) for document_id in dict.fromkeys(missing))
            msg = f"no live document {named} in workspace {self.workspace!r}"
            raise UnknownEntityError(msg)

    async def _collection_scope(self, names: Sequence[str]) -> frozenset[str]:
        """Resolve collection names to ids, refusing any name that is not a collection here.

        Names rather than ids, because a name is what a person types and what an assistant
        has to hand; ids are uuids nobody quotes. Lookup goes through ``find_collection``, so
        the normalization that applied when the collection was created applies here too and a
        label typed with a trailing space finds the collection it names.

        **An unknown name is refused, never dropped.** Dropping it would leave the filter
        with no collection restriction at all, and an empty field restricts nothing — so a
        search scoped to a misspelled collection would quietly return the whole workspace,
        ranked and plausible. That is the same inversion ``resolve_filter`` returns ``None``
        to prevent, arriving one layer earlier.

        Raises:
            UnknownEntityError: A name that is not a collection in this workspace.
        """
        if not names:
            return frozenset()
        store = await self._backend.organization()
        resolved: set[str] = set()
        for name in names:
            found = await store.find_collection(name)
            if found is None:
                msg = (
                    f"no collection {name!r} in workspace {self.workspace!r}. The search is "
                    f"refused rather than run unscoped: a restriction that silently vanished "
                    f"would return every document in the workspace."
                )
                raise UnknownEntityError(msg)
            resolved.add(found.id)
        return frozenset(resolved)

    async def _require_scoped_context(
        self, retrieved: RetrievalResult, readers: frozenset[str] | None, *, since: int | None
    ) -> dict[str, Document]:
        """Prove every retrieved passage belongs to this workspace, before anything leaves.

        Returns the documents it resolved, which it previously discarded. Every document a
        citation can name is in here — a citation's chunk is one of these passages — so the
        answer path builds its source references from this hydration rather than reading the
        same rows again after the model has run. Re-reading them later would also have to happen
        in the ``finally`` that assembles the payload, which runs on cancellation, and a database
        read on a canceled path is a second failure mode on top of the first.
        """
        return await self._require_scoped_chunks(
            (candidate.chunk for candidate in (*retrieved.context.passages, *retrieved.candidates)),
            readers,
            since=since,
        )

    async def _require_scoped_chunks(
        self, chunks: Iterable[Chunk], readers: frozenset[str] | None, *, since: int | None = None
    ) -> dict[str, Document]:
        """Resolve each chunk's document through the scoped store and check its identity.

        Two independent facts have to hold, and neither implies the other: the store must be
        able to see the document at all — the lookup is workspace-scoped and skips the trash —
        and the document's id must be a digest of *this* workspace. A store that ignored its
        scope passes the first and fails the second.

        A third holds when the caller's reader set restricts them: every document must admit
        that reader set through the gates it came back carrying. That check reads the row in
        hand and nothing else — the lookup deliberately does not apply the reader predicate, so
        a retrieval that let an unreadable document through is caught here rather than
        mistaken for a missing one.

        Raises:
            CrossWorkspaceError: A chunk points at a document this workspace does not own.
            UnreadableDocumentError: A chunk points at a document the caller may not read.
        """
        return await self._require_scoped_in(
            await self._backend.documents(), self.workspace, chunks, readers, since=since
        )

    @staticmethod
    async def _require_scoped_in(
        store: DocumentSurface,
        workspace: str,
        chunks: Iterable[Chunk],
        readers: frozenset[str] | None,
        *,
        since: int | None = None,
    ) -> dict[str, Document]:
        """:meth:`_require_scoped_chunks` for ``workspace``, through ``store`` — its own handle.

        Raises:
            CrossWorkspaceError: A chunk points at a document ``workspace`` does not own.
            UnreadableDocumentError: A chunk points at a document the caller may not read.
        """
        wanted = list(dict.fromkeys(chunk.document_id for chunk in chunks))
        if not wanted:
            return {}
        found = await _documents_in(store, workspace, wanted)
        missing = [document_id_ for document_id_ in wanted if document_id_ not in found]
        if missing:
            msg = (
                f"retrieval returned {len(missing)} chunk(s) whose document workspace "
                f"{workspace!r} cannot see. Nothing was returned: a search that quietly drops "
                f"the rows it should not have had is a search that leaked the ranking."
            )
            raise CrossWorkspaceError(msg)
        require_owned(workspace, found.values())
        try:
            require_readable(readers, found.values())
        except UnreadableDocumentError as refused:
            unreadable = [d.id for d in found.values() if not admits(readers, d.access)]
            moved = since is not None and _generation_of(store) != since
            if moved and not await _documents_in(store, workspace, unreadable, readers=readers):
                # The store, asked again now, excludes every one of them too: a grant landed
                # between retrieval and this check. That is an ordinary race, not a store that
                # ignored the reader set — which would still be returning them — and nothing
                # was returned either way.
                msg = (
                    "who may read some of this workspace's documents changed while this request "
                    "was running, so nothing was returned. Retry the same request."
                )
                raise StorageBusyError(msg) from refused
            raise
        return found

    async def _scoped_documents(
        self, document_ids: Iterable[str], *, readers: frozenset[str] | None
    ) -> dict[str, Document]:
        """The documents of ``document_ids`` this workspace can see, keyed by id.

        One query rather than one per document. ``document_ids`` is a field the store honors,
        so this is the scoped, trash-excluding lookup — and a ranked page routinely spans
        several documents, which made the per-document form N round trips on the hot path of
        every search and every answer.

        Returns what was found and says nothing about what was not. Two callers want different
        things from that: a passage whose document is missing is a leak and must raise, while a
        glossary entry whose document is missing is a race and must be dropped. Deciding here
        would force one of them to un-decide it.
        """
        return await _documents_in(
            await self._backend.documents(), self.workspace, document_ids, readers=readers
        )

    def _answer_payload(
        self,
        question: str,
        envelope: AnswerEnvelope,
        aside: AskAside,
        started: float,
        conversation_id: str | None,
        *,
        documents: dict[str, Document],
    ) -> r.AnswerResultPayload:
        return r.AnswerResultPayload(
            question=question,
            text=envelope.text,
            citations=tuple(
                r.AnswerCitation(
                    slot=citation.slot,
                    document_id=citation.document_id,
                    chunk_id=citation.chunk_id,
                    uri=citation.uri,
                    title=citation.title,
                    heading_path=citation.heading_path,
                    kind=citation.kind.value,
                    anchor=_json_object(citation.anchor.model_dump(mode="json")),
                    quote=citation.quote,
                    verification=citation.verification.value,
                    provenance=source_reference(documents.get(citation.document_id)),
                    knowledge=knowledge_reference(documents.get(citation.document_id)),
                )
                for citation in envelope.citations
            ),
            dropped=len(envelope.dropped),
            confidence=envelope.confidence,
            expansions=aside.expansions,
            conflicts=aside.conflicts,
            confidence_band=aside.confidence_band,
            confidence_reason=aside.confidence_reason,
            explicit_definition=aside.explicit_definition,
            corpus_consulted=envelope.corpus_consulted,
            ungrounded=envelope.ungrounded,
            context_truncated=envelope.context_truncated,
            redacted=envelope.redacted,
            finish_reason=envelope.finish_reason.value if envelope.finish_reason else None,
            error=envelope.error,
            conversation_id=conversation_id,
            message_id=aside.message_id,
            model=self.settings.llm.model,
            elapsed_ms=_millis(started),
        )


# --- module helpers --------------------------------------------------------------------------


def _research_limits(settings: Settings) -> ResearchLimits:
    """The settings block as the loop's own bounds type.

    Two models rather than one because ``manicule.research`` must be constructible without a
    whole ``Settings`` tree — a loop that could only be built from global configuration is a
    loop nobody can unit-test. The fields are named identically, so the translation is a copy
    and cannot drift into a reinterpretation.
    """
    block = settings.research
    return ResearchLimits(
        max_cycles=block.max_cycles,
        max_sub_questions=block.max_sub_questions,
        concurrency=block.concurrency,
        report_passages=block.report_passages,
        report_tokens=block.report_tokens,
        timeout_s=block.timeout_s,
    )


def _research_context(
    settings: Settings, query: Query, passages: Sequence[Candidate], limits: ResearchLimits
) -> Context:
    """Fit a run's accumulated passages into the report's context, in ledger order.

    Uses the **same** fitter an ordinary answer uses, against a profile widened only in the two
    fields a report needs. That matters more than the code it saves: assembly's rule is that a
    passage is included whole or not at all, because a trimmed passage makes its citation quote
    text the source does not contain — and a second fitter here would be a second place for that
    rule to be got wrong.
    """
    from manicule.research.loop import report_overrides  # noqa: PLC0415 - keeps startup cold
    from manicule.retrieval.assembly import ContextAssembler  # noqa: PLC0415 - see above
    from manicule.retrieval.profile import Profiles  # noqa: PLC0415 - see above
    from manicule.retrieval.tokens import ContextTokenCounter  # noqa: PLC0415 - see above

    base = profile_config(query.profile, settings.rag.overrides)
    counter = ContextTokenCounter(
        encoding=settings.rag.context.encoding,
        safety_factor=settings.rag.context.safety_factor,
        drift_tolerance=settings.rag.context.drift_tolerance,
    )
    profiles = Profiles(report_overrides(limits, base, settings.rag.overrides))
    return ContextAssembler(counter=counter, profiles=profiles).assemble(query, list(passages))


def cited_definition(
    confidence: Confidence | None, expansions: Sequence[r.GlossaryExpansion]
) -> bool:
    """Whether a result may report that it is showing the definition of a term it was asked about.

    **The classification is retrieval's and is copied, never recomputed.** It is read straight
    off :attr:`~manicule.core.retrieval.Confidence.explicit_definition`, which is where the
    three conditions behind it are decided and the only place they can be decided: the question's
    shape, the entry that fired, and whether the defining passage reached the context. Deriving
    it here — from ``confidence_reason``, from the presence of an expansion, from anything at
    all — would be a second opinion, and the one that disagrees is always the one nobody reads.

    Two things can make it ``false`` that retrieval's own answer cannot.

    ``confidence is None`` is a query the router answered without consulting the corpus, and
    ``Confidence`` is *absent* on those rather than zero. There is no classification to copy
    because nothing was classified, and ``false`` is the only honest reading of a lookup that
    never happened.

    An empty ``expansions`` is the race :meth:`ApplicationService._glossary_payloads` documents:
    the entry's document became unreadable between the lookup and the render, so the provenance
    was dropped rather than shown blank. The claim goes with it. That is not a policy choice
    made here — :class:`~manicule.app.results.Glossed` refuses the combination outright, so the
    alternative is not "report it anyway" but "raise", and turning a soft delete into a failed
    search is the outcome that helper exists to avoid.

    **Withdrawing the claim does not rewrite the sentence beside it, and that is deliberate.** On
    that path ``confidence_reason`` is left saying a definition was cited, which by then is
    stale: :data:`~manicule.retrieval.confidence.DEFINITION_CITED` ends "*and the citation
    resolves to it*" and the citation has stopped resolving. The repair that suggests itself is
    to substitute :data:`~manicule.retrieval.confidence.NOTHING_RESEMBLES` here. **Do not.** It
    is false in the same state, and demonstrably so — the defining passage is still rank 1, so
    that sentence would be printed directly above the corpus's own definition of the term the
    question named. Both available sentences are wrong here, a third would be a permanent concept
    describing a window between two reads of one request, and prose this application invents is
    worse than prose it merely relays. The argument in full, with the state constructed and the
    counter-example asserted, is in ``tests/glossary/test_surfaces.py``.
    """
    return bool(confidence and confidence.explicit_definition and expansions)


def hardware() -> dict[str, JsonValue]:
    """What this machine is, as far as it can be probed without a dependency.

    Used by ``init`` to pick the embedding backend. Apple Silicon runs MLX in-process; every
    other machine runs onnxruntime. Both produce the same vectors within the parity tolerance
    the embedding suite asserts — the platform changes throughput, never what lands in the
    index.
    """
    machine = platform.machine()
    system = platform.system()
    apple_silicon = system == "Darwin" and machine == "arm64"
    probe: dict[str, JsonValue] = {
        "system": system,
        "machine": machine,
        "python": platform.python_version(),
        "apple_silicon": apple_silicon,
        "cpus": _cpu_count(),
    }
    memory = _total_memory_bytes()
    if memory is not None:
        probe["memory_bytes"] = memory
        # Unified memory on Apple Silicon is shared with the GPU, so the figure that matters
        # for a model is the whole of it rather than a separate video allocation.
        probe["unified_memory"] = apple_silicon
    return probe


def _cpu_count() -> int:
    import os  # noqa: PLC0415 - only the probe needs it

    return os.cpu_count() or 1


def _total_memory_bytes() -> int | None:
    import os  # noqa: PLC0415 - only the probe needs it

    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):  # pragma: no cover - platform dependent
        return None
    if pages < 0 or size < 0:  # pragma: no cover - platform dependent
        return None
    return pages * size


async def _fetch_registry(
    url: str, installed: set[str]
) -> tuple[tuple[r.AvailablePlugin, ...], str]:
    """Read the community plugin list, and say plainly when it could not be read.

    The HTTP client is imported here rather than at module scope, so a machine that never
    browses the registry never loads one — the same rule every other optional dependency in
    this project follows.
    """
    try:
        import httpx  # noqa: PLC0415 - optional, and only this function needs it
    except ImportError:
        return (), (
            "no HTTP client is installed, so the registry cannot be read. Install "
            "manicule[connectors] to add one."
        )
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            response = await client.get(url)
            response.raise_for_status()
            body = response.text
    except Exception as exc:  # noqa: BLE001 - a registry that cannot be read is not a crash
        return (), f"{type(exc).__name__}: {exc}"

    try:
        listing = _RegistryListing.model_validate_json(body)
    except ValidationError as exc:
        return (), f"the registry at {url} is not a plugin listing this build can read: {exc}"

    offered: list[r.AvailablePlugin] = []
    for entry in listing.plugins:
        supported, reason = _supports_this_core(entry.core_version)
        offered.append(
            r.AvailablePlugin(
                name=entry.name,
                version=entry.version,
                core_version=entry.core_version,
                summary=entry.summary,
                package=entry.package,
                url=entry.url,
                installed=entry.name in installed,
                compatible=supported,
                incompatible_reason=reason,
            )
        )
    return tuple(sorted(offered, key=lambda item: item.name)), ""


class _RegistryPlugin(BaseModel):
    """One entry in the community listing.

    ``extra="ignore"``, unlike everything else in this project, and the asymmetry is the
    point: this document is written by other people and served over the network, so a field
    added upstream must not make the whole listing unreadable here. What manicule *emits* is
    closed; what it *reads* from a third party is not.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    name: str = Field(min_length=1)
    version: str = ""
    core_version: str = ""
    summary: str = ""
    package: str = ""
    url: str = ""


class _RegistryListing(BaseModel):
    """The community plugin listing."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    plugins: tuple[_RegistryPlugin, ...] = ()


def _supports_this_core(specifier: str) -> tuple[bool, str]:
    """Whether a registry entry declares support for the core that is running.

    Checked **before** anything is offered as installable, rather than at load time. A plugin
    installed and then refused at the next start is a broken installation discovered by
    restarting, which is the worst moment to find out.
    """
    if not specifier:
        return False, "declares no core_version, so nothing says which manicule it supports"
    from packaging.specifiers import InvalidSpecifier, SpecifierSet  # noqa: PLC0415
    from packaging.version import Version  # noqa: PLC0415

    try:
        allowed = SpecifierSet(specifier)
    except InvalidSpecifier:
        return False, f"core_version {specifier!r} is not a valid PEP 440 specifier"
    if allowed.contains(Version(CORE_VERSION), prereleases=True):
        return True, ""
    return False, f"requires manicule {specifier}, but {CORE_VERSION} is running"


def _installed_plugins(discovery: Discovery | None) -> set[str]:
    """Every plugin the environment provides, enabled or not.

    Disabled ones are included deliberately: ``plugin add`` re-enables one that is installed
    and switched off, and reporting it as "not installed" would send an operator to install a
    distribution they already have.
    """
    if discovery is None:
        return set()
    return {*discovery.names, *discovery.disabled}


def _connector_kind() -> Any:  # noqa: ANN401 - imported lazily to keep the module import light
    from manicule.plugins.manifest import ComponentKind  # noqa: PLC0415

    return ComponentKind.CONNECTOR


def _no_conversation(conversation_id: str, workspace: str) -> UnknownEntityError:
    """The one refusal every conversation write shares.

    One message rather than five, because they are all the same fact: an update scoped to this
    workspace matched no row. It never says whether the id exists in another tenant, because
    that answer is itself a cross-workspace disclosure.
    """
    return UnknownEntityError(
        f"no live conversation {conversation_id!r} in workspace {workspace!r}"
    )


def _conversation(record: ConversationRecord) -> r.ConversationSummary:
    return r.ConversationSummary(
        id=record.id,
        title=record.title,
        shared=record.shared,
        shared_at=record.shared_at.isoformat() if record.shared_at else None,
        share_expires_at=(record.share_expires_at.isoformat() if record.share_expires_at else None),
        created_at=record.created_at.isoformat(),
        updated_at=record.updated_at.isoformat(),
        messages=record.messages,
    )


def source_reference(document: Document | None) -> r.SourceReference | None:
    """A document's authoritative source metadata, in the shape every surface reports.

    ``None`` when the document carries no record, which is the ordinary case for a local file and
    is why the field is nullable rather than an empty object: "there is no canonical address" and
    "the canonical address is the empty string" are different claims.

    Built here, once, because four callers need it — a search hit, an answer citation, a document
    summary and the workbench — and a second copy of this mapping is the field nobody remembers
    when :class:`~manicule.core.provenance.SourceMetadata` gains one.

    **Three timestamps go in under three names and none substitutes for another.**
    ``modified_at`` is the source's, ``retrieved_at`` is the snapshot's, ``indexed_at`` is this
    installation's.

    **``snapshot_checksum`` is the local copy's digest, which is usually — and not always —
    ``content_hash``.** For every document whose stored bytes *are* the file, the column is the
    one authority for that digest and the record keeps no second copy. An enriched export is the
    exception this now has to handle: its stored bytes are the storage body *extracted from* the
    file, so ``content_hash`` digests what was indexed and the file on disk is a different,
    larger thing. Reporting the column there labels the body's digest as the snapshot's, which is
    an audit reading a citation, checksumming the file it names, and finding they disagree. The
    adapter records the snapshot's own digest, and it wins where there is one.
    """
    if document is None:
        return None
    record = document.provenance
    if record is None:
        return None
    published = record.source
    snapshot = record.snapshot
    adaptation = document.metadata.get(ENRICHED_KEY)
    # ``dict`` rather than ``Mapping``: this is a value read back out of a JSON column, and
    # ``Mapping`` is imported here only for type checking.
    declared = adaptation.get("snapshot_checksum") if isinstance(adaptation, dict) else None
    return r.SourceReference(
        title=published.title if published else "",
        canonical_uri=published.canonical_uri if published else "",
        source_id=published.source_id if published else "",
        version=published.version if published else "",
        content_type=published.content_type if published else "",
        modified_at=(
            published.modified_at.isoformat() if published and published.modified_at else None
        ),
        section_path=published.section_path if published else (),
        snapshot_path=snapshot.path if snapshot else "",
        snapshot_checksum=declared
        if isinstance(declared, str) and declared
        else document.content_hash,
        retrieved_at=(
            snapshot.retrieved_at.isoformat() if snapshot and snapshot.retrieved_at else None
        ),
        indexed_at=document.indexed_at.isoformat() if document.indexed_at else None,
        unavailable_reason=record.unavailable_reason,
    )


def knowledge_reference(document: Document | None) -> r.KnowledgeReference | None:
    """A structured memory's claim and evidence, in the shape every surface reports.

    ``None`` for a document that is not one, which is nearly every document: nothing but a
    ``knowledge_type`` in the front matter makes one, so an ordinary corpus reports ``null``
    here exactly as it did before the field existed.

    Built here, once, beside :func:`source_reference`, because the same four callers need it and
    a second copy of this mapping is the field nobody remembers when the record gains one.

    **A refused record is reported, not hidden.** ``unavailable_reason`` is what separates a
    memory whose evidence was malformed from one nobody tried to cite, and every field beside it
    is empty by default so the refusal cannot be mistaken for a record.
    """
    if document is None:
        return None
    stored = document.knowledge
    if stored is None:
        return None
    record = stored.record
    if record is None:
        return r.KnowledgeReference(unavailable_reason=stored.unavailable_reason)
    return r.KnowledgeReference(
        knowledge_type=record.knowledge_type.value,
        evidence_status=record.evidence_status.value,
        evidence=tuple(
            r.EvidenceReference(
                kind=source.kind,
                locator=source.locator,
                said_at=source.said_at.isoformat(),
                quote=source.quote,
                author=source.author,
            )
            for source in record.evidence
        ),
        oldest_said_at=record.oldest_said_at.isoformat(),
        newest_said_at=record.newest_said_at.isoformat(),
        relationships=tuple(
            r.RelationshipReference(relation=link.relation.value, target=link.target)
            for link in record.relationships
        ),
    )


def _citation(citation: Citation) -> r.AnswerCitation:
    """One stored citation, in the shape every surface reports citations in.

    **No source reference, deliberately.** A stored citation is a record of what was cited, and
    its ``title`` and ``uri`` are the canonical values frozen at the moment the answer was given.
    :func:`source_reference` reports the document *now* — its current version, its current
    snapshot — so attaching one here would put live state inside a historical record and let a
    replayed conversation claim it had cited a version that did not exist yet. The rule across
    the surfaces is one sentence: a citation says what was shown, a source reference says what is
    true, and a replay only has the first.
    """
    return r.AnswerCitation(
        slot=citation.slot,
        document_id=citation.document_id,
        chunk_id=citation.chunk_id,
        uri=citation.uri,
        title=citation.title,
        heading_path=citation.heading_path,
        kind=citation.kind.value,
        anchor=_json_object(citation.anchor.model_dump(mode="json")),
        quote=citation.quote,
        verification=citation.verification.value,
    )


def _collection(collection: Collection) -> r.CollectionSummary:
    return r.CollectionSummary(
        id=collection.id,
        name=collection.name,
        description=collection.description,
        rule=(
            _json_object(collection.rule.model_dump(mode="json"))
            if collection.rule is not None
            else None
        ),
        created_at=collection.created_at.isoformat(),
    )


def _tag(tag: Tag) -> r.TagSummary:
    return r.TagSummary(id=tag.id, name=tag.name, color=tag.color)


def _summary(document: Document, *, chunk_count: int | None = None) -> r.DocumentSummary:
    return r.DocumentSummary(
        id=document.id,
        source=document.source,
        source_id=document.source_id,
        uri=document.uri,
        title=document.title,
        media_type=document.media_type,
        status=document.status.value,
        status_detail=document.status_detail,
        failed_stage=document.failed_stage.value if document.failed_stage else None,
        content_hash=document.content_hash,
        chunk_count=chunk_count,
        provenance=source_reference(document),
        knowledge=knowledge_reference(document),
    )


@dataclass(frozen=True, slots=True)
class _Body:
    """Retained bytes as ``document_resolve`` found them, or the reason they are absent.

    One value with both outcomes in it, so the caller cannot assemble a response that carries
    content *and* a reason it has none — the two are exclusive and a pair of loose locals would
    let a future edit set both.
    """

    text: str | None = None
    encoding: Literal["utf-8", "base64"] | None = None
    byte_count: int | None = None
    reason: str | None = None


def _found_or_raise(document: Document | None, described: str) -> Document:
    """``document``, or the refusal that says nothing about other workspaces.

    The message names what was asked for and never whether it exists elsewhere, for the reason
    :class:`~manicule.core.errors.UnknownEntityError` gives: the distinction is a membership
    oracle for documents the caller cannot see.
    """
    if document is None:
        msg = f"no live document for {described} in this workspace"
        raise UnknownEntityError(msg)
    return document


def _normalize_uri(uri: str) -> str:
    """Fold only the differences a URI cannot carry meaning in.

    Scheme and host are case-insensitive per RFC 3986 §3.1 and §3.2.2, and a fragment is never
    sent to a server, so none of the three can distinguish two documents. Everything else is
    left exactly as the connector stored it — in particular the path, because a Confluence page
    URL carries its title as the last segment and trimming it would silently match a different
    page that happens to share a prefix.

    The one trailing slash is dropped because a source that stored ``…/page`` and a caller who
    pasted ``…/page/`` are describing the same resource, and no source in manicule distinguishes
    them. It is dropped only when something precedes it, so a bare origin is left alone.
    """
    split = urlsplit(uri)
    if split.username or split.password:
        # Userinfo is case-sensitive, so folding the netloc would change it. No connector
        # stores a URI carrying credentials — Confluence refuses one in `base_url` outright —
        # so this is the unreachable case, and leaving it exactly as given is the one
        # normalization that cannot be wrong.
        return uri
    host = split.hostname or ""
    if ":" in host:
        # An IPv6 literal. `hostname` strips the brackets that RFC 3986 §3.2.2 requires in a
        # netloc, and putting it back unbracketed produces `http://::1:8080/…` — which is not
        # the same URI, is not a valid one, and would match nothing. Restored before the port
        # is appended, or the two colons become indistinguishable.
        host = f"[{host}]"
    if split.port is not None:
        host = f"{host}:{split.port}"
    path = split.path.removesuffix("/") if split.path not in {"", "/"} else split.path
    return urlunsplit((split.scheme.lower(), host.lower(), path, split.query, ""))


def _with_placement(payload: r.IngestReport, placement: tuple[int, int] | None) -> r.IngestReport:
    """Attach ``(collected, uncollected)`` to a finished report, or leave them unmeasured.

    **After the payload rather than inside it, so ``elapsed_ms`` still means the ingest.**
    The two counts are cheap and are still two statements over the corpus, and folding them
    into the same call that stamps the clock would put their latency inside the number a
    person reads as how long their sync took — small on an hours-long Confluence walk, and a
    third of the total on ``manicule index one-file.md`` against a large corpus.
    """
    if placement is None:
        return payload
    return payload.model_copy(update={"collected": placement[0], "uncollected": placement[1]})


_PURGED_DETAILS = frozenset({PURGE_DETAIL, RESTORED_AFTER_PURGE_DETAIL})
"""The ``status_detail`` values that say a document's retained bytes were released by the purge."""


def _last_pass(state: ReconciliationStanding) -> str:
    """When deletion detection last concluded, as a phrase for a sentence."""
    if state.last_attempt_at is None:
        return "never"
    return f"last {state.last_attempt_at.isoformat()}"


def _walked_whole_source(report: RunReport) -> bool:
    """Whether a sync enumerated everything and landed everything it accepted.

    The three conditions reconciliation needs before it may follow: the walk began from no
    cursor (or the connector ignores its cursor), it reached the end of the source, and nothing
    was left behind by a limit, a fetch failure or an incomplete run.
    """
    return (
        report.full_enumeration
        and report.enumeration_completed
        and report.complete
        and not report.error
    )


def _reconciled(action: r.ReconcileAction, result: Reconciliation) -> r.ConnectorReconciled:
    """Reduce a reconciliation to counts and an outcome. Source ids stop here.

    ``Reconciliation`` carries the ids it deleted or proposed, and so may a store's error text
    carry the URL a source client was asking for; neither crosses this function. The unsuccessful
    outcomes set ``error_type`` to the class the envelope's error will carry.
    """
    resolving = action in {"confirm", "discard"}
    outcome: r.ReconcileOutcome
    error_type = ""
    if result.blocked:
        outcome, error_type = "blocked", "ReconciliationBlockedError"
    elif result.error:
        outcome, error_type = "failed", result.error_type or "ReconciliationError"
    elif result.refused and resolving:
        outcome, error_type = "none_pending", "UnknownEntityError"
    elif result.refused:
        outcome, error_type = "proposed", "ReconciliationRefusedError"
    elif action == "confirm":
        outcome = "confirmed"
    elif action == "discard":
        outcome = "discarded"
    elif result.dry_run:
        outcome = "previewed"
    else:
        outcome = "applied"
    return r.ConnectorReconciled(
        connector=result.connector,
        action=action,
        outcome=outcome,
        seen=result.seen,
        live=result.live_count,
        missing=result.missing_count,
        deleted=result.applied_count or len(result.deleted),
        proposal_pending=outcome == "proposed",
        error_type=error_type,
    )


def _ingest_payload(report: RunReport, started: float) -> r.IngestReport:
    incomplete = report.retry_required
    bounded = report.limited and not incomplete
    reason: r.ErrorInfo | None = None
    if incomplete:
        reason = r.ErrorInfo(
            type=report.error_type or "IncompleteIngestError",
            message=report.error_message
            or (
                "a fresh source inventory is required before this snapshot can be promoted"
                if report.inventory_recovery == "reenumeration_required"
                else f"{report.snapshot_omissions} source snapshot member(s) require retry"
                if report.snapshot_omissions
                else f"{report.unrecorded} accepted document(s) left no durable record"
                if report.unrecorded
                else "retained source snapshots still require local indexing"
                if report.pending_derivation
                else report.error
            ),
            hint=(
                "Run the same ingest operation again; it will fence the stale inventory, "
                "re-enumerate from the committed watermark, and reuse validated retained bodies."
                if report.inventory_recovery == "reenumeration_required"
                else "Resolve the source acquisition failure and run the same ingest operation "
                "again; its snapshot and watermark were not published."
                if report.snapshot_omissions
                else "Run the same ingest operation again; retained source snapshots will be "
                "retried without contacting the source."
                if report.pending_derivation
                else "Run the same ingest operation again; its watermark was not advanced."
            ),
        )
    elapsed_ms = _millis(started)
    lifecycle = r.LifecycleProgress.model_validate(report.lifecycle_metadata()).model_copy(
        update={
            "rate_items_per_second": (report.discovered * 1000 / elapsed_ms if elapsed_ms else 0)
        }
    )
    return r.IngestReport(
        connector=report.connector,
        discovered=report.discovered,
        ingested=report.indexed,
        skipped=(
            report.durable_reused
            if report.durable_reused is not None
            else report.skipped_version + report.skipped_hash
        ),
        failed=(
            report.durable_failed
            if report.durable_failed is not None
            else report.by_status.get(DocumentStatus.FAILED.value, 0)
        ),
        expanded=report.expanded,
        by_status=dict(report.by_status),
        error=report.error,
        outcome="incomplete" if incomplete else "bounded" if bounded else "complete",
        enumeration_completed=report.enumeration_completed,
        watermark_advanced=report.watermark_advanced,
        snapshot_completeness=report.snapshot_completeness,
        snapshot_omissions=report.snapshot_omissions,
        snapshot_omission_reasons=dict(report.snapshot_omission_reasons),
        inventory_recovery=report.inventory_recovery,
        reconciled_deleted_items=report.reconciled_deleted_items,
        full_inventory_authority=_public_full_inventory_authority(report.full_inventory_authority),
        enumeration_offset=report.enumeration_offset,
        enumeration_page_size=report.enumeration_page_size,
        enumeration_timeout_retries=report.enumeration_timeout_retries,
        enumeration_page_size_reduced=report.enumeration_page_size_reduced,
        enumeration_reached_empty_page=report.enumeration_reached_empty_page,
        enumeration_failure_code=_public_enumeration_failure_code(report.enumeration_failure_code),
        retry_required=incomplete,
        derivation_deferred=report.derivation_deferred,
        intentionally_bounded=bounded,
        unrecorded=report.unrecorded,
        incomplete_reason=reason,
        elapsed_ms=elapsed_ms,
        lifecycle=lifecycle,
    )


def _configured_full_inventory_authority(
    configured: ConnectorSettings,
) -> r.FullInventoryAuthority:
    """Effective public authority without constructing a credentialed live connector."""
    from manicule.connectors.config import (  # noqa: PLC0415
        CONNECTOR_NAME,
        ConfluenceConfig,
    )

    if configured.type != CONNECTOR_NAME:
        return ""
    config = ConfluenceConfig.model_validate(configured.options)
    return cast("r.FullInventoryAuthority", config.effective_full_inventory_authority.value)


def _public_full_inventory_authority(value: str) -> r.FullInventoryAuthority:
    """Closed aggregate value; durable/plugin strings never become a public data channel."""
    if value == "search":
        return "search"
    if value == "direct_current_content":
        return "direct_current_content"
    return ""


def _public_enumeration_failure_code(value: str) -> r.EnumerationFailureCode:
    """Closed aggregate value; a durable string outside the vocabulary reads as none."""
    if value == "source_timeout":
        return "source_timeout"
    if value == "cursor_expired":
        return "cursor_expired"
    if value == "authentication":
        return "authentication"
    if value == "needs_auth":
        return "needs_auth"
    return ""


def _weights_check(plan: WeightsPlan | None) -> r.Check:
    """Turn a weights plan into the check ``doctor`` prints. Pure: no probe, no network.

    Separate from the probe so that ``init`` can ask the cache **once** and use the answer
    twice — for the note it prints and for the flag it puts on the report. Two probes would
    not merely be wasteful; they would be two answers to one question, free to disagree the
    moment somebody's first ingest finished between them.
    """
    if plan is None:
        return r.Check(
            name="models",
            state="unknown",
            detail=(
                "the embeddings extra is not installed, so there is no backend here to have "
                "weights. Install `manicule[embeddings]`."
            ),
            # The idiom this project documents (README, "Install"). `pip install` would be
            # advice for a distribution nobody installs that way — this is a checkout and uv.
            remedy="uv sync --all-extras",
        )
    if plan.error:
        return r.Check(
            name="models",
            state="failing",
            detail=f"the configured embedding artifact is invalid: {plan.error}",
            facts={
                "repo": plan.repo,
                "provider": plan.provider,
                "present": False,
                "configuration_valid": False,
            },
            remedy=plan.error,
        )
    if plan.present:
        return r.Check(
            name="models",
            state="ok",
            detail=f"{plan.repo} is on this machine; no download is pending",
            facts={
                "repo": plan.repo,
                "provider": plan.provider,
                "present": True,
                "card_present": plan.card_present,
                "revision": plan.revision,
                "ref": plan.ref,
            },
        )
    # Named per backend rather than as one line for both. `--full --mlx` fetches the parity
    # model, the ONNX export and the MLX conversion — about 3.6 GB to seed a backend that
    # loads a third of it — so the advice a Mac reader follows has to be the narrow flag, or
    # it costs them more than saying nothing would have.
    seed = f"uv run tools/prefetch_embedding_models.py --backend {plan.provider}"
    offline_env = _hub_offline_env()
    offline = os.environ.get(offline_env) if offline_env else None
    if offline:
        # The variable's **name and that it is set**, never its value. What matters here is
        # that fetching is forbidden, which the name alone says; the value is an environment
        # variable's contents, and a diagnostic that prints those is one nobody can paste into
        # an issue. It is also the specific thing this command is not allowed to do.
        return r.Check(
            name="models",
            state="failing",
            detail=(
                f"{plan.repo} is not on this machine and {offline_env} is set, which forbids "
                f"fetching it, so the first search refuses rather than waits. Seed it with "
                f"`{seed}` from a host that can reach the hub, or point embedding.model at a "
                f"local directory holding the weights."
            ),
            facts={
                "repo": plan.repo,
                "provider": plan.provider,
                "present": False,
                "card_present": plan.card_present,
                "offline_env": offline_env,
                "offline_env_set": True,
                "revision": plan.revision,
                "ref": plan.ref,
            },
            remedy=seed,
        )
    return r.Check(
        name="models",
        state="ok",
        detail=(
            f"{plan.repo} is not on this machine yet, so the first `manicule index` downloads "
            f"{plan.size} before it indexes anything. Nothing is wrong; it is a wait, once. "
            f"Run `{seed}` to take it now instead."
        ),
        facts={
            "repo": plan.repo,
            "provider": plan.provider,
            "present": False,
            "card_present": plan.card_present,
            "size": plan.size,
            "revision": plan.revision,
            "ref": plan.ref,
        },
        remedy=seed,
    )


def _hub_offline_env() -> str:
    """The hub's own offline switch, named without importing an extra that may be absent.

    Read from :mod:`manicule.embedding.runtimes.hub` rather than repeated as a literal, so the
    name ``doctor`` prints and the name the fetch actually consults cannot drift. An install
    with no embeddings extra gets an empty string, which reads as "there is no such switch
    here" — correct, because there is also no backend to switch off.
    """
    try:
        from manicule.embedding.runtimes.hub import OFFLINE_ENV  # noqa: PLC0415 - an extra
    except ImportError:
        return ""
    return OFFLINE_ENV


def _hit(candidate: Candidate, documents: Mapping[str, Document], *, workspace: str) -> r.SearchHit:
    """One ranked passage as a search reports it, attributed to the workspace it came from."""
    document = documents[candidate.chunk.document_id]
    return r.SearchHit(
        document_id=candidate.chunk.document_id,
        chunk_id=candidate.chunk.id,
        uri=document.uri,
        title=document.title,
        heading_path=candidate.chunk.heading_path,
        kind=candidate.chunk.kind.value,
        anchor=_json_object(candidate.chunk.anchor.model_dump(mode="json")),
        provenance=source_reference(document),
        knowledge=knowledge_reference(document),
        workspace=workspace,
        score=candidate.score,
        scores=dict(candidate.scores),
        text=candidate.chunk.text,
        token_count=candidate.chunk.token_count,
    )


async def _documents_in(
    store: DocumentSurface,
    workspace: str,
    document_ids: Iterable[str],
    *,
    readers: frozenset[str] | None = None,
) -> dict[str, Document]:
    """The documents of ``document_ids`` that ``workspace``'s store can see, keyed by id.

    One query rather than one per document, and it returns what was found and says nothing
    about what was not — see :meth:`ApplicationService._scoped_documents` for why each caller
    decides that for itself. ``readers`` narrows it to what that reader set may read; left out,
    every document comes back carrying its gates, for a caller that checks them itself.
    """
    asked = frozenset(document_ids)
    if not asked:
        return {}
    page = await store.list_documents(
        Filter(workspace_ids=frozenset({workspace}), document_ids=asked, readers=readers),
        limit=len(asked),
    )
    # Restricted to what was asked for. A store that returns more than the filter allowed is a
    # defect its own conformance suite owns; here the question is only which of the requested
    # documents came back.
    return {document.id: document for document in page if document.id in asked}


def _reader_group(group: ReaderGroup) -> r.ReaderGroupSummary:
    return r.ReaderGroupSummary(
        id=group.id, name=group.name, members=group.members, sources=group.sources
    )


def _source_and_groups(source: str, groups: Sequence[str]) -> str:
    """The source named, once both a source and at least one group were.

    Raises:
        ValueError: The source is blank, or no group was named. A grant to nobody would read
            as restricting the source to nobody and do nothing at all.
    """
    named = source.strip()
    if not named:
        msg = "name the source to grant or revoke; it was empty"
        raise ValueError(msg)
    if not groups:
        msg = f"name at least one reader group to grant or revoke {named!r} for"
        raise ValueError(msg)
    return named


def _generation_of(store: object) -> int | None:
    """The generation counter of ``store``, or ``None`` for one that keeps none."""
    return store.generation if isinstance(store, SupportsGeneration) else None


async def _reader_set_of(store: object) -> frozenset[str] | None:
    """The reader set of the caller in progress, in the workspace ``store`` serves.

    ``None`` — nothing restricts this caller — in three cases, and in each of them it is the
    answer rather than a fallback: the operator at this machine, who holds every authority the
    process has; a store that keeps no reader gates (:class:`~manicule.app.ports.ReaderStore`);
    and a workspace where no document carries a gate, which is every workspace of an
    installation that configured none. That last case is what keeps such an installation
    reading exactly as it did before readers existed: no predicate, and the same cache keys.

    Otherwise the caller is restricted. A person holds themself and each group they are in. A
    caller with no person behind them — a key nobody owns — holds nothing, and so reads only
    what carries no gate: there is nobody to put in a group. Administrators are not exempt; an
    administrator who needs to read a restricted source can join a group granted it, and that
    is recorded where every membership change is.
    """
    caller = current()
    if caller.is_local or not isinstance(store, ReaderStore):
        return None
    if not await store.has_reader_gates():
        return None
    if caller.user_id is None:
        return frozenset()
    return await store.reader_principals(caller.user_id)


async def _reader_set_across(opened: Sequence[OpenedWorkspace]) -> frozenset[str] | None:
    """One reader set for a search spanning ``opened``: the union of the caller's in each.

    Safe to union because a group principal names a group by its id, which is unique across the
    installation, and a workspace's store finds no grant naming another workspace's group. It
    is ``None`` only when every workspace's is.
    """
    held = [await _reader_set_of(workspace.documents) for workspace in opened]
    restricted = [readers for readers in held if readers is not None]
    if not restricted:
        return None
    return frozenset[str]().union(*restricted)


def _millis(started: float) -> int:
    return max(int((time.monotonic() - started) * 1000), 0)


def _discard_outcome(task: asyncio.Future[Any]) -> None:
    """Collect a late check's result or error so the loop does not warn about it."""
    if not task.cancelled():
        task.exception()


def _severity(state: r.CheckState) -> int:
    return {"ok": 0, "degraded": 1, "failing": 2, "unknown": 1}.get(state, 1)


READY_PROBE_SECONDS = 2.0
"""How long ``/readyz`` waits for the store before answering from the last answer it has."""

READY_REUSE_SECONDS = 1.0
"""How long a readiness answer, either way, is reused instead of asking the store again."""

READY_STALE_GRACE_SECONDS = 120.0
"""How long a store that has stopped answering is still reported ready, after its last yes."""

DOCTOR_CHECK_SECONDS = 20.0
"""How long one ``doctor`` check may run when serving, before it is reported ``unknown``."""

DOCTOR_BUDGET_SECONDS = 60.0
"""How long a whole served ``doctor`` may run; checks after it is spent are reported unmeasured."""

GMAIL_PROBE_TTL_SECONDS = 30.0
"""How long a Gmail source's probe result is reused.

``doctor`` is asked for repeatedly by anything that renders it — the web dashboard, a health
poll — and each probe is a token exchange and a ``users.getProfile`` against Google's quota. A
fresh process (the command line) has nothing cached, so ``manicule doctor`` always measures.
"""

_gmail_clock: Callable[[], float] = time.monotonic
_gmail_observations: dict[tuple[str, str], tuple[float, str]] = {}
"""``(source, digest of its options)`` to ``(when, outcome)``. Digested so a secret set in the
options is not kept as a dictionary key, and keyed by options so editing a source is a miss."""

GMAIL_PROBE_DEADLINE_SECONDS = 15.0
"""How long ``doctor`` waits for one Gmail source's probe before calling it unreachable.

The credential's own timeout is the *sync* request timeout, and it applies to each of the two
requests a probe makes; a diagnostic's latency should not be set by a setting meant for a
large download. Sources are probed concurrently, so this bounds the whole sweep.
"""


def _resolve_gmail_source(name: str, options: Mapping[str, Any]) -> GmailConfig | str:
    """The source's settings with its secrets resolved, or the fixed word for what is wrong.

    Done on every call, ahead of any reuse of an earlier probe: a secret removed from the
    environment a moment ago must not be reported as a working credential for the rest of the
    reuse window. Nothing here asks Google.
    """
    from manicule.connectors.config import (  # noqa: PLC0415 - no HTTP stack at import
        GmailConfig,
        resolve_gmail_credentials,
    )

    try:
        config = GmailConfig.model_validate(options)
    except ValidationError:
        return "invalid_options"
    try:
        return resolve_gmail_credentials(config, instance=name)
    except ConfigError:
        return "missing_secret"


async def _observed_gmail_outcome(name: str, options: Mapping[str, Any]) -> tuple[str, float]:
    """A source's outcome and how many seconds old it is (``0.0`` when measured just now).

    A probe is reused only for the same source with the same settings **and the same resolved
    secrets**, so replacing a token is a new measurement rather than a stale answer about the old
    one, and a problem found locally is reported as it stands, never remembered.
    """
    resolved = _resolve_gmail_source(name, options)
    if isinstance(resolved, str):
        return resolved, 0.0
    material = json.dumps(
        [
            resolved.model_dump(mode="json"),
            resolved.client_secret.get_secret_value() if resolved.client_secret else "",
            resolved.refresh_token.get_secret_value() if resolved.refresh_token else "",
        ],
        sort_keys=True,
    )
    key = (name, hashlib.blake2b(material.encode(), digest_size=16).hexdigest())
    now = _gmail_clock()
    held = _gmail_observations.get(key)
    if held is not None and now - held[0] < GMAIL_PROBE_TTL_SECONDS:
        return held[1], now - held[0]
    word = await _probe_gmail_source(name, resolved)
    if word == "dependency_missing":
        _gmail_observations.pop(key, None)
    else:
        _gmail_observations[key] = (_gmail_clock(), word)
    return word, 0.0


async def _probe_gmail_source(name: str, resolved: GmailConfig) -> str:
    """One refresh and one ``getProfile`` for a source, as a word from a closed set.

    Every outcome is a fixed word, because the outcome reaches ``doctor``'s ``facts`` and nothing
    a mailbox, Google or a secret supplied may reach those. The word never carries a value.
    """
    from manicule.connectors.credentials import gmail_credential  # noqa: PLC0415
    from manicule.connectors.errors import (  # noqa: PLC0415
        ConnectorError,
        CredentialError,
        GrantRevokedError,
        MailboxMismatchError,
    )

    credential = gmail_credential(resolved, instance=name)
    try:
        async with asyncio.timeout(GMAIL_PROBE_DEADLINE_SECONDS):
            await credential.confirm_mailbox(resolved.account)
    except TimeoutError:
        return "unreachable"
    except ConfigError:
        return "dependency_missing"
    except ConnectorError as error:
        # Most specific first: each of these is a CredentialError, and anything that is not one
        # is Google failing to answer, which says nothing about the credential.
        named = (
            (MailboxMismatchError, "different_mailbox"),
            (GrantRevokedError, "grant_revoked"),
            (CredentialError, "credential_rejected"),
        )
        return next((word for kind, word in named if isinstance(error, kind)), "unreachable")
    return "ok"


OUTLOOK_PROBE_TTL_SECONDS = 30.0
"""How long an Outlook source's probe result is reused, for the reason Gmail's is: ``doctor`` is
asked for repeatedly by anything that renders it, and each probe is a token exchange and a Graph
read."""

OUTLOOK_PROBE_DEADLINE_SECONDS = 15.0
"""How long ``doctor`` waits for one Outlook source's probe before calling it unreachable."""

_outlook_clock: Callable[[], float] = time.monotonic
_outlook_observations: dict[tuple[str, str], tuple[float, str]] = {}
"""``(source, digest of its options and token)`` to ``(when, outcome)``."""


def _resolve_outlook_source(name: str, options: Mapping[str, Any]) -> OutlookConfig | str:
    """The source's settings with its token resolved, or the fixed word for what is wrong.

    Done on every call, ahead of any reuse of an earlier probe: a token removed from the
    environment a moment ago must not be reported as a working credential. Nothing here asks
    Microsoft.
    """
    from manicule.connectors.outlook_config import (  # noqa: PLC0415 - no HTTP stack at import
        OutlookConfig,
        resolve_outlook_credentials,
    )

    try:
        config = OutlookConfig.model_validate(options)
    except ValidationError:
        return "invalid_options"
    try:
        return resolve_outlook_credentials(config, instance=name)
    except ConfigError:
        return "missing_secret"


async def _observed_outlook_outcome(name: str, options: Mapping[str, Any]) -> tuple[str, float]:
    """A source's outcome and how many seconds old it is (``0.0`` when measured just now)."""
    resolved = _resolve_outlook_source(name, options)
    if isinstance(resolved, str):
        return resolved, 0.0
    material = json.dumps(
        [
            resolved.model_dump(mode="json"),
            resolved.refresh_token.get_secret_value() if resolved.refresh_token else "",
        ],
        sort_keys=True,
    )
    key = (name, hashlib.blake2b(material.encode(), digest_size=16).hexdigest())
    now = _outlook_clock()
    held = _outlook_observations.get(key)
    if held is not None and now - held[0] < OUTLOOK_PROBE_TTL_SECONDS:
        return held[1], now - held[0]
    word = await _probe_outlook_source(name, resolved)
    if word == "dependency_missing":
        _outlook_observations.pop(key, None)
    else:
        _outlook_observations[key] = (_outlook_clock(), word)
    return word, 0.0


async def _probe_outlook_source(name: str, resolved: OutlookConfig) -> str:
    """One refresh and one ``GET /me`` for a source, as a word from a closed set.

    **The probe never writes a token.** A rotated refresh token is held in memory and dropped with
    the credential, because ``doctor`` is a read and a read that rewrote the stored secret would
    race the server for it. The previous token is not revoked by use, so nothing is lost.
    """
    from manicule.connectors.errors import (  # noqa: PLC0415
        ConnectorError,
        CredentialError,
        GrantRevokedError,
        MailboxMismatchError,
    )
    from manicule.connectors.outlook_auth import outlook_credential  # noqa: PLC0415

    credential = outlook_credential(
        resolved.model_copy(update={"refresh_token_file": None}), instance=name
    )
    try:
        async with asyncio.timeout(OUTLOOK_PROBE_DEADLINE_SECONDS):
            await credential.confirm_mailbox(resolved.account)
    except TimeoutError:
        return "unreachable"
    except ConfigError:
        return "dependency_missing"
    except ConnectorError as error:
        named = (
            (MailboxMismatchError, "different_mailbox"),
            (GrantRevokedError, "grant_revoked"),
            (CredentialError, "credential_rejected"),
        )
        return next((word for kind, word in named if isinstance(error, kind)), "unreachable")
    return _outlook_persistence(resolved)


def _outlook_persistence(resolved: OutlookConfig) -> str:
    """Whether a rotated refresh token would be kept: ``ok``, or the fixed word for why not.

    Static, because ``doctor`` is a read and a probe that rotated a token onto disk would race the
    server for it. Microsoft rotates the token on every refresh; one that is not kept leaves the
    stored token on its original lifetime, so the grant silently ends about three months after
    login (``docs/connectors/outlook.md`` §1.2).
    """
    if resolved.refresh_token_file is None:
        return "token_not_persisted"
    folder = Path(resolved.refresh_token_file).parent
    if not (folder.is_dir() and os.access(folder, os.W_OK | os.X_OK)):
        return "token_file_unwritable"
    return "ok"


def _listed(names: Iterable[str]) -> str:
    """Source names in a sentence, sorted, quoted, comma separated.

    Sorted so that a diagnostic reads the same twice running, which matters when somebody is
    comparing two ``doctor`` outputs to see what changed.
    """
    return ", ".join(repr(name) for name in sorted(names))


def _ignored(message: str) -> None:
    """A progress callback for a request that cannot report any.

    Named rather than written as a lambda at the call site, because a lambda that discards its
    argument reads as an oversight and this is a statement: a ``Held`` frame is answered from a
    dictionary, so there is nothing for the server to say on the way.
    """
    del message


def _parse_value(value: str) -> JsonValue:
    """JSON when it parses, the string when it does not.

    ``true``, ``12`` and ``["a"]`` mean what they look like; ``qwen2.5:14b`` is a string
    rather than a syntax error, which is the far commoner case at a terminal.
    """
    try:
        parsed: JsonValue = json.loads(value)
    except json.JSONDecodeError:
        return value
    return parsed


def pre_upgrade_destination(data_dir: Path, *, moment: int) -> Path:
    """Where ``upgrade`` writes the snapshot it takes before anybody installs anything.

    **A sibling of the data directory, never inside it.** The obvious place —
    ``<data_dir>/backups/`` — is refused by :func:`~manicule.storage.backup.create_backup`,
    which will not write a snapshot into the directory it is snapshotting because the copy
    would include itself. That guard is right and the caller was wrong, and the result was a
    command whose documented default form failed every time it ran
    ([#66](https://github.com/mgd43b/manicule/issues/66)): the only way to upgrade was to pass
    ``--skip-backup``, which skips the part that is dangerous to skip.

    Named from the data directory rather than fixed, so two installations on one machine do
    not write into each other's, and placed beside it rather than under ``$XDG_STATE_HOME``
    because a pre-upgrade snapshot is a copy of the corpus — not state, not cache, and not
    something to put where a cleaner might reasonably delete it. The trade is that ``doctor``
    examines ``<data_dir>`` and does not look here; the snapshot directory is created and
    verified ``0700`` by ``backup`` itself, and ``upgrade`` reports the path it used.

    Args:
        data_dir: The directory being backed up.
        moment: Unix seconds, which becomes the leaf name. Passed in rather than read here,
            so the caller — and a test — can say what it is.

    Returns:
        An absent directory, ready to be created by whoever writes into it.
    """
    return data_dir.parent / f"{data_dir.name}-backups" / f"pre-upgrade-{moment}"


AUTHORED_SUFFIX = ".md"
"""The one extension an authored document is written under.

Fixed rather than derived from the body or supplied by the caller. A caller that could name an
extension could name the media type the parser chain picks, which is a second way of deciding
what a document *is* alongside the one the connector already has — and the operation is
markdown authoring, so there is nothing for the choice to express.
"""


def _require_segment(value: str, what: str) -> None:
    """Refuse anything that is not one ordinary path component.

    Separators, ``.``, ``..``, an absolute path, a drive letter, a NUL: each refused by name so
    the message says which rule was broken rather than reporting a resolved path somebody has
    to reverse-engineer. The last clause is the general one — a value that does not survive
    normalization unchanged is not the value it appears to be, whatever produced the difference.

    **This is belt to :func:`_authored_path`'s braces.** The caller supplies no path at all, so
    traversal is already impossible by construction; what this adds is that a slug which *looks*
    like a traversal attempt is refused with a sentence about slugs rather than accepted and
    then silently transformed into a neighboring filename.
    """
    if not value.strip():
        msg = f"a {what} is required and must not be empty or blank"
        raise ValueError(msg)
    if value in {os.curdir, os.pardir}:
        msg = f"{value!r} is not a {what}; it names a directory relative to another one"
        raise ValueError(msg)
    if any(character in value for character in ("/", "\\", "\x00")) or os.sep in value:
        msg = (
            f"a {what} is one path component, so {value!r} is refused: it carries a separator. "
            f"The path a document is written to is derived from the collection and the slug and "
            f"is never supplied by a caller."
        )
        raise ValueError(msg)
    if value != value.strip() or Path(value).is_absolute() or Path(value).name != value:
        msg = (
            f"{value!r} is not usable as a {what}: it does not survive normalization unchanged, "
            f"so the file it names is not the file it reads as"
        )
        raise ValueError(msg)


def _require_directory_collection_name(name: str) -> None:
    """Refuse a name directory mode cannot make both a directory and the same collection.

    Two rules on top of :func:`_require_segment`, each closing a way the directory and the
    collection would stop being one thing.

    **A hidden name is refused.** The filesystem source does not walk dot-directories, so a
    document written under ``.git/`` or ``.trash/`` would be on disk and never indexed — and the
    corpus this mode exists for is a git repository, whose ``.git`` is a top-level directory.

    **A name the workspace would store spelled differently is refused.** Collection names are
    stored NFKC-normalized with whitespace runs collapsed, and a directory name is not, so
    a name in fullwidth letters would be collection ``memo`` over a directory spelled otherwise —
    two names for what this mode promises is one.

    Raises:
        ValueError: Either rule is broken; the message says which.
    """
    from manicule.connectors.filesystem import IGNORED_DIRECTORIES  # noqa: PLC0415 - connectors load lazily

    if name.startswith("."):
        msg = (
            f"{name!r} is a hidden directory name, and the filesystem source does not walk "
            f"hidden directories, so nothing written there would ever be indexed. Choose a "
            f"collection name that does not start with '.'."
        )
        raise ValueError(msg)
    if name in IGNORED_DIRECTORIES:
        msg = (
            f"{name!r} is a directory the filesystem source never walks (a virtual environment, a "
            f"dependency or build cache), so nothing written there would ever be indexed. "
            f"Choose another collection name."
        )
        raise ValueError(msg)
    if " ".join(unicodedata.normalize("NFKC", name).split()) != name:
        msg = (
            f"{name!r} is stored as a collection name in a different spelling (Unicode NFKC, "
            f"single spaces), so its collection and its directory would not have the same name. "
            f"Use the normalized spelling."
        )
        raise ValueError(msg)


def _directory_collection_state(connector: FilesystemConnector, name: str) -> bool:
    """Whether ``<root>/<name>`` is already a directory, refusing what cannot become one.

    Blocking, and called through a thread. Refuses three things that occupy the name without
    being a directory this mode can use:

    * **a file**, which the write could not create a directory over;
    * **a symbolic link**, which would make two names — or a name and somewhere else — one tree,
      so that two collections select the same documents under different addresses;
    * **a different case of the same name**, which on a case-insensitive filesystem (macOS by
      default) *is* the same directory, so ``Notes`` and ``notes`` would be two collections over
      one directory. Refused everywhere rather than only where it collides, because a corpus
      written on one filesystem is cloned onto the other.

    Raises:
        PolicyError: The name is taken by something that is not its directory.
    """
    directory = connector.root / name
    try:
        entries = [entry.name for entry in connector.root.iterdir()]
    except OSError as exc:
        msg = f"cannot list {connector.root} to find collection directories: {exc}"
        raise PolicyError(msg) from exc
    variants = [entry for entry in entries if entry != name and entry.casefold() == name.casefold()]
    if variants:
        msg = (
            f"{connector.root} already holds {variants[0]!r}, which differs from {name!r} only "
            f"by case. On a case-insensitive filesystem the two are one directory, so they "
            f"cannot be two collections. Author into {variants[0]!r}."
        )
        raise PolicyError(msg)
    if name not in entries:
        return False
    if directory.is_symlink():
        msg = (
            f"{directory} is a symbolic link. A collection directory is a real directory beneath "
            f"the root, so that each document has one address and one collection; author into "
            f"another name, or replace the link with the directory it points at."
        )
        raise PolicyError(msg)
    if not directory.is_dir():
        msg = (
            f"{directory} exists and is not a directory, so it cannot be collection {name!r}: a "
            f"collection here is a directory beneath the root. Author into another name, or "
            f"move that file."
        )
        raise PolicyError(msg)
    return True


def _uncovered_check(
    connector: FilesystemConnector,
    uncovered: Sequence[str],
    identifiers: Mapping[str, str],
    facts: dict[str, JsonValue],
) -> r.Check:
    """The ``degraded`` finding for collections whose rule does not select their directory.

    Shared by both authoring modes, which report this state in the same words.
    """
    named = ", ".join(repr(name) for name in uncovered)
    return r.Check(
        name="authoring",
        state="degraded",
        detail=f"{named} holds its documents by hand rather than by rule, so a "
        f"document that reaches its directory by sync rather than by "
        f"`document_create` joins nothing and a collection-scoped search quietly "
        f"returns less.",
        facts=facts,
        remedy=f"manicule collection rule set {shlex.quote(identifiers[uncovered[0]])} "
        f"--uri-prefix {shlex.quote(str(connector.root / uncovered[0]))}",
    )


def _authoring_mode(authoring: AuthoringSettings) -> str:
    """``directories`` or ``list``: how the authorable collections are named, for ``doctor``."""
    return "directories" if authoring.collections_from_directories else "list"


def _collection_directories(connector: FilesystemConnector) -> list[str]:
    """The root's top-level directories that directory-mode authoring treats as collections.

    Blocking. One level, sorted, and only real directories the source would walk: hidden
    entries, symbolic links, files and anything ``exclude`` covers are left out.

    Raises:
        OSError: The root cannot be listed.
    """
    from manicule.connectors.filesystem import IGNORED_DIRECTORIES  # noqa: PLC0415 - connectors load lazily

    return sorted(
        entry.name
        for entry in connector.root.iterdir()
        if not entry.name.startswith(".")
        and entry.name not in IGNORED_DIRECTORIES
        and not entry.is_symlink()
        and entry.is_dir()
        and not connector.excludes(entry)
    )


def _rule_selects(collection: Collection, directory: Path, source: str) -> bool:
    """Whether ``collection``'s rule selects every document ``source`` holds beneath ``directory``.

    **An ancestor counts.** A rule naming ``/corpus/`` does select what is under
    ``/corpus/journals/``. Shared by ``doctor`` and by directory-mode authoring so that the two
    never disagree about whether a collection is its directory.

    **A covering prefix is not enough on its own.** A rule ANDs its selectors, so one that also
    names other sources, media types, tags or a date window selects only part of the directory —
    and one naming another source selects none of it. Each must leave this source's documents in.
    """
    wanted = directory_prefix(str(directory))
    rule = collection.rule
    if rule is None or not any(wanted.startswith(prefix) for prefix in rule.uri_prefixes):
        return False
    return (
        (not rule.sources or source in rule.sources)
        and not rule.media_types
        and not rule.tag_ids
        and rule.updated_after is None
        and rule.updated_before is None
    )


def _authored_markdown(body: str, *, slug: str, local_evidence: frozenset[str]) -> str:
    """The body as it will be written, refusing what would not parse as intended.

    Three refusals, and none of them authors anything. An empty document is a file with no
    content to retrieve, which is a mistake in every case and an expensive one where it
    overwrites a fact that had content. An **unterminated front-matter fence** is the sharper
    one: CommonMark reads ``name: something`` followed by ``---`` as a setext heading, so a
    document whose fence never closes acquires a top-level heading nobody wrote and hangs every
    heading path in the file beneath it. The parser's ``front_matter`` setting skips a *closed*
    fence; it has no way to rescue an open one, and the damage is silent.

    The third is a **structured memory that would not be read as one**
    (:func:`manicule.ingest.knowledge.check`): a document declaring ``knowledge_type`` whose
    evidence is malformed, or whose body lacks the title and sections a reader finds it by. It is
    the same kind of refusal as the other two — validating that what arrives works, never
    supplying what is missing — and it is silent on every document that does not declare one.

    A trailing newline is added when the body has none, which is the one edit made to what a
    caller sent. It is a property of the file rather than of the content — every tool that
    reads the corpus, git included, treats a missing final newline as a difference — and it
    changes no block, no anchor and no chunk.
    """
    if not body.strip():
        msg = "the document body is empty; there would be nothing to index or to cite"
        raise ValueError(msg)
    lines = body.splitlines()
    if lines and lines[0].strip() == FRONT_MATTER_FENCE and front_matter_end(lines) == 0:
        msg = (
            "the front matter opens with `---` and never closes. Left that way the whole block "
            "is read as content, and CommonMark turns its last line into a heading the document "
            "does not have — so every heading path below it would be wrong. Close the fence."
        )
        raise ValueError(msg)
    check_knowledge(body, slug=slug, local_evidence=local_evidence)
    return body if body.endswith("\n") else body + "\n"


def _require_within_ceiling(content: str, connector: FilesystemConnector, source: str) -> None:
    """Refuse a body the configured source would not index, **before** it is written.

    ``max_bytes`` is the operator's own number and the connector already enforces it — but at
    *discovery*, by skipping the file silently, which is right for a corpus somebody else fills
    and wrong here: authoring writes first, so without this the oversized document lands on disk
    and the very next step declines it, leaving a caller holding a path that is never going to be
    indexed and a reason that says nothing about size.

    Measured on the encoded bytes rather than on ``len(content)``, because the ceiling is a file
    size and a character is not a byte. ``None`` means the source declares no ceiling, and this
    invents none: a limit nobody configured would be this function deciding policy, and the
    honest answer to "how large may a document be" is then "as large as the filesystem allows".

    Raises:
        PolicyError: The body exceeds the source's configured ``max_bytes``.
    """
    ceiling = connector.max_bytes
    if ceiling is None:
        return
    size = len(content.encode("utf-8"))
    if size <= ceiling:
        return
    msg = (
        f"the document is {size} bytes and source {source!r} is configured to index nothing "
        f"larger than {ceiling}. Written, it would be skipped at discovery and never indexed, so "
        f"it is refused before anything reaches the disk. Raise `max_bytes` on that connector, "
        f"or split the fact."
    )
    raise PolicyError(msg)


def _require_not_excluded(target: Path, connector: FilesystemConnector, source: str) -> None:
    """Refuse a path the configured source would never walk, **before** it is written.

    The argument :func:`_require_within_ceiling` makes about size, made about place. ``exclude``
    is enforced by the walk, which is right for a corpus somebody else fills — a file that
    matches simply never becomes a document — and wrong here for the same reason a ceiling is:
    authoring writes first and ingests second, so without this the document lands on disk, the
    walk steps over it, and the caller is handed a path that is never going to be indexed.

    Worse than the ceiling, in fact. An oversized document at least fails its own ingest; this
    one succeeds at being written and is then invisible, and the next reconciliation over the
    source is what would finally report it — as a deletion.

    Asked of the derived target rather than of the collection name, because an excluded
    *ancestor* excludes the file too and only the full path knows that.

    Raises:
        PolicyError: The source's ``exclude`` covers where this document would be written.
    """
    if not connector.excludes(target):
        return
    msg = (
        f"{target} is covered by the `exclude` configured on source {source!r} "
        f"({', '.join(connector.exclude)}). Written, it would never be walked and so never "
        f"indexed, so it is refused before anything reaches the disk. Author into a collection "
        f"that source indexes, or narrow the pattern that covers this one."
    )
    raise PolicyError(msg)


def _authored_path(connector: FilesystemConnector, *, collection: str, slug: str) -> Path:
    """Where a document authored into ``collection`` under ``slug`` is written.

    Derived from the two names and the connector's own resolved root, so the caller names no
    part of it, and returned resolved so that this and the path ingestion records are one string.
    Containment is nonetheless asserted with
    :meth:`~manicule.connectors.filesystem.FilesystemConnector.contains` — the same check that
    decides whether a stored document's path may be *read* — because a derivation is an argument
    and a check is a fact, and the two are worth having separately at the one boundary where
    being wrong means writing outside the corpus.

    Raises:
        ConfigError: The derived path resolves outside the root, which can only happen where
            something under the root is a symbolic link out of it.
    """
    target = (connector.root / collection / f"{slug}{AUTHORED_SUFFIX}").resolve()
    if not connector.contains(target):
        msg = (
            f"{target} resolves outside {connector.root}, which is the only tree the "
            f"{connector.name!r} source serves. A path derived from a collection and a slug "
            f"reaches outside a root only through a symbolic link inside it; authoring does "
            f"not follow one, because the connector that later reads the corpus does not."
        )
        raise ConfigError(msg)
    return target


def _declared_identity(target: Path) -> str:
    """The identity ``target``'s sidecar manifest declares, or ``""``. Blocking."""
    from manicule.connectors import sidecar  # noqa: PLC0415 - authoring reads optional sidecars

    return sidecar.declared_identity(target)


def _authored_file_state(target: Path) -> tuple[str | None, str]:
    declared = _declared_identity(target)
    if not target.is_file():
        return None, declared
    try:
        with target.open("rb") as file:
            return file_content_hash(file), declared
    except FileNotFoundError:
        return None, declared


def _matches_authored_path(document: Document, target: Path, root: Path) -> bool | None:
    """Tie a canonical sidecar identity to the file the connector actually read."""
    if document.source_id == str(target) or document.uri == target.as_uri():
        return True
    provenance = Provenance.from_metadata(document.metadata)
    snapshot = provenance.snapshot if provenance is not None else None
    if snapshot is not None and snapshot.path not in {"", "."}:
        return snapshot.path == target.relative_to(root).as_posix()
    return False if document.uri.startswith("file:") else None


async def _finish_authored_file_mutation(work: Coroutine[Any, Any, None]) -> None:
    """Keep the authoring mutex until a started filesystem mutation reaches its boundary."""
    with timed_write_stage("file_write"):
        task = asyncio.create_task(work)
        cancellation: asyncio.CancelledError | None = None
        while True:
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError as exc:
                if task.cancelled():
                    raise
                cancellation = exc
            except Exception as exc:
                if cancellation is not None:
                    raise cancellation from exc
                raise
            else:
                if cancellation is not None:
                    raise cancellation
                return


def _write_authored(target: Path, content: str, *, replace: bool) -> None:
    """Write the file, creating the collection's directory if it is the first document in it.

    Blocking, and called through a thread for that reason. UTF-8 and ``\n`` explicitly rather
    than by platform default: a corpus written on one machine and read on another must not
    differ by the locale of whoever wrote it, and a line ending that varies would move the
    version token of every file it touched.

    **Without ``replace`` the create is exclusive**, and that is what makes the default refusal a
    guarantee rather than a check. Deciding the slug is free and then writing it are two
    syscalls, and between them another process — a second manicule, an editor, a ``git
    checkout`` — can create the file; a plain write would then destroy content this operation
    never saw, having reported that there was none. ``O_EXCL`` moves the decision into the
    create, where the filesystem settles it.

    Raises:
        FileExistsError: The slug was taken between the conflict check and this write, and the
            caller did not ask to replace it.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if replace else os.O_EXCL)
    descriptor = os.open(target, flags, 0o644)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
    except BaseException:
        # An exclusive create made this file, so a write or close that fails (a full disk) has
        # left a partial one that is this call's and nothing else's. Removed, so the caller's
        # take-back can remove the directory too and no truncated document is later indexed.
        # A replacement is not undone: the bytes it truncated are already gone.
        if not replace:
            with contextlib.suppress(OSError):
                target.unlink()
        raise


def _kept(target: Path, indexed: bool, member: bool, collection: str, exc: Exception) -> str:
    """What to say about a file that is on disk after something downstream of it raised.

    Two sentences rather than one, because the caller's next move differs. A document that never
    reached the index is waiting for a sync; one that is indexed and outside its collection is
    findable but unscoped, and the fix is a ``collection add`` rather than a re-index. The
    exception's own text carries the cause in both.

    Named separately from :func:`_not_indexed`, which explains a *reported* failure — an ingest
    that declined and said so. This explains an exception, and the two read differently to
    somebody deciding what to do.
    """
    failure = f"{type(exc).__name__}: {exc}"
    if indexed and not member:
        return f"indexed, and not added to collection {collection!r}: {failure}"
    return f"{target} is on disk and was not indexed: {failure}"


def _not_indexed(error: str, stored: Document | None) -> str:
    """Why a written file is not searchable, in one sentence for the caller who wrote it.

    The ingest run's own error first, because it is the specific one. Then the stored
    document's status detail, which is where a parse or embed refusal lands. Then a fallback
    that is true whatever happened — the counters are on the envelope's payload, and a sentence
    that claimed more than that would be guessing.
    """
    if error:
        return error
    if stored is not None:
        return f"the document is {stored.status.value}" + (
            f": {stored.status_detail}" if stored.status_detail else ""
        )
    return "the ingest run indexed nothing for this path"


def _local(path: Path | str) -> Path:
    """A user-supplied path, with ``~`` expanded.

    A module function rather than an inline call so that expansion — which reads the
    environment and the password database, never the filesystem — is not mistaken for the
    blocking I/O that has to leave the event loop.
    """
    return Path(path).expanduser()


def selected_provider(
    *,
    browser: bool,
    browser_provider: str | None,
    browser_state: Path | str | None,
    manual_cookie: bool,
    configured: BrowserProvider,
    injected: BrowserSessionProvider | None = None,
) -> BrowserProvider:
    """Which way in this login uses, decided once, from flags and then from configuration.

    **A module function taking `configured`, rather than a method reading settings**, because the
    command line has to know the answer *before* a service exists: it decides whether to prompt
    for a Cookie header, and a prompt appearing for a workspace that defaults to a browser would
    ask somebody for exactly the thing the setting exists to avoid. Two implementations of this
    rule would agree everywhere except that case.

    **The decision is here rather than spread across the branches it feeds**, because the property
    that matters is a negative one — that no path can silently become another path — and a
    negative is only checkable where the whole choice is visible. A `--browser-provider` that
    cannot start must raise; it must not arrive at the paste prompt having quietly become
    `manual_cookie`.

    Precedence is flags first, configuration second, and there is no third step. An explicit flag
    is somebody overriding the workspace for one run; the workspace default is what a bare
    `connector login` means; and a workspace that set nothing gets `manual_cookie`, which is what
    every configuration written before this setting existed already did.

    `--browser` is kept and resolves to *the configured browser* rather than to bundled Chromium.
    On a workspace that opted in to `installed_chromium` that is the only reading which is not a
    surprise, and on one that did not it lands on bundled Chromium — what the flag has always
    meant. A workspace whose default is a non-browser provider still gets a browser from it,
    because asking for a browser and being handed a paste prompt is the silent substitution this
    function exists to prevent.

    Args:
        injected: A provider object supplied by a caller, which is the test seam. Its presence
            means a browser path by definition — an object that opens a browser is the only thing
            a caller passes one for — so it selects the configured browser rather than being
            overridden by a `manual_cookie` default.
    """
    browsers = (BrowserProvider.INSTALLED_CHROMIUM, BrowserProvider.BUNDLED_CHROMIUM)
    if browser_provider is not None:
        return _named_provider(browser_provider)
    if browser_state is not None:
        return BrowserProvider.BROWSER_STATE
    if manual_cookie:
        return BrowserProvider.MANUAL_COOKIE
    if browser or injected is not None:
        return configured if configured in browsers else BrowserProvider.BUNDLED_CHROMIUM
    return configured


def _named_provider(requested: str) -> BrowserProvider:
    """One `--browser-provider` value as a member, accepting the spelling a terminal invites.

    Hyphens and underscores are both accepted because the flag reads as `installed-chromium` on
    a command line and the setting reads as `installed_chromium` in TOML, and a person who typed
    the other one has made no mistake worth a refusal. Case is folded for the same reason.

    Raises:
        ConfigError: The value names no provider. The message lists them, because a refusal for
            a mistyped enum that does not say what the options were is a refusal that costs a
            second run to learn nothing.
    """
    folded = requested.strip().lower().replace("-", "_")
    try:
        return BrowserProvider(folded)
    except ValueError:
        known = ", ".join(member.value.replace("_", "-") for member in BrowserProvider)
        msg = f"--browser-provider {requested!r} names no provider. Available: {known}."
        raise ConfigError(msg) from None


def _state_cookies(
    config: ConfluenceConfig, path: Path | str, *, allow_insecure: bool
) -> Mapping[str, SecretStr]:
    """The cookies in a Playwright state file that belong to this instance.

    Three steps, each independently testable and each refusing for its own reason: read the file
    (permissions, size), parse it (shape), filter it (origin). The last is the same function the
    browser path uses, so a state file and a live browser cannot disagree about which cookies are
    Confluence's.

    Raises:
        ConfigError: The file cannot be read or is not a state document, or it carries nothing
            for this instance. The message never includes any of the contents — the whole file
            is secret, and a diagnostic quoting the offending entry would put a session cookie
            in a terminal and a log.
    """
    from manicule.connectors.browser import (  # noqa: PLC0415 - kept beside its only use
        cookies_from_state,
        origin_cookies,
        read_state_file,
    )

    found = origin_cookies(
        cookies_from_state(read_state_file(_local(path), allow_insecure=allow_insecure)),
        base_url=config.base_url,
    )
    if not found:
        msg = (
            f"the browser state has no cookies for {config.base_url}. A state file records the "
            f"cookies of whatever was signed in when it was written, so this one is most likely "
            f"from a different site — or from a sign-in that did not reach Confluence itself. "
            f"Nothing has been stored and any previously stored session is untouched."
        )
        raise ConfigError(msg)
    return found


def _bounded_root(candidate: Path | str | None, root: Path, source: str) -> Path:
    """Where a ``--source`` conversion may walk: the connector's root, or a directory inside it.

    ``None`` is the ordinary case and means the whole root. Anything else is a **caller-supplied
    narrowing**, and narrowing is the operation that has to be bounded — a source name that could
    be paired with any path at all would make the configured root decorative and turn a connector
    into a handle for writing manifests into an unrelated tree.

    Two guards, and they answer different questions:

    *The final component may not be a symlink.* Refused outright rather than resolved, because
        the walk beneath does not follow symlinks either
        (:func:`~manicule.connectors.enriched_html._walk`). Accepting one here would make the
        entry point disagree with everything under it: a link inside the root pointing at a
        second tree would be walked as though the operator had named that tree, which they did
        not, and the manifests would land beside files the connector will never discover.

    *The fully resolved path must be the root or inside it.* Containment is checked after
        resolution rather than on the string, so ``..`` segments, an absolute path elsewhere, and
        a symlinked *parent* are all one question with one answer. Comparing the text would leave
        ``root/../../etc`` looking like a path under ``root``, which is the traversal this is for.

    A relative candidate is joined to the root, because that is what "a subdirectory of this
    source" means to somebody typing it. An absolute one is taken as given. Either way it is the
    resolved result that is checked, so the two spellings cannot get different answers.

    Raises:
        ConfigError: The candidate is a symlink, or resolves outside ``root``.
    """
    if candidate is None:
        return root
    supplied = _local(candidate)
    within = root / supplied if not supplied.is_absolute() else supplied
    if within.is_symlink():
        msg = (
            f"{str(supplied)!r} is a symbolic link. Sidecar generation does not follow symlinks "
            f"— neither does the walk beneath it, nor the connector that later reads the corpus "
            f"— so a link is refused rather than resolved. Name the directory itself."
        )
        raise ConfigError(msg)
    try:
        resolved = within.resolve()
    except OSError as exc:  # pragma: no cover - an unresolvable path is refused the same way
        msg = f"{str(supplied)!r} cannot be resolved ({exc.strerror or exc})"
        raise ConfigError(msg) from exc
    if resolved != root and root not in resolved.parents:
        msg = (
            f"{str(supplied)!r} resolves to {resolved}, which is outside {source!r}'s configured "
            f"root {root}. A source's root is what bounds every file this may write beside; a "
            f"path outside it is a different corpus, so name it as an argument on its own "
            f"instead of narrowing a source to reach it."
        )
        raise ConfigError(msg)
    return resolved


def _relative_to(path: Path, root: Path) -> str:
    """``path`` under ``root``, or its own string when it is somehow not under one.

    The fallback is not expected — the walk refuses anything outside the root — but a report is
    not worth raising over, and a full path is a true statement where a wrong relative one would
    be a misleading short answer.
    """
    try:
        return str(path.resolve().relative_to(root))
    except ValueError:  # pragma: no cover - the walk already refuses this
        return str(path)


def _read_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _role(value: str) -> Role:
    """A role by name, or a refusal listing the ones that exist.

    Raises:
        ConfigError: ``value`` is not a role manicule has.
    """
    try:
        return Role(value)
    except ValueError as exc:
        allowed = ", ".join(item.value for item in Role)
        msg = f"no such role {value!r}. Available: {allowed}"
        raise ConfigError(msg) from exc


def _update_config(path: Path, mutate: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    """Read the config file, change it, validate the **whole** tree, then write it.

    Blocking, and called through :func:`asyncio.to_thread` by everything that edits
    configuration. Validation is not a formality here: it happens before the write, with the
    edited document passed as overrides, so a setting that is valid alone and contradicts
    another one never reaches the file. A config file that fails at the next start is a
    manicule that does not start.

    The file is rewritten rather than patched, so hand-written comments do not survive — the
    same trade :func:`manicule.config.loader.save_settings` makes, for the same reason.
    """
    document = _read_toml(path)
    mutate(document)
    load_settings(**document).require_valid()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tomli_w.dumps(document), encoding="utf-8")
    # The file can hold nothing secret by construction — `config set` refuses a credential —
    # but it names data directories and endpoints, and 0600 is what the rest of the data
    # directory uses.
    path.chmod(0o600)
    return document


def _plugin_mutation(name: str, *, enabled: bool) -> Callable[[dict[str, Any]], None]:
    """The edit that enables or disables one plugin.

    Disabling writes the name into ``plugins.disabled`` and never uninstalls anything.
    Enabling removes it from that list **and** adds it to ``plugins.enabled`` when an
    allowlist is in force — dropping it from the deny list alone would leave a plugin that
    reads as enabled and is still filtered out by the allowlist.
    """

    def mutate(document: dict[str, Any]) -> None:
        plugins: object = document.setdefault("plugins", {})
        if not isinstance(plugins, dict):  # pragma: no cover - a hand-edited file
            msg = "the config file's [plugins] section is not a table"
            raise ConfigError(msg)
        section = cast("dict[str, Any]", plugins)
        denied = [str(item) for item in _as_list(section.get("disabled"))]
        if enabled:
            section["disabled"] = [item for item in denied if item != name]
        elif name not in denied:
            section["disabled"] = [*denied, name]
        allowed = section.get("enabled")
        if isinstance(allowed, list) and enabled:
            listed = [str(item) for item in allowed]  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]
            if name not in listed:
                section["enabled"] = [*listed, name]

    return mutate


def _initial_configuration(settings: Settings, provider: str) -> Callable[[dict[str, Any]], None]:
    """The edit ``init`` makes: a backend this machine can run, and a bind that is loopback."""

    def mutate(document: dict[str, Any]) -> None:
        embedding = cast("dict[str, Any]", document.setdefault("embedding", {}))
        embedding["provider"] = provider
        embedding.setdefault("model", settings.embedding.model)
        document.setdefault("workspace", settings.workspace)
        document.setdefault("data_dir", str(settings.data_dir))
        security = cast("dict[str, Any]", document.setdefault("security", {}))
        transport = cast("dict[str, Any]", security.setdefault("transport", {}))
        # Written out rather than left to the default. An operator reading their own config
        # file should be able to see that the bind is loopback without having to know what
        # manicule would have chosen for them.
        transport.setdefault("bind_host", "127.0.0.1")

    return mutate


def _assign(document: dict[str, Any], parts: Sequence[str], value: JsonValue) -> None:
    """Set one dotted key, creating the tables on the way to it."""
    cursor: dict[str, Any] = document
    for part in parts[:-1]:
        existing: object = cursor.get(part)
        if not isinstance(existing, dict):
            existing = {}
            cursor[part] = existing
        cursor = cast("dict[str, Any]", existing)
    cursor[parts[-1]] = value


def _config_key_parts(key: str) -> list[str]:
    """Resolve a dotted CLI key, including component slots whose names contain one dot."""
    raw = key.replace('"', "").split(".")
    component_field_parts = 5
    if len(raw) >= component_field_parts and raw[:2] == ["plugins", "config"]:
        return [*raw[:2], f"{raw[2]}.{raw[3]}", *raw[4:]]
    return raw


def _validated_cidrs(allowed_ips: Sequence[str]) -> tuple[str, ...]:
    """Every entry as a network, on :class:`~manicule.config.settings.TransportSettings`'s own
    rule for ``trusted_proxies``: ``ip_network(..., strict=False)``, so a bare host address means
    that single host.

    Raises:
        ConfigError: An entry is not an address or a CIDR range, naming it.
    """
    from ipaddress import ip_network  # noqa: PLC0415

    for entry in allowed_ips:
        try:
            ip_network(entry, strict=False)
        except ValueError as exc:
            msg = f"{entry!r} is not an address or a CIDR range for allowed_ips ({exc})"
            raise ConfigError(msg) from exc
    return tuple(allowed_ips)


def _key_owner_for(caller: Caller, requested_role: Role) -> str | None:
    """Who a newly minted key belongs to, and the role cap that comes with not being an admin.

    See :meth:`ApplicationService.api_key_create` for the reasoning; this is only the rule.

    Raises:
        PolicyError: The caller may not mint a key at all, or not one with ``requested_role``.
    """
    if caller.is_local:
        return None
    if caller.holds(Role.ADMIN):
        # A signed-in administrator's key is theirs; an unowned admin key — the operator's
        # delegate — mints unowned keys, and nothing else can.
        return caller.user_id
    if not caller.user_id:
        msg = (
            "minting an API key requires being signed in, an administrator, or the local "
            "operator — this caller is none of those"
        )
        raise PolicyError(msg)
    if caller.role is not None and RANK[requested_role] > RANK[caller.role]:
        msg = (
            f"cannot mint a key with role {requested_role.value!r}: that is more authority "
            f"than this caller holds ({caller.role.value!r})"
        )
        raise PolicyError(msg)
    return caller.user_id


def _validate_structural_chunker_config(
    document: Mapping[str, object], parts: Sequence[str]
) -> None:
    """Reject an accepted-but-inert component edit before the config file is written."""
    if list(parts[:3]) != ["plugins", "config", "chunker.structural"]:
        return
    from pydantic import ValidationError  # noqa: PLC0415

    from manicule.parsers.config import StructuralChunkerConfig  # noqa: PLC0415

    plugins = _as_mapping(document.get("plugins"))
    configured = _as_mapping(plugins.get("config"))
    raw = _as_mapping(configured.get("chunker.structural"))
    try:
        StructuralChunkerConfig.model_validate(raw)
    except ValidationError as exc:
        detail = "; ".join(
            f"{'.'.join(str(item) for item in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        )
        msg = f'invalid plugins.config."chunker.structural": {detail}'
        raise ConfigError(msg) from exc


def _vector_index_state(state: AnnIndexState) -> r.VectorIndexState:
    """Flatten the store's index state into the payload every surface reports.

    Flat rather than nested, because the index's own facts and the corpus's facts are read
    together — "316 partitions over 100 000 vectors, 40 of them uncovered" is one sentence —
    and a nested ``index`` object would make half of it optional at every call site that only
    wants to know whether search is still exact.
    """
    index = state.index
    return r.VectorIndexState(
        lifecycle=str(state.lifecycle),
        threshold=state.threshold,
        rows=state.rows,
        exact=state.exact,
        due=state.due,
        generation=state.generation,
        index_name=index.name if index else None,
        index_type=index.index_type if index else None,
        distance_metric=index.distance_type if index else None,
        num_partitions=index.num_partitions if index else None,
        num_sub_vectors=index.num_sub_vectors if index else None,
        build_generation=index.build_generation if index else None,
        indexed_rows=index.indexed_rows if index else 0,
        unindexed_rows=index.unindexed_rows if index else 0,
        coverage=index.coverage if index else 1.0,
        detail=state.detail,
    )


def _migration_detail(outcome: VectorMigration, expected: int, destination: str) -> str:
    """One sentence naming what an operator should do next, or that the move is done.

    Ordered by what changes a decision. A source that disagrees with the authority outranks
    everything, because it is the one finding that makes the *destination* untrustworthy for a
    reason the destination cannot be asked about — and it is as true before the copy as after,
    so a plan reports it while the vectors are still in a directory somebody can repair.
    """
    short = expected - outcome.source_rows
    if short > 0:
        return (
            f"the embedded index holds {outcome.source_rows} vector(s) but the authority "
            f"accounts for {expected} chunk(s), so {short} are already missing before anything "
            f"moves. Copying now carries the shortfall across faithfully. Run `manicule index` "
            f"first to embed what is absent, or accept that the destination starts incomplete."
        )
    if outcome.dry_run:
        return (
            f"would copy {outcome.source_rows} vector(s) from {outcome.generation} into "
            f"{outcome.storage_name or 'the destination'} without calling the embedder. "
            f"Nothing has been written; pass --yes to perform it."
        )
    carried = f"copied {outcome.copied} vector(s) into {outcome.storage_name}, no embedder called"
    if outcome.unverified:
        return (
            f"{carried}. {outcome.unverified} of them predate the numerical-integrity contract "
            f"and still record no checksum; `manicule vector-checksum --yes` clears that "
            f"against the destination now that it holds them."
        )
    return (
        f"{carried}. Verify with `manicule vector-checksum --verify`, and once the destination "
        f"answers searches, the vectors directory is no longer read and can be removed — "
        f"`manicule backup` does not capture {destination}, so plan that side separately."
    )


def _checksum_detail(coverage: VectorChecksumCoverage, pass_: VectorChecksumBackfill) -> str:
    """One sentence naming what an operator should do next, or that nothing is owed.

    Ordered worst first: refused rows are a damaged directory and outrank an unfinished
    backfill, which outranks a corpus that is simply fine.
    """
    if coverage.failed:
        listed = ", ".join(f"{count} {kind}" for kind, count in sorted(coverage.failures.items()))
        return (
            f"{coverage.failed} row(s) failed numerical integrity ({listed}). A malformed row "
            f"is missing its checksum or its version, or carries a digest that cannot be read, "
            f"so nothing can be compared; a mismatched row holds numbers that are not the numbers "
            f"its checksum was taken from. Rebuild the affected generation from retained "
            f"source bytes rather than trusting these vectors."
        )
    if pass_.unhashable:
        return (
            f"{pass_.unhashable} row(s) hold a vector that cannot be checksummed at all and "
            f"were left untouched. They are already unusable for ranking; a rebuild is what "
            f"replaces them."
        )
    if pass_.remaining:
        wrote = "would write" if pass_.dry_run else "wrote"
        return (
            f"{wrote} {pass_.written} checksum(s); {pass_.remaining} row(s) predate the "
            f"contract and still record none. Run this again until none remain."
        )
    if not coverage.scanned:
        return "there is no vector table here yet, so there is nothing to cover."
    if coverage.recomputed:
        return (
            f"every one of {coverage.rows} stored vector(s) still matches the checksum written "
            f"beside it. That establishes the numbers on disk are the numbers that were "
            f"written; it does not establish that the model produced the right ones."
        )
    return f"every one of {coverage.rows} stored vector(s) carries a checksum."


def _vector_checksum_coverage(
    coverage: VectorChecksumCoverage,
) -> r.VectorChecksumCoverageReport:
    """Flatten the store's coverage into the payload every surface reports.

    ``unverified`` and ``complete`` are derived on the core value and copied here rather than
    recomputed, so a surface cannot arrive at a different answer from the store's own by
    subtracting two numbers slightly differently.
    """
    return r.VectorChecksumCoverageReport(
        rows=coverage.rows,
        recorded=coverage.recorded,
        unverified=coverage.unverified,
        verified=coverage.verified,
        failed=coverage.failed,
        failures=dict(coverage.failures),
        recomputed=coverage.recomputed,
        scanned=coverage.scanned,
        complete=coverage.complete,
    )


def _reported_vector_checksums(
    coverage: VectorChecksumCoverage | None,
) -> r.VectorChecksumCoverageReport | None:
    """The same conversion for a backend that keeps no checksums at all."""
    return None if coverage is None else _vector_checksum_coverage(coverage)


def _reported_vector_index(state: AnnIndexState | None) -> r.VectorIndexState | None:
    """The same conversion for a backend that may have no ANN lifecycle at all.

    The optional case wraps the total one rather than the reverse, so no call site that already
    holds a state has to reason about a ``None`` the type says cannot arrive.
    """
    return None if state is None else _vector_index_state(state)


def _as_list(value: object) -> list[object]:
    return list(value) if isinstance(value, list) else []  # pyright: ignore[reportUnknownArgumentType]


def _as_mapping(value: object) -> Mapping[str, object]:
    return value if isinstance(value, dict) else {}  # pyright: ignore[reportUnknownVariableType]


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _text_or_none(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _int(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _float_or_none(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _json_object(value: object) -> dict[str, JsonValue]:
    return value if isinstance(value, dict) else {}  # pyright: ignore[reportUnknownVariableType]


__all__ = ["DEFAULT_SOURCE", "DEFAULT_SWEEP_BATCH", "ApplicationService", "AskAside", "hardware"]
