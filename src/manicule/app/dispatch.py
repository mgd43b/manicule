"""Running one operation and turning whatever happened into an envelope.

Shared by both surfaces, and that is the whole point. If the command line mapped errors one
way and the MCP tool another, the two would disagree about what a failure *is* — and the tool
is the one an assistant calls unattended, where a stack trace is not an answer and a bare
"error" is not either.

Every failure that a caller could act on becomes ``ok: false`` with a type, a message and,
where there is something specific to say, a hint. Anything else propagates: a bug in manicule
is not a result, and dressing one up as a well-formed envelope is how a broken installation
reports success at being broken.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from manicule.app.results import (
    UNSUCCESSFUL_RECONCILIATIONS,
    ConnectorReconciled,
    DocumentCreated,
    DocumentMoved,
    Envelope,
    ErrorInfo,
    IngestReport,
    Payload,
    RebuildRunReport,
    ReembedRunReport,
    SnapshotStatusReport,
    failed,
    succeeded,
)
from manicule.app.tenancy import CrossWorkspaceError, UnreadableDocumentError
from manicule.core.errors import (
    AcquisitionLeaseHeldError,
    AmbiguousHandleError,
    ConfigError,
    FingerprintMismatchError,
    ManiculeError,
    PolicyError,
    RateLimitedError,
    StorageBusyError,
    UnknownComponentError,
    UnknownEntityError,
)
from manicule.core.rebuild import (
    RebuildDerivationError,
    RebuildLeaseError,
    RebuildRefusedError,
    RebuildStorageError,
    RebuildTerminalError,
    RebuildValidationError,
)
from manicule.ingest.capacity import CapacityRefusedError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

_HINTS: dict[type[Exception], str] = {
    ConfigError: "Check the setting this names, then run `manicule doctor`.",
    # Covers two shapes, and naming only the first sent readers hunting for a second setting
    # that is not there. `policy_problems` reports settings that are individually valid and
    # jointly wrong — those do list every one. But `require_sharing_enabled`, and a connector
    # configured `enabled = false`, raise this too, and there the whole cause is the single
    # setting already named. The hint has to be true of both, because it is printed under both.
    PolicyError: (
        "Configuration forbids this. Either the setting named above disallows it, or two "
        "settings that are each valid disagree — where it is the second, the message lists "
        "every one of them and they are fixed together."
    ),
    UnknownComponentError: (
        "Nothing installed provides that component. Install the distribution that does, or "
        "run `manicule plugin list` to see what is available."
    ),
    # True of every entity this error covers, which is not only rows in this workspace: the
    # same type is raised for a path that does not exist, where "run the matching `list`
    # command to see what this workspace holds" named an action that does not apply and an
    # object the caller was not asking about.
    UnknownEntityError: (
        "Check the name or path in the message above. The matching `list` command — "
        "`manicule document list`, `connector list`, `workspace list` — shows what exists."
    ),
    # The opposite remedy to UnknownEntityError's, which is why it is a type of its own: the
    # thing is there and the handle is not one. Every candidate is already named in the
    # message, so this says what to do with them rather than repeating them — for both of the
    # lookups that raise it, because the hint is printed under both.
    AmbiguousHandleError: (
        "That handle is display data, not identity. Re-request with an identity from the "
        "candidates listed above: a document's `source` and `source_id` or its document id, or "
        "a member's user id."
    ),
    FingerprintMismatchError: (
        "The index was built by a different chunker or embedder. Re-index, or point at the "
        "data directory that matches this configuration."
    ),
    CrossWorkspaceError: (
        "Something returned data belonging to another workspace and it was refused. This is a "
        "defect, not a configuration problem — report it with the message above."
    ),
    UnreadableDocumentError: (
        "Something returned a document this caller may not read and it was refused. This is a "
        "defect, not a configuration problem — report it with the message above."
    ),
    CapacityRefusedError: (
        "Free durable ingest capacity or raise the configured limit, then retry."
    ),
    AcquisitionLeaseHeldError: (
        "A sync of this connector is running, or one that failed is still within its lease. "
        "Check `connector list`, then retry once it has finished or the lease has expired; "
        "the retry resumes from the last committed prefix."
    ),
    StorageBusyError: (
        "Another writer holds durable storage. Retry the same operation — durable work "
        "resumes from its last committed prefix, and a read that was refused the writer slot "
        "changed nothing."
    ),
    RateLimitedError: (
        "Wait the number of seconds the message names, then retry — an HTTP response also "
        "carries the same figure as its 'Retry-After' header. Raise security.rate_limit in "
        "configuration if this caller legitimately needs a higher ceiling."
    ),
    RebuildRefusedError: (
        "Inspect `rebuild plan` for aggregate missing-input and capacity estimates, then retry."
    ),
    RebuildStorageError: (
        "Inspect `rebuild status`; then check storage health and run the derived-generation "
        "cleanup plan before retrying."
    ),
    RebuildDerivationError: (
        "Inspect `rebuild status`; correct the parser or derivation configuration, clean the "
        "failed derived generation, then retry."
    ),
    RebuildLeaseError: (
        "Another worker owns or superseded this generation. Inspect `rebuild status` before "
        "retrying."
    ),
    RebuildValidationError: (
        "Inspect `rebuild status`; clean the failed derived generation before retrying with a "
        "corrected target."
    ),
    RebuildTerminalError: (
        "Inspect `rebuild status`, then run the derived-generation cleanup plan before planning "
        "and executing the rebuild again."
    ),
}
"""What to do about each kind of failure, in the words of whoever has to do it.

Keyed by exact type rather than by ``isinstance``, so a subclass added later gets a hint
written for it rather than inheriting one written for its parent.
"""


def error_info(exc: Exception) -> ErrorInfo:
    """Describe a failure in the shape the contract promises."""
    if isinstance(exc, RebuildStorageError) and exc.diagnostic is not None:
        return ErrorInfo(
            type=type(exc).__name__, message=str(exc), hint=exc.diagnostic.operator_hint
        )
    return ErrorInfo(
        type=type(exc).__name__,
        message=str(exc),
        hint=_HINTS.get(type(exc), ""),
    )


async def run_op(op: str, workspace: str, call: Callable[[], Awaitable[Payload]]) -> Envelope:
    """Run one operation and wrap the outcome.

    Args:
        op: The operation's name. The same string on both surfaces, so a log line, a shell
            pipeline and a tool call all name it identically.
        workspace: The tenant it ran in. On the envelope whether it succeeded or not.
        call: A zero-argument coroutine function. A thunk rather than a coroutine, so nothing
            is started until this function is ready to catch what it raises.

    Returns:
        A success envelope carrying the payload, or a failure envelope carrying the error.

    Raises:
        Exception: Anything that is not a :class:`~manicule.core.errors.ManiculeError`, a
            :class:`ValueError` or an :class:`OSError`. Those three are outcomes a caller can
            act on; the rest are defects, and a defect reported as a tidy result is a defect
            nobody fixes.
    """
    try:
        payload = await call()
    except (ManiculeError, ValueError, OSError) as exc:
        return failed(op, workspace, error_info(exc))
    reported = (
        _unfinished_move(payload)
        or _self_reported_failure(op, payload)
        or _unsuccessful_reconciliation(payload)
    )
    if reported is None:
        return succeeded(op, workspace, payload)
    # Retained for the payloads that carry work already done — counters an ingest committed,
    # a file authoring left on disk, the counts of a reconciliation that recorded a proposal.
    # Every other failing payload describes something that did not happen, and attaching it
    # would offer a partial result there is no partial result of.
    retained = (
        payload
        if isinstance(payload, IngestReport | DocumentCreated | DocumentMoved | ConnectorReconciled)
        else None
    )
    return failed(op, workspace, reported, payload=retained)


def _unfinished_move(payload: Payload) -> ErrorInfo | None:
    """A move that wrote its destination and could not remove the original, or ``None``.

    Reported as a failure with the payload retained, for ``document_create``'s reason: the
    destination path is on it, and the corpus now holds the document twice.
    """
    if not isinstance(payload, DocumentMoved) or payload.removed is not None:
        return None
    return ErrorInfo(
        type="DocumentNotRemovedError",
        message=payload.detail or f"{payload.moved.path} was written; the original was not removed",
        hint="The document is in both collections. Remove the original with document_remove.",
    )


def _self_reported_failure(op: str, payload: Payload) -> ErrorInfo | None:
    """The failure a *successful-looking* payload is admitting to, or ``None``.

    Five operations can return normally and still describe something that did not work, and
    each of them has to reach a caller as ``ok: false`` rather than as a success whose counters
    happen to say otherwise. An assistant reading ``ok`` first would otherwise be told an ingest
    completed when its watermark did not advance, or that a document was authored when the file
    is on disk and out of the index.

    Separate from :func:`run_op` because the two ask different questions — "what happened" and
    "is what happened a failure" — and because keeping them together made a single function with
    one branch per operation, which is the shape that acquires a sixth branch nobody reads.
    """
    # A move's destination is an authored write, and reports the same way when it is not
    # indexed: the file is there, the original is removed, and the path is on the payload.
    created = payload.moved if isinstance(payload, DocumentMoved) else payload
    if isinstance(created, DocumentCreated) and not created.indexed:
        # The file was written and the index did not take it. Reported as a failure **with the
        # payload retained**, because the path on it is the only way back to content the caller
        # has already handed over — and removing the file to make the envelope tidy would
        # destroy the record in order to keep the derived index consistent with it, which is
        # the wrong direction. A later sync indexes what is on disk.
        return ErrorInfo(
            type="DocumentNotIndexedError",
            message=(
                f"{created.path} was written and could not be indexed"
                + (f": {created.detail}" if created.detail else "")
            ),
            hint=(
                "The file is on disk and is the record; it was not removed. Fix what the "
                "message names and run the connector sync, or index the path again — the "
                "document keeps the id reported here."
            ),
        )
    if isinstance(payload, IngestReport) and payload.retry_required:
        return payload.incomplete_reason or ErrorInfo(
            type="IncompleteIngestError",
            message="the ingest run did not complete",
            hint="Run the same ingest operation again; its watermark was not advanced.",
        )
    if (
        isinstance(payload, SnapshotStatusReport)
        and payload.verification_performed
        and payload.lifecycle.outcome == "failed"
    ):
        return ErrorInfo(
            type="SnapshotVerificationError",
            message="the durable source snapshot failed manifest verification",
            hint="Reacquire the source snapshot before rebuilding derived generations.",
        )
    if (
        isinstance(payload, ReembedRunReport)
        and op in {"reembed_start", "reembed_resume"}
        and payload.lifecycle.outcome in {"failed", "canceled", "refused"}
    ):
        return ErrorInfo(
            type="ReembedLifecycleError",
            message="the durable re-embedding operation did not complete successfully",
            hint="Inspect `reembed status` before retrying or starting another run.",
        )
    if (
        isinstance(payload, RebuildRunReport)
        and op == "rebuild_run"
        and payload.lifecycle.outcome in {"failed", "canceled"}
    ):
        return error_info(RebuildTerminalError())
    return None


def _unsuccessful_reconciliation(payload: Payload) -> ErrorInfo | None:
    """The failure a reconciliation that did not conclude is admitting to, or ``None``.

    Kept apart from :func:`_self_reported_failure` because it is one payload type with four
    outcomes, which is a table rather than another branch.

    Built from the payload's own fields so that the message, like the payload, holds counts and
    a class name and nothing a source said: the text of a source client's error can carry the URL
    it was asking for, and the envelope is returned over every surface.
    """
    if not isinstance(payload, ConnectorReconciled):
        return None
    if payload.outcome not in UNSUCCESSFUL_RECONCILIATIONS:
        return None
    name = payload.connector
    match payload.outcome:
        case "proposed":
            return ErrorInfo(
                type=payload.error_type,
                message=(
                    f"reconciling {name!r} would soft-delete {payload.missing} of "
                    f"{payload.live} live document(s), above the deletion ceiling. The proposal "
                    f"is recorded and nothing was deleted."
                ),
                hint=(
                    f"Check the source first. `manicule connector reconcile {name} --confirm` "
                    f"deletes exactly the reviewed documents (softly: restorable within the "
                    f"grace period); `--discard` keeps them and restarts the interval."
                ),
            )
        case "blocked":
            return ErrorInfo(
                type=payload.error_type,
                message=f"reconciling {name!r} did not start: a backup holds the data directory",
                hint="Retry once the backup has finished. Nothing was enumerated or deleted.",
            )
        case "none_pending":
            return ErrorInfo(
                type=payload.error_type,
                message=f"no deletion proposal is waiting for connector {name!r}",
                hint=(
                    "A proposal exists only after a pass is refused by the deletion ceiling. "
                    "`manicule connector list` shows whether one is waiting. Confirming is "
                    "possible only under the scope the connector is configured with now; if its "
                    f"configuration changed since, `manicule connector reconcile {name} "
                    f"--discard` clears the proposal and `manicule connector reconcile {name}` "
                    "runs a fresh pass."
                ),
            )
        case _:
            return ErrorInfo(
                type=payload.error_type,
                message=(
                    f"the source of {name!r} could not be enumerated completely "
                    f"({payload.error_type}), so nothing was deleted"
                ),
                hint=(
                    f"Fix what the error type names and run `manicule connector reconcile "
                    f"{name}` again. A partial inventory is never applied."
                ),
            )


READ_ONLY_OPS: frozenset[str] = frozenset(
    {
        # Retrieval. Both of these *do* write one row — `query_logs`, through
        # `_record_query` — and that is the single deliberate exception to the classification
        # rather than an oversight. The write is observability, it is wrapped so that losing
        # the SQLite writer cannot fail the query, and `docs/ingest.md` 8.6 says so: a read
        # made conditional on a write is the failure that code exists to avoid, and refusing
        # a search because an index is being rebuilt would be the same failure one level up.
        "ask",
        "research",
        "search",
        # Reads of what is stored.
        "authoring_admission",
        "document_authoring_status",
        "document_list",
        "document_get",
        "document_resolve",
        "index_status",
        "reembed_status",
        "rebuild_plan",
        "rebuild_status",
        "stats",
        "collection_list",
        "collection_rule_show",
        "collection_documents",
        "collection_counts",
        "collection_orphans",
        "connector_list",
        "snapshot_status",
        "snapshot_verify",
        "workspace_list",
        "auth_list_keys",
        "auth_users",
        "auth_alerts",
        "readers_list",
        # Reads of configuration and of what is installed. These touch no data directory at
        # all; they are named rather than left to the default because the default is "writer",
        # and a command that takes an exclusive lock to print a setting would be absurd.
        "config_get",
        "plugin_list",
        # The diagnostic, and it is the one this classification most has to get right: a lock
        # that stops `doctor` running during the operation somebody wants diagnosed is worse
        # than no lock. It reads; `--fix` writes grammars and vocabularies into the *cache*
        # directory rather than the data directory, so even that stays on this side.
        "doctor",
        # The second diagnostic, on the same rule and for a sharper version of the same reason:
        # reporting vector-checksum coverage — including the setting that recomputes every
        # digest — reads rows and writes nothing, and it is what somebody runs *because* they
        # suspect a directory. Requiring the writer's exclusion would make it unavailable
        # exactly when a running sync is the thing they suspect. Backfilling those checksums is
        # the other invocation of the same operation and does take the lock; `Command.writes` is
        # where that split lives, on the same terms as `collection_orphans --confirm`.
        "vector_checksum",
        # Setting the machine up, on the same rule `doctor --fix` is here for: it writes the
        # configuration file and pre-seeds the cache, and touches no data directory at all.
        # Classifying it as a writer was harmless while a writer meant "takes a lock nobody
        # else wants". It stopped being harmless when write commands started going to a
        # server, because `init` is what somebody runs *before* there is anything to serve —
        # requiring one first is a cycle, and sending it to one would be a running process
        # rewriting configuration it had already read.
        "init",
        # Capturing a Confluence session. It used to write one to the macOS Keychain, which
        # was not the data directory either; now it hands the session to the server over the
        # control socket and writes nothing anywhere. What it still needs is a server to hand
        # it to, and `manicule connector login` for a Confluence source refuses on its own when
        # there is not one — which is a different requirement from this lock and is stated where
        # it applies.
        "connector_login",
        # Minting a Gmail refresh token. It writes a file the operator names (or a pipe) and
        # nothing in the data directory, and it needs no server: the token is handed to a person
        # to put in their secret store, not to a running process. Requiring a server first
        # would refuse the command on exactly the machine it exists for — the one with a browser
        # — when the server is somewhere else.
        "connector_login_gmail",
        # Minting an Outlook refresh token: the same reasoning, word for word. It writes a file
        # the operator names (or a pipe), touches nothing in the data directory and needs no
        # server.
        "connector_login_outlook",
        # Installing the browser extension's messaging host. It writes two files — a shim and
        # a manifest per browser — and neither is corpus state: the shim lands in a directory
        # of its own beneath the data directory and the manifests land in the browsers'. There
        # is no index to corrupt and nothing a concurrent sync could be reading, so taking the
        # writer's exclusion would mean an operator could not set up their extension while a
        # sync was running, which is exactly when they are most likely to discover they need to.
        "browser_auth_install",
        # Copies *out*. Both read the data directory and write somewhere else, so neither
        # needs the writer's exclusion — and making them writers would mean no backup could be
        # taken while a server was up, which is when somebody most wants one. The cost is
        # named in `docs/ingest.md` 8.6: a copy taken during active indexing is a copy of a
        # moving directory, which was true before this lock existed and is not fixed by it.
        "backup",
        "export",
    }
)
"""Operations that do not take the data directory's writer lock.

**The default is the other one.** :func:`writes` answers "yes" for any operation not named
here, so an operation added tomorrow and forgotten today is one that takes the lock — refused
while another writer runs, which is the safe direction to be wrong in. The unsafe direction is
a new command that quietly indexes beside a running sweep, and no list anybody maintains by
hand would reliably catch it.

Forgetting is nonetheless caught rather than merely survived:
``tests/app/test_process_exclusion.py`` enumerates every operation the command line can emit
and fails if one is in neither set, so the decision has to be made rather than defaulted into.
"""


def writes(op: str) -> bool:
    """Whether ``op`` needs the exclusive lock on its data directory.

    Args:
        op: The operation's name, as it appears on the envelope.

    Returns:
        ``True`` unless the operation is named in :data:`READ_ONLY_OPS`.
    """
    return op not in READ_ONLY_OPS


__all__ = ["READ_ONLY_OPS", "error_info", "run_op", "writes"]
