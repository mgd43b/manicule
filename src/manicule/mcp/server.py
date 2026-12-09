"""The MCP server, with thin tool adapters over the application service.

FastMCP derives every tool's schema from the function's type hints and its description from
the docstring, so what an assistant sees is what the signature says. There is no protocol
plumbing here to keep in step with the specification, and no second description of an
operation to drift from the first.

**Every tool returns the same envelope the command line prints under ``--json``.** Same
builder, same payload models, same error mapping — see :mod:`manicule.app.dispatch`. A
consumer that can read one surface can read the other, and
``tests/app/test_surface_parity.py`` fails if that stops being true.

**Failures are results, not exceptions.** A tool that raised would give an assistant a
transport-level error with no shape to it. ``ok: false`` with a type, a message and a hint is
something it can act on — retry, ask the operator, or say plainly what went wrong. Defects
still propagate: a bug is not a result.

**The default transport is stdio, which binds nothing.** There is no address to get wrong on
the path everybody uses. The HTTP transport exists, goes through
:func:`~manicule.app.bind.resolve_bind` like every other server, and refuses a non-loopback
bind that was not asked for three separate times.

**Every tool says what it does to the installation**, in the four hints ``tools/list``
carries — see :func:`hints`. They are a description, never a permission: a client decides what
it will call, and nothing here consults them.

**Over a socket, the mutating tools are not registered at all — with one named exception.**
Over stdio they are unreachable from a network by construction — stdin and stdout are a pipe —
and moving MCP onto a socket destroys that property unless something replaces it. What replaces
it is ``read_only=True``: :func:`build_server` consults the very hints above and never calls
``@mcp.tool`` for a tool whose ``readOnlyHint`` is not true and whose name is not in
:data:`NETWORK_AUTHORING`, so every other write tool is absent from ``tools/list``, absent from
``tools/call``, and absent from the process's dispatch table for that server object. That is
the same kind of guarantee ``tests/api/test_routes.py`` keeps for the HTTP surface, made the
same way: **structurally, not by a check a caller could be granted an exception to.**

The classification is read from the registrations and from nowhere else, so a tool added
tomorrow is excluded until somebody writes down what it does — the safe direction, and the same
mechanism ``tests/mcp/test_annotations.py`` already holds the hints to. The exception is one
frozenset, asserted as a set operation, rather than a flag any registration can set for itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal

from fastmcp import FastMCP
from mcp.types import ToolAnnotations

from manicule.app.dispatch import run_op
from manicule.config.settings import Role
from manicule.core.organization import CollectionRule
from manicule.core.version import CORE_VERSION
from manicule.mcp.request_logging import RequestLoggingMiddleware

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from manicule.app.results import Payload
    from manicule.app.service import ApplicationService

SERVER_NAME = "manicule"

INSTRUCTIONS = """\
Search and question-answering over a self-hosted document index.

Every tool returns the same envelope: `ok`, `op`, `workspace`, and then `data` or `error`.
Read `ok` first. Everything is scoped to one workspace and nothing crosses between them, with
one exception an administrator asks for by name: `search(workspaces=[...])` searches several
workspaces and merges them into one ranking, and every hit names the workspace it came from.

`search` ranks passages and asks no model anything; `ask` answers in prose with citations.
Every citation resolves to a real location in a real document, and one that could not be
verified is deleted rather than shown — so an answer with no citations means nothing could be
verified, not that nothing was found.

Prefer `search` when passages are the useful output, when checking whether the corpus supports
a claim, or before spending a model call. Use `ask` only when synthesis is useful. Omit
`profile` to use the installation's configured profile. In the shipped definitions, `fast`
retrieves fewer passages and never reranks; `balanced` retrieves a larger set; `precise`
searches widest and costs most. The latter two ask for reranking, which happens only when the
installation names a reranker, and without one no profile can report `high` confidence. Changing
profile or installation configuration changes the pipeline identity, so do not compare its
confidence number with one from another pipeline as though they were the same measurement.

## Scope every question to a collection, and resolve the collection first

1. `collection_list` — find the collection by name. Keep both fields it reports: `id` is
   stable and is what `collection_counts` takes; `name` is what `search` and `ask` take as a
   scope.
2. `collection_counts(collection_id)` — the current document and chunk totals. They are
   counted from membership when you ask, which is why they are a separate call and why no row
   in `collection_list` carries a total: a remembered total reports the day it was written.
3. `search(query, collections=[name], limit=5)` — name the scope on **every** call. Nothing is
   remembered between calls. `data.collections` repeats the scope the search actually ran
   under; read it rather than assuming the argument arrived.

**A scope that fails is a refusal, not permission to widen.** A name this workspace does not
have comes back `ok: false` with `UnknownEntityError`, and no search runs — deliberately, since
a restriction that silently vanished would return the whole workspace, ranked and plausible.
Correct the name or say you cannot answer. Do not retry the same query without `collections`.

**Retrieving nothing is not proof that there is nothing.** `search` returns the top `limit`
passages of one ranking, so an empty or weak result means the top of that ranking held nothing,
not that the corpus does not. Say "this search did not establish support in <collection>", never
"there is no such thing"; `collection_counts` is what tells you how much you did not look at.

## Read retrieval's result before using its text

`confidence` and `confidence_band` describe how strongly the retrieved passages support the
query. They are not probabilities that an answer is correct. Treat `none` and `low` as
insufficient support even when plausible-looking hits were returned; `medium` and `high` still
require reading the passages. `confidence_reason` explains the judgment to a person — do not
parse its wording into a state.

For `search`, first verify `data.collections`, then read `data.confidence_band` and
`data.truncated`. `truncated: true` means ranked candidates were dropped to fit the context
budget, so the result is partial. For `ask`, distinguish the machine-readable states:
`corpus_consulted: false` means retrieval did not run; `ungrounded: true` means passages were
found but no citation survived verification; `context_truncated: true` means the answer saw a
partial context; and `dropped` counts citations removed because they did not verify.

When support is `none` or `low`, check the echoed scope and collection counts, then try a more
specific or meaningfully different query under the same scope. If the missing evidence matters,
one retry with `precise` is reasonable; do not loop through profiles. When a result is truncated,
narrow the question or scope, or use `precise` if its cost is acceptable. Never remove a scope
as a recovery step. If `ok` is false, follow `error.hint` when present instead of changing the
query blindly.

**Keep retrieval small.** Three searches at `limit=4` or `5` answers most questions. Add a
fourth only to close a gap you can name. Paraphrase what you cite and keep its title, URI and
heading path — copying long passages forward spends context on text you have already read.
"""

READ_ONLY_NOTICE = """\

## This server is read-only, apart from authoring

It is being served over a socket, so it offers the tools that read, plus the three that author:
`document_create`, `document_remove` and `document_move`.
Indexing a directory, deleting, syncing a source, writing configuration and enabling a plugin
are **not** absent by accident and are not behind a permission you can be granted: they are not
registered on this server at all.

They are here because they are bounded where those are not: one document, in this
installation's authoring collections, beneath one configured directory, at a path you do not
choose. Everything their descriptions say applies unchanged here.

The rest are reachable where a person is present — `manicule <command>` at a terminal, or an
MCP client that launches `manicule serve` over stdio. If a task needs one, say which command it
needs and stop; there is nothing here to retry.
"""
"""What the read-only server tells a client about the tools it will not find.

Appended to :data:`INSTRUCTIONS` rather than replacing it, because everything the full surface
says about scoping a question and reading `ok` is true of this one too.

It exists so that "I cannot do that" is a sentence the assistant can say **before** calling
something that is not there. A client that discovers the absence from an unknown-tool error has
already spent a turn on it, and the obvious recovery from an unknown tool is to try another name.
"""


def hints(*, reads: bool, removes: bool, repeatable: bool, reaches_out: bool) -> ToolAnnotations:
    """The four hints ``tools/list`` carries for one tool, from four questions about it.

    The questions are asked in English so that they can be answered from the tool's behavior
    rather than from its name, and translated here — once — into the specification's own
    vocabulary. Every argument is required and none has a default: a tool added tomorrow has to
    answer all four, and a default is how the wrong answer gets given by nobody.

    **These are hints. They are not authorization.** The specification says so and this server
    behaves accordingly: nothing reads them back, no tool is gated on them, and a client that
    ignores them reaches exactly what it reached before. What they buy is an operator being
    able to approve `search` without also approving `document_delete` — see
    ``docs/surfaces.md`` §4.1.

    Args:
        reads: The call leaves the index, the configuration and the installation as it found
            them. Retrieval's one append to ``query_logs`` is the exception the whole project
            already makes for it (:data:`~manicule.app.dispatch.READ_ONLY_OPS`): it records
            that a read happened rather than changing what any read reports.
        removes: The call can remove or overwrite something it does not carry enough
            information to put back. ``collection_remove`` is *not* one — it names the
            documents, so ``collection_add`` with the same ones restores it — while
            ``collection_update`` is, because the description it overwrites is not in the call.
        repeatable: Calling it again with the same arguments changes nothing further.
        reaches_out: It can reach something outside this installation — a remote system, or a
            part of this machine manicule does not own.

    Returns:
        The annotations, ready to hand to ``@mcp.tool``.
    """
    return ToolAnnotations(
        read_only_hint=reads,
        destructive_hint=removes,
        idempotent_hint=repeatable,
        open_world_hint=reaches_out,
    )


READS = hints(reads=True, removes=False, repeatable=True, reaches_out=False)
"""A tool that reads this installation and reaches nothing beyond it.

Named because twelve tools are exactly this and repeating the four arguments twelve times
would invite one of them to be edited alone. It is a *value*, not a list of tool names: which
tools carry it is written at the registrations and nowhere else, so there is no second table to
fall out of step with them.
"""

TOOL_NAMES: tuple[str, ...] = (
    "ask",
    "research",
    "search",
    "index_path",
    "document_create",
    "document_remove",
    "document_move",
    "document_authoring_status",
    "authoring_admission",
    "document_list",
    "document_get",
    "document_resolve",
    "document_delete",
    "document_reindex",
    "index_status",
    "reembed_status",
    "lifecycle_reset_derived",
    "lifecycle_cleanup_generations",
    "lifecycle_release_history",
    "lifecycle_delete_snapshot",
    "vector_checksum",
    "vector_index_build",
    "stats",
    "doctor",
    "connector_list",
    "snapshot_status",
    "snapshot_verify",
    "rebuild_plan",
    "rebuild_status",
    "connector_sync",
    "connector_reconcile",
    "connector_reconcile_resolve",
    "config_get",
    "config_set",
    "workspace_list",
    "workspace_switch",
    "plugin_list",
    "plugin_add",
    "plugin_remove",
    "collection_create",
    "collection_list",
    "collection_rename",
    "collection_update",
    "collection_rule_show",
    "collection_rule_set",
    "collection_rule_clear",
    "collection_delete",
    "collection_add",
    "collection_remove",
    "collection_documents",
    "collection_counts",
)
"""The tool surface, named once.

Here as data as well as decorators so that "the server offers exactly these" is a test rather
than a count somebody keeps in their head.

**It is the whole surface, not the network one.** There is deliberately no second tuple naming
the tools a socket may carry: that set is *derived* from each registration's ``readOnlyHint`` by
:class:`_Registrar`, so there is nothing to keep in step and nothing to fall out of step with.
"""


NETWORK_AUTHORING: frozenset[str] = frozenset(
    {
        "document_create",
        "document_remove",
        "document_move",
    }
)
"""The tools a socket carries **in addition to** every tool that reports itself read-only.

Three names — authoring's write, its inverse, and the two composed — and the set operation is
the point: the network surface is
``{tool for tool in TOOL_NAMES if reads} | NETWORK_AUTHORING`` and nothing else, so a mutating
tool added tomorrow is absent unless somebody puts it here on purpose.
``tests/api/test_routes.py`` asserts exactly that equality, which is what stops a second write
tool drifting onto a socket behind this one.

**Why authoring is here and its neighbors are not.** The tools this surface excludes are
excluded for the authority they carry rather than for being writes: ``index_path`` walks any
directory this process can read, ``config_set`` rewrites the configuration the server is
running from, ``plugin_add`` enables code with this process's full authority. Authoring writes
**one document, to one workspace, in one configured collection, beneath one connector's root,
at a path the caller never supplies** — bounded authority rather than unbounded, and bounded by
configuration an operator set rather than by an argument a caller sends.

**Removing and moving are held to the same bound, which is why they are here and
``document_delete`` is not.** ``document_remove`` and ``document_move`` are addressed by an
authoring collection and a slug, exactly as ``document_create`` is, so they reach only what
authoring could have written. ``document_delete`` takes any document's id — a mailbox's, a
Confluence space's — and on a socket it would be the ability to empty the index.

**And why a socket may carry it at all.** The gate is one layer up:
:func:`~manicule.app.bind.resolve_bind` refuses a non-loopback bind unless an operator named a
host and passed an explicit opt-in. Nobody acquires a network surface by accident, so a scoped
write on it sits behind a door that is already locked — and the deployment this exists for is
manicule serving a corpus from elsewhere with no manicule process on the laptop at all, which a
read-only network surface would make pointless.

**``--no-authentication`` unlocks that door, and this set does not change when it does.** An
operator who passes it has asserted that the network in front of this process is one they own —
a private LAN, or a cluster behind an ingress that authenticates for us — and the capability the
socket exists to serve is authoring: assistants writing memories into a corpus from machines
that run no manicule of their own. A read-only surface there would make the deployment pointless,
which is the same sentence this docstring already used about a read-only network surface. What
carries the weight instead is that the flag is argv, said out loud at startup naming the corpus,
and reported by ``manicule doctor`` as a finding for as long as it holds. The risk is accepted
rather than mitigated, and :mod:`manicule.app.bind` says so in those words.

The property that must not be lost is that the absence of every *other* write tool stays
**mechanical rather than reasoned**. It does: :class:`_Registrar` still admits a tool only when
its ``readOnlyHint`` is true or its name is in the set it was given, so there is no handler
behind any other write tool's name on a socket — an absence, not a refusal.
"""


async def require_network_member(service: ApplicationService) -> None:
    """Refuse a socket caller who is not an authenticated member. A no-op over stdio.

    :data:`NETWORK_AUTHORING` decides which tools a socket *carries*; this decides who may call
    the one that writes. They are separate questions and were briefly answered as one, which is
    how a viewer came to be able to author: the mount's guard asks for
    :attr:`~manicule.api.security.Role.VIEWER`, because it carries the read surface, and
    ``POST /api/v1/documents`` asks for a member — so admitting one write tool to that mount
    without a floor of its own gave a read-only key an authority the HTTP route denies it.

    **Stdio is exempt, and that is the transport rather than an exception.** There is no request,
    no principal and no key: stdin and stdout are a pipe between one client and one process, and
    the client already runs as whoever started it. :func:`get_http_request` raising is precisely
    the signal "this call did not arrive over HTTP", so the exemption is read off the transport
    rather than passed in by a caller who could pass it wrongly.

    **A socket with no principal at all is refused**, which is the case that matters most. The
    ``--mcp-only`` transport hands the server to FastMCP's own HTTP app, so none of
    :func:`manicule.api.app.build_app`'s middleware runs and nothing has identified the caller.
    Resolving here rather than trusting ``request.state`` is what makes that a refusal instead of
    an unauthenticated write: an absent principal resolves to an unauthenticated one, and
    :func:`~manicule.api.security.require` refuses it wherever authentication is configured.

    Raises:
        UnauthenticatedError: Authentication is configured and no usable key was presented.
        ForbiddenError: A valid key without member authority.
    """
    await _require_network_floor(service, Role.MEMBER)


async def require_network_admin(service: ApplicationService) -> None:
    """Refuse a socket caller who is not an administrator. A no-op over stdio.

    The floor ``search`` asks for when it is asked to span workspaces — the one read on this
    surface that reaches past the workspace it serves (``docs/retrieval.md`` §3.2). The mount's
    guard admits a viewer, because it carries the read surface, and ``GET /api/v1/search`` asks
    for an admin when it is given other workspaces; a tool that asked for less would be a way
    round that route. The service refuses a non-administrator too, and that is the rule: this
    is the same refusal arriving as the surface's own ``ForbiddenError``, whatever identity the
    service has been told it is acting for.

    Stdio is exempt for the reason :func:`require_network_member` gives: the caller there is the
    operator at this machine, who already holds every authority the process has.

    Raises:
        UnauthenticatedError: Authentication is configured and no usable key was presented.
        ForbiddenError: A valid key without admin authority.
    """
    await _require_network_floor(service, Role.ADMIN)


async def _require_network_floor(service: ApplicationService, floor: Role) -> None:
    """Hold a socket caller to ``floor``, resolving them when nothing upstream did."""
    from fastmcp.server.dependencies import get_http_request  # noqa: PLC0415 - HTTP only

    from manicule.api.proxy import ProxyPolicy  # noqa: PLC0415 - keeps FastAPI off stdio
    from manicule.api.security import require, resolve  # noqa: PLC0415

    try:
        request = get_http_request()
    except RuntimeError:
        # No HTTP request in context: this arrived over stdio, where the pipe is the boundary.
        return
    principal = getattr(request.state, "principal", None)
    if principal is None:
        principal = await resolve(service, ProxyPolicy.of(service.settings), request)
    require(principal, floor)


type Tool = Callable[..., Awaitable[dict[str, Any]]]
"""What every tool in this module is: a coroutine function returning an envelope as JSON.

Named because the registrar's decorator takes one and hands one back, and the signature written
out twice does not fit a line and does not read when it does.
"""


@dataclass(frozen=True, slots=True)
class Surface:
    """One built server, and the names of the tools it actually carries.

    The two together because a caller almost always wants both and there is no way to ask a
    ``FastMCP`` for the second without awaiting: ``list_tools`` is a coroutine, and the two
    callers that need the count — the startup banner and the mount — are ordinary synchronous
    assembly. A count kept as a constant beside :data:`TOOL_NAMES` would be a second statement
    of something already decided at the registrations, which is what
    :class:`_Registrar` exists to avoid.
    """

    server: FastMCP
    tools: tuple[str, ...]
    """Sorted, so two surfaces compare as sets do and a diff of them reads."""


class _Registrar:
    """Registers one tool at a time, and knows which ones a socket may carry.

    Every tool goes through :meth:`tool` instead of ``@mcp.tool`` directly, for two reasons that
    are each sufficient on their own.

    **It is where the read-only surface is decided.** ``readOnlyHint`` is already written at
    every registration and already checked against behavior by ``tests/mcp/test_annotations.py``,
    so a network surface built from it inherits that scrutiny rather than needing its own. A
    second list of "tools a socket may carry" would be a second answer to a question already
    answered, and the two would agree until they did not.

    **It is where "named twice" is checked.** :attr:`named` is every tool the module registered,
    whether or not this surface carries it, so the comparison against :data:`TOOL_NAMES` is
    exactly as strong on the read-only server as on the full one — a tool omitted from the tuple
    fails on both, rather than passing on whichever surface happened to drop it.
    """

    def __init__(self, mcp: FastMCP, *, read_only: bool) -> None:
        self._mcp = mcp
        self._read_only = read_only
        self.named: dict[str, ToolAnnotations] = {}
        """Every tool this module registered, and what each says it does."""

        self.carried: set[str] = set()
        """The ones this surface actually offers. Equal to :attr:`named` unless read-only."""

    def tool(self, annotations: ToolAnnotations) -> Callable[[Tool], Tool]:
        """Register one tool, unless this surface reads only and that one is not admitted.

        The function is handed straight back either way, exactly as ``@mcp.tool`` does, so the
        wiring check at the end of :func:`build_server` reads ``__name__`` off the same object on
        both surfaces.

        ``annotations.read_only_hint is True`` rather than a truth test, and rather than
        ``not annotations.destructive_hint``: the field is ``bool | None``, and a tool that left
        it unanswered must be excluded rather than admitted by a falsy comparison going the
        convenient way. :func:`hints` makes all four required, so this cannot fire today; it is
        the direction the code fails in if that ever stops being true.

        :data:`NETWORK_AUTHORING` is the one way past that test, and it is a membership check
        against a named set rather than a flag on a registration. A tool that carried its own
        "but I am allowed on a socket" argument would put the decision at every call site;
        here the whole of it is one frozenset a reader can hold in their head and a test can
        assert as a set operation.
        """

        def register(function: Tool) -> Tool:
            self.named[function.__name__] = annotations
            admitted = annotations.read_only_hint is True or function.__name__ in NETWORK_AUTHORING
            if self._read_only and not admitted:
                return function
            self.carried.add(function.__name__)
            return self._mcp.tool(annotations=annotations)(function)

        return register


def _register_collections(
    register: _Registrar,
    service: ApplicationService,
    dispatch: Callable[[str, Callable[[], Awaitable[Payload]]], Awaitable[dict[str, Any]]],
) -> tuple[Any, ...]:
    """Register the collection tools and hand back what was registered.

    Split out of :func:`build_server` because twelve tools pushed one function past the
    point where a reader can hold it, not because collections are a different kind of thing.
    The registered functions are *returned* rather than dropped, so they reach the same
    surface-versus-``TOOL_NAMES`` comparison every other tool is held to — a group registered
    here and forgotten there would be exactly the drift that check exists to catch.

    ``register`` is the :class:`_Registrar` rather than the server, so this group is filtered by
    the same rule as every other tool. Passing the ``FastMCP`` here and the registrar elsewhere
    is precisely how twelve tools would end up on a socket that carries none of the others.

    Note the one operation deliberately absent: there is no tool that deletes documents left
    in no collection. It destroys data, so it stays on the command line with the rest of that
    class -- ``reset-index``, ``backup``, ``import`` -- where a person is present.
    """

    @register.tool(hints(reads=False, removes=False, repeatable=False, reaches_out=False))
    async def collection_create(
        name: str,
        description: str | None = None,
        rule: CollectionRule | None = None,
    ) -> dict[str, Any]:
        """Create a named set of documents.

        A collection groups documents that are already indexed. It never copies them: a
        document in two collections is still one document with one set of embeddings.

        Args:
            name: What to call it. A name already in use is refused rather than merged.
            description: What the collection is for.
            rule: Optional evaluated membership selectors. Omit for a manual collection.
        """
        return await dispatch(
            "collection_create",
            lambda: service.collection_create(name, description=description, rule=rule),
        )

    @register.tool(READS)
    async def collection_list() -> dict[str, Any]:
        """List every collection in this workspace, with the rule each one carries.

        **Start here whenever a question names a collection.** Each row carries both identities
        and they are not interchangeable: `id` is stable and is what `collection_counts` takes,
        `name` is what `search` and `ask` take as a scope.

        No row carries a document or chunk total. That is `collection_counts`, computed when
        you ask it, because a total remembered here would report the day it was written.
        """
        return await dispatch("collection_list", service.collection_list)

    @register.tool(hints(reads=False, removes=True, repeatable=True, reaches_out=False))
    async def collection_rename(collection_id: str, name: str) -> dict[str, Any]:
        """Rename a collection. Nothing is re-indexed and no membership moves.

        Args:
            collection_id: The collection to rename.
            name: The new name. Another collection already using it is refused.
        """
        return await dispatch(
            "collection_rename", lambda: service.collection_rename(collection_id, name)
        )

    @register.tool(hints(reads=False, removes=True, repeatable=True, reaches_out=False))
    async def collection_update(collection_id: str, description: str) -> dict[str, Any]:
        """Set a collection's description, leaving its membership alone.

        The write is a set, not a merge. ``description`` is required for that reason: as an
        optional argument, calling this tool without one erased the description rather than
        leaving it alone, which is a destructive default nobody would ask for.

        Args:
            collection_id: The collection to describe.
            description: What it is for. An empty string clears it.
        """
        return await dispatch(
            "collection_update",
            lambda: service.collection_update(collection_id, description=description),
        )

    @register.tool(READS)
    async def collection_rule_show(collection_id: str) -> dict[str, Any]:
        """Show the stored rule without evaluating its document membership.

        Args:
            collection_id: The collection to inspect.
        """
        return await dispatch(
            "collection_rule_show", lambda: service.collection_rule_show(collection_id)
        )

    @register.tool(hints(reads=False, removes=True, repeatable=True, reaches_out=False))
    async def collection_rule_set(collection_id: str, rule: CollectionRule) -> dict[str, Any]:
        """Replace the collection's rule; nothing is acquired, chunked, or embedded.

        Args:
            collection_id: The collection whose rule is replaced.
            rule: The complete replacement rule; it must restrict at least one field.
        """
        return await dispatch(
            "collection_rule_set", lambda: service.collection_rule_set(collection_id, rule)
        )

    @register.tool(hints(reads=False, removes=True, repeatable=True, reaches_out=False))
    async def collection_rule_clear(collection_id: str) -> dict[str, Any]:
        """Clear the rule while preserving manually added membership.

        Args:
            collection_id: The collection whose rule is removed.
        """
        return await dispatch(
            "collection_rule_clear", lambda: service.collection_rule_clear(collection_id)
        )

    @register.tool(hints(reads=False, removes=True, repeatable=False, reaches_out=False))
    async def collection_delete(collection_id: str) -> dict[str, Any]:
        """Delete a collection. **The documents in it are untouched.**

        A collection is a grouping, so deleting one removes the grouping and stops there.
        Documents left in no collection can be listed, and removed, from the command line.

        Args:
            collection_id: The collection to delete.
        """
        return await dispatch("collection_delete", lambda: service.collection_delete(collection_id))

    @register.tool(hints(reads=False, removes=False, repeatable=True, reaches_out=False))
    async def collection_add(collection_id: str, document_ids: list[str]) -> dict[str, Any]:
        """Add documents to a collection.

        Membership is metadata. Nothing is re-parsed, re-chunked or re-embedded, and a
        document already in the collection is not added twice.

        Args:
            collection_id: The collection to add to.
            document_ids: Documents to add, as ``document_list`` or a citation reported them.
        """
        return await dispatch(
            "collection_add", lambda: service.collection_add(collection_id, tuple(document_ids))
        )

    @register.tool(hints(reads=False, removes=False, repeatable=True, reaches_out=False))
    async def collection_remove(collection_id: str, document_ids: list[str]) -> dict[str, Any]:
        """Remove documents from a collection. The documents themselves survive.

        Not annotated as removing anything, and that is the annotation being accurate rather
        than generous: the call names the documents, so `collection_add` with the same ones
        puts the membership back. `collection_delete` is the one that cannot be undone from
        its own arguments.

        Args:
            collection_id: The collection to remove from.
            document_ids: Documents to drop from it.
        """
        return await dispatch(
            "collection_remove",
            lambda: service.collection_remove(collection_id, tuple(document_ids)),
        )

    @register.tool(READS)
    async def collection_documents(
        collection_id: str, limit: int = 50, offset: int = 0
    ) -> dict[str, Any]:
        """List a collection's documents, those added by hand and those a rule selects alike.

        **A page, not a census.** `count` is how many this page holds, so paging until a short
        page comes back is the only way to see everything here. For "how many are there", ask
        `collection_counts`, which counts the whole membership in one call.

        Args:
            collection_id: The collection to read.
            limit: Page size.
            offset: How many to skip.
        """
        return await dispatch(
            "collection_documents",
            lambda: service.collection_documents(collection_id, limit=limit, offset=offset),
        )

    @register.tool(READS)
    async def collection_counts(collection_id: str) -> dict[str, Any]:
        """Count a collection's documents and chunks, as they are now.

        **The authoritative answer to how much a collection holds**, and the only one. Both
        numbers are computed from membership on the call, which is why `collection_list`
        reports no total: one remembered there would report the day it was written. A
        rule-driven collection has no stored membership at all, so there is nothing to
        remember even in principle.

        Ask this rather than counting a `collection_documents` page or the hits a `search`
        returned. A page is a page, and a search returns its top `limit` — neither is a total,
        and treating one as a total understates a corpus silently.

        Args:
            collection_id: The collection to count, as `collection_list` reported its `id`.
        """
        return await dispatch("collection_counts", lambda: service.collection_counts(collection_id))

    return (
        collection_create,
        collection_list,
        collection_rename,
        collection_update,
        collection_rule_show,
        collection_rule_set,
        collection_rule_clear,
        collection_delete,
        collection_add,
        collection_remove,
        collection_documents,
        collection_counts,
    )


def build_server(service: ApplicationService, *, read_only: bool = False) -> FastMCP:
    """The server :func:`build_surface` builds, for the callers that want nothing else.

    Most of them: every suite that drives a client, and both transports. Kept as its own name
    because ``build_surface(...).server`` at forty call sites would be noise standing in for a
    fact only two of them need.
    """
    return build_surface(service, read_only=read_only).server


def build_surface(  # noqa: PLR0915 - flat registrations are the auditable authority surface
    service: ApplicationService, *, read_only: bool = False
) -> Surface:
    """Register the tools this surface offers against ``service`` and return it.

    Takes the service rather than building one, so the suites drive the real FastMCP tool
    manager against a fake backend — which is what makes the parity test meaningful. A server
    that constructed its own runtime could only be tested by starting a whole manicule.

    Args:
        read_only: Register only the tools whose ``readOnlyHint`` is true. **This is what every
            socket passes**, and it is a different thing from refusing a mutating call: the
            tools are never registered, so there is no handler behind the name and nothing that
            an authenticated caller, a misconfigured client or a future middleware could reach.
            Off by default, because the default transport is stdio and the full surface is the
            point of running manicule under an assistant at all.

    Raises:
        AssertionError: A tool was registered without being listed in :data:`TOOL_NAMES`, or
            listed without being registered, or the read-only surface carried something that
            does not report itself read-only. All three are startup failures rather than tests,
            because each is a surface nothing describes.
    """
    mcp: FastMCP = FastMCP(
        name=SERVER_NAME,
        version=CORE_VERSION,
        instructions=INSTRUCTIONS + READ_ONLY_NOTICE if read_only else INSTRUCTIONS,
    )
    register = _Registrar(mcp, read_only=read_only)

    async def dispatch(op: str, call: Callable[[], Awaitable[Payload]]) -> dict[str, Any]:
        return (await run_op(op, service.workspace, call)).as_json()

    # --- questions ------------------------------------------------------------------------

    # Not read-only, for two reasons that are each sufficient: with a `conversation_id` it
    # persists this turn, and the model it calls may be a provider on somebody else's machine.
    @register.tool(hints(reads=False, removes=False, repeatable=False, reaches_out=True))
    async def ask(
        question: str,
        *,
        profile: str | None = None,
        limit: int | None = None,
        sources: list[str] | None = None,
        collections: list[str] | None = None,
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        """Answer a question from the indexed corpus, with citations that resolve.

        Use ``search`` instead when passages are the useful output or you need to judge the
        retrieval directly. In this result, confidence describes retrieved evidence, not the
        probability that the answer is correct. Read the machine fields rather than inferring a
        state from prose: ``corpus_consulted=false`` means retrieval did not run;
        ``ungrounded=true`` means passages were found and no citation survived verification;
        ``context_truncated=true`` means ranked passages were dropped to fit the context budget;
        and ``dropped`` counts citations removed because they did not verify. In any of those
        weaker states, do not present the text as corpus-supported without qualifying it.

        Args:
            question: What to answer. A natural-language question, not a keyword query.
            profile: ``fast``, ``balanced`` or ``precise``. Omit to use the configured one.
            limit: How many passages to retrieve before answering.
            sources: Restrict to these source names. Omit to search everything.
            collections: Restrict to these collections, named as ``collection_list`` reports
                them. Several union. A name that is not a collection here refuses the call
                rather than answering over the whole workspace.
            conversation_id: Continue an existing conversation, and persist this turn to it.

        Returns:
            An envelope whose ``data`` carries the answer text, its citations, the retrieval
            confidence and whether the corpus was consulted at all. Confidence describes the
            retrieved evidence, not the probability that the answer is correct. Read the
            machine fields rather than inferring a state from prose: ``corpus_consulted=false``
            means retrieval did not run; ``ungrounded=true`` means passages were found and no
            citation survived verification; ``context_truncated=true`` means ranked passages
            were dropped to fit the context budget; and ``dropped`` counts citations removed
            because they did not verify. In any of those weaker states, do not present the text
            as corpus-supported without qualifying it.
            ``explicit_definition`` is ``true`` when the question asked what a term means and
            the corpus's own definition of it is in ``expansions`` and was in the context; read
            that boolean rather than parsing ``confidence_reason``, and read it *beside*
            ``confidence`` rather than as a larger one — it moves no number.
        """
        return await dispatch(
            "ask",
            lambda: service.ask(
                question,
                profile=profile,
                limit=limit,
                sources=tuple(sources or ()),
                collections=tuple(collections or ()),
                conversation_id=conversation_id,
            ),
        )

    # Not read-only, for the two reasons `ask` is not, plus one that is this tool's own: it
    # reaches a model that may be on somebody else's machine, it persists nothing but it runs
    # several retrievals rather than one. What makes it callable unattended at all is that
    # every one of those is bounded before the run starts — at most `research.max_cycles` times
    # `research.max_sub_questions` retrievals, inside `research.timeout_s`. An unbounded
    # version would belong on the command line only, for the reason `document_reindex_stale`
    # is there: an assistant that can start one has the machine for as long as it likes.
    @register.tool(hints(reads=False, removes=False, repeatable=False, reaches_out=True))
    async def research(
        question: str,
        *,
        profile: str | None = None,
        limit: int | None = None,
        sources: list[str] | None = None,
        collections: list[str] | None = None,
    ) -> dict[str, Any]:
        """Research a question across several searches and report with citations that resolve.

        Slower and more expensive than `ask`: it plans the question into searches, runs them,
        and reads more passages than one answer would. Prefer `ask` for a single fact, and this
        for a question with several parts or one that needs sources compared.

        Args:
            question: The question to research.
            profile: Retrieval profile for each search - fast, balanced or precise.
            limit: Passages each individual search retrieves.
            sources: Restrict to these sources.
            collections: Restrict to these collections, by name.

        Returns:
            The envelope. `data` carries the report, its citations, and `sub_questions` - the
            searches it actually ran, so a caller can see which angles were covered rather than
            inferring them from the prose.
        """
        return await dispatch(
            "research",
            lambda: service.research(
                question,
                profile=profile,
                limit=limit,
                sources=tuple(sources or ()),
                collections=tuple(collections or ()),
            ),
        )

    @register.tool(READS)
    async def search(
        query: str,
        *,
        limit: int = 10,
        profile: str | None = None,
        sources: list[str] | None = None,
        media_types: list[str] | None = None,
        collections: list[str] | None = None,
        workspaces: list[str] | None = None,
    ) -> dict[str, Any]:
        """Rank passages for a query without asking a model anything.

        Cheaper and more predictable than ``ask`` when you want the source material rather
        than prose about it, and the right tool when you intend to read the passages yourself.

        Confidence describes support in the returned passages, not the probability that a
        later answer is correct. ``none`` and ``low`` are insufficient support for an
        unqualified claim even when hits are present; they do not prove that the corpus lacks
        the answer. Read ``data.confidence_band`` as the state and
        ``data.confidence_reason`` as explanatory prose. ``data.truncated=true`` means ranked
        candidates were dropped to fit the context budget, so the result is partial: narrow the
        question or scope, or retry once with ``precise`` if its cost is acceptable.

        **Name the scope on every call.** Scope comes from this call's `collections` and from
        nothing else: there is no session, so omitting it searches the **whole workspace** no
        matter how the previous call was scoped. `data.collections` repeats the scope this
        search ran under — read it rather than assuming the argument arrived.

        **This returns the top `limit` passages of one ranking, which is not a census of the
        corpus.** An empty or weak result means the top of that ranking held nothing, not that
        the corpus does not hold it. Say so that way, and use `collection_counts` for how much
        was not looked at. Small limits — 4 or 5 — answer most questions and leave room to ask
        another.

        Reading is all this does, with one exception stated rather than hidden: the retrieval
        is recorded in the local query log, which notes that a search happened and changes
        nothing any search, answer or listing reports.

        **`workspaces` is an administrator's search across several workspaces**, and the only
        thing here that reaches past this one. Each named workspace is searched on its own and
        the results merged into one ranking by similarity; every hit's `workspace` says where it
        came from, and `data.workspaces` repeats the ones that ran. This workspace is searched
        only if it is named. A caller who is not an administrator is refused, and so is a
        workspace that does not exist, has nothing indexed, or was indexed with a different
        embedding model — refused, never quietly left out. Omit it for an ordinary search.

        Args:
            query: What to search for.
            limit: How many passages to return.
            profile: ``fast``, ``balanced`` or ``precise``.
            sources: Restrict to these source names.
            media_types: Restrict to these IANA media types, e.g. ``application/pdf``.
            collections: Restrict to these collections, named as ``collection_list`` reports
                them. Several union; a collection combined with a source keeps only what is in
                both. A name that is not a collection here refuses the call rather than
                searching the whole workspace. With ``workspaces``, every named workspace must
                have a collection of each name.
            workspaces: Search these workspaces together, as an administrator. Omit it to
                search this workspace alone.

        Returns:
            An envelope whose ``data.hits`` are ranked passages, each with its document, its
            anchor, the workspace it came from and the score every pipeline stage gave it.
            ``data.collections`` and ``data.workspaces`` repeat the scope the search ran
            under. ``data.confidence`` and ``data.confidence_band`` describe support in those
            passages, not the probability that a later answer is correct; ``none`` and ``low``
            are insufficient support even when hits are present.
            ``data.confidence_reason`` is explanatory prose, not a state to parse.
            ``data.truncated=true`` means ranked candidates were dropped to fit the context
            budget, so narrow the question or scope, or retry once with ``precise`` if its cost
            is acceptable. ``data.explicit_definition`` is ``true`` when the
            query asked what a term means and the corpus's own definition of it is in
            ``data.expansions`` and reached the results; read that boolean rather than parsing
            ``confidence_reason``, and read it *beside* ``confidence`` rather than as a larger
            one — it moves no number.
        """
        spanned = tuple(workspaces) if workspaces else None

        async def searched() -> Payload:
            # Checked inside the dispatched call, as `document_create`'s floor is, so a refusal
            # is the ordinary envelope rather than a transport error. The question is the
            # service's own, so the floor fires exactly when the service would call the search
            # an administrator's.
            if service.crosses_workspaces(spanned):
                await require_network_admin(service)
            return await service.search(
                query,
                limit=limit,
                profile=profile,
                sources=tuple(sources or ()),
                media_types=tuple(media_types or ()),
                collections=tuple(collections or ()),
                workspaces=spanned,
            )

        return await dispatch("search", searched)

    # --- ingest ---------------------------------------------------------------------------

    # `reaches_out`, because the tree it walks is a part of this machine manicule does not own
    # and cannot enumerate in advance. No network is involved; the hint is not about networks.
    @register.tool(hints(reads=False, removes=False, repeatable=False, reaches_out=True))
    async def index_path(
        path: str,
        source: str = "local",
        limit: int | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Index a file or a directory tree from this machine's filesystem.

        Args:
            path: What to index. A directory is walked recursively; version-control
                directories and tool caches are skipped.
            source: The source name documents are recorded under. It is part of their
                identity, so changing it re-indexes rather than updates.
            limit: Stop after this many discovered documents.
            force: Re-parse documents whose bytes have not changed. Use after a parser change.

        Returns:
            An envelope whose ``data`` carries the run's counters, including ``by_status`` —
            where an outcome that is neither an ingest nor a failure, such as a PDF with no
            extractable text, is visible rather than folded into one of the two.
        """
        return await dispatch(
            "index_path",
            lambda: service.index_path(path, source=source, limit=limit, force=force),
        )

    # --- documents ------------------------------------------------------------------------

    # Not read-only, and **on the network surface anyway**, as are `document_remove` and
    # `document_move` below. See `NETWORK_AUTHORING`, which is where that decision is written
    # down and where the test asserting it as a set operation reads it from.
    #
    # `removes`, because `overwrite` replaces a document whose previous content the call does
    # not carry — `collection_update`'s reason exactly. `repeatable`, because the same slug and
    # the same body produce the same file and an ingest that finds nothing changed. And
    # **not** `reaches_out`, which is where this differs from `index_path`: that one walks a
    # tree manicule does not own and cannot enumerate in advance, while this writes one derived
    # path beneath a root an operator configured as a source of this installation.
    @register.tool(hints(reads=False, removes=True, repeatable=True, reaches_out=False))
    async def document_create(
        collection: str,
        slug: str,
        body: str,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Write a markdown document into the corpus and index it, returning when it is searchable.

        Use this to record something durable — a decision, a fact, a note meant to be found
        again — rather than to stage scratch text. The file becomes part of the corpus on disk,
        so it outlives the index and anything else can read it.

        `slug` is the document's **permanent identity**: it becomes the filename and the id
        every citation and inbound link resolves through. Choose it for what the fact *is*, not
        for how the document is currently titled, and reuse the existing slug with `overwrite`
        when revising a fact rather than inventing a near-duplicate one. Read the existing
        document first — `overwrite` replaces the whole file, there is no append, and the
        convention is one self-contained fact per document.

        Front matter is yours and is written exactly as sent; nothing here invents `name`,
        `description` or a type. Follow whatever convention the collection already uses.

        **Knowledge that rests on a source** — something said in chat, a ticket, a page — is
        recorded as a structured memory, so it can be dated and weighed later. Add to the front
        matter `knowledge_type` (procedure, constraint, fact, decision, known_issue or
        ownership) and `evidence`: a list of sources, each with `kind` (slack, jira, ...),
        `locator` (an http(s) permalink; or, only where the installation has enabled it in
        `authoring.local_evidence`, `claude-session:<session-uuid>#<message-uuid>` or
        `git:<repo>@<commit>:<path>#L<first>-L<last>`; never a `file:` address or a path),
        `said_at` (a full timestamp with a UTC offset, when the *source* said it),
        `quote` (its words, verbatim) and optionally `author`. Optional:
        `evidence_status` (single_source, corroborated, disputed or superseded; derived from the
        evidence when omitted) and `relationships` (each `relation` — supersedes, superseded_by,
        contradicts, depends_on or relates_to — and the other memory's `target` slug). The body
        is `# Title`, then `## Problem`, `## Answer` and `## Applicability`. Wrap any value
        containing `: ` in quotes. Sources are recorded as given and are never checked; a
        malformed memory is refused naming the field, and nothing is written.

        This returns only once the document is published, so a search immediately afterwards
        finds it. If indexing fails the **file is kept** and the result says so with
        `ok: false` and the path — the content is not lost and a later sync will index it.
        If the connection times out, check `document_authoring_status` with the same slug and
        body before retrying.

        Args:
            collection: Which collection to author into, named as `collection_list` reports it.
                Only collections this installation authors into are accepted. Where it treats
                every directory of its corpus as a collection, a new name creates that
                collection (the result says `collection_created`); otherwise a name it does not
                configure is refused rather than created.
            slug: Identity and filename stem. One path component: no slashes, no `..`.
            body: The complete markdown document, front matter included.
            overwrite: Replace the document already holding this slug. Refused without it, and
                the refusal names what is already there so it can be read first.
        """

        async def authored() -> Payload:
            # The floor is checked inside the dispatched call rather than before it, so a
            # refusal comes back as the ordinary envelope — `ok: false` with the type and the
            # hint every other failure carries — instead of a transport error an assistant
            # cannot act on.
            await require_network_member(service)
            return await service.document_create(
                collection=collection, slug=slug, body=body, overwrite=overwrite
            )

        return await dispatch("document_create", authored)

    # `removes` and not `repeatable`: the second call finds nothing and refuses. Not
    # `reaches_out`, for `document_create`'s reason.
    @register.tool(hints(reads=False, removes=True, repeatable=False, reaches_out=False))
    async def document_remove(collection: str, slug: str) -> dict[str, Any]:
        """Remove a document `document_create` could have written: its file and its index entry.

        Use this to retract a fact that is wrong or no longer true. Prefer revising it with
        `document_create(overwrite=true)` when there is a corrected version to record instead.
        The file is deleted from the corpus on disk and the index entry goes to the trash, so a
        later sync does not bring it back. `document_delete` is different: it takes any
        document's id and removes only the index entry.
        After a timeout, `document_authoring_status` checks both halves of the removal.

        Args:
            collection: The authoring collection the document is in.
            slug: The document's slug — its filename stem.
        """

        async def removed() -> Payload:
            await require_network_member(service)
            return await service.document_remove(collection=collection, slug=slug)

        return await dispatch("document_remove", removed)

    # `removes`, because the original is removed. Not `repeatable`: a second call finds no
    # original and refuses.
    @register.tool(hints(reads=False, removes=True, repeatable=False, reaches_out=False))
    async def document_move(slug: str, from_collection: str, to_collection: str) -> dict[str, Any]:
        """Move a document `document_create` wrote into another authoring collection.

        The file is copied byte for byte into `to_collection`, indexed there, and only then
        removed from `from_collection`, so a refusal at the destination (the slug is already
        taken there) leaves the original where it was. The slug stays the same, so `[[slug]]`
        links still resolve; the `document_id` changes, because it follows the file's path.
        Where every directory of the corpus is a collection, a new `to_collection` is created.

        Args:
            slug: The document's slug — its filename stem.
            from_collection: The authoring collection it is in now.
            to_collection: The authoring collection to move it into.
        """

        async def moved() -> Payload:
            await require_network_member(service)
            return await service.document_move(
                slug=slug, from_collection=from_collection, to_collection=to_collection
            )

        return await dispatch("document_move", moved)

    @register.tool(READS)
    async def document_list(
        limit: int = 50,
        offset: int = 0,
        source: str | None = None,
        media_type: str | None = None,
    ) -> dict[str, Any]:
        """List indexed documents in this workspace, newest first.

        Args:
            limit: Page size.
            offset: How many to skip.
            source: Restrict to one source name.
            media_type: Restrict to one IANA media type.
        """
        return await dispatch(
            "document_list",
            lambda: service.document_list(
                limit=limit, offset=offset, source=source, media_type=media_type
            ),
        )

    @register.tool(READS)
    async def document_get(document_id: str, chunks: bool = False) -> dict[str, Any]:
        """Read one document's metadata, and optionally every chunk it was split into.

        Args:
            document_id: The id ``document_list`` or a citation reported.
            chunks: Include the stored chunks. They carry the text a citation quotes.
        """
        return await dispatch(
            "document_get", lambda: service.document_get(document_id, chunks=chunks)
        )

    @register.tool(READS)
    async def document_resolve(
        *,
        document_id: str | None = None,
        source: str | None = None,
        source_id: str | None = None,
        uri: str | None = None,
        max_age_s: float | None = None,
        content: bool = True,
    ) -> dict[str, Any]:
        """Read a cached document by whichever handle you have, with the bytes that were fetched.

        Use this when you hold a source's own identifier rather than manicule's — a Confluence
        page id, or a URL somebody pasted — and want the document behind it. It returns the
        source bytes exactly as the connector delivered them, which for a Confluence page is
        its storage-format or Atlassian Document Format body.

        **It reaches no network.** The answer is this installation's cached copy, and
        ``indexed_at``, ``version_token`` and ``age_seconds`` come back so you can judge how
        old it is. Nothing here can tell you whether the source has changed since; run a
        ``connector_sync`` if that matters.

        Prefer this over ``document_get`` when you want the document's content, and
        ``document_get`` when you want the chunks retrieval actually scores. The chunks carry
        overlapping text by design and do not concatenate back into the document.

        Args:
            document_id: manicule's own id, if you have it.
            source: The connector instance, e.g. ``confluence``. Required with ``source_id``.
            source_id: The id the source itself uses — a Confluence page id. Needs ``source``
                too, because two connectors can carry the same id.
            uri: The document's URL. Matched exactly, so a page renamed since it was last
                synced is stored under its former URL; resolve by ``source_id`` instead.
            max_age_s: Report whether the cached copy is older than this many seconds. Only
                reported on, never enforced — the document comes back either way.
            content: Set false for metadata and freshness without the body, which can be large.
        """
        return await dispatch(
            "document_resolve",
            lambda: service.document_resolve(
                document_id=document_id,
                source=source,
                source_id=source_id,
                uri=uri,
                max_age_s=max_age_s,
                content=content,
            ),
        )

    @register.tool(hints(reads=False, removes=True, repeatable=False, reaches_out=False))
    async def document_delete(document_id: str, hard: bool = False) -> dict[str, Any]:
        """Remove a document from the index.

        Args:
            document_id: What to remove.
            hard: Delete outright instead of moving it to the trash. A soft delete can be
                restored; a hard one cannot.
        """
        return await dispatch(
            "document_delete", lambda: service.document_delete(document_id, hard=hard)
        )

    @register.tool(hints(reads=False, removes=False, repeatable=True, reaches_out=False))
    async def document_reindex(document_id: str) -> dict[str, Any]:
        """Re-parse one document from the bytes ingest retained. Touches no network.

        The repair for a parser fix or a chunker change. Chunk ids are derived from content,
        so a chunk that survives unchanged keeps its vector.

        Args:
            document_id: The document to re-parse. It must be live: a document in the trash
                has to be restored first.
        """
        return await dispatch("document_reindex", lambda: service.document_reindex(document_id))

    @register.tool(READS)
    async def document_authoring_status(
        collection: str, slug: str, expected_body: str | None = None
    ) -> dict[str, Any]:
        """Check a timed-out authoring operation by collection and slug.

        Checks the file and the index without joining the write queue. If `in_progress` is
        true, check again before retrying. Supply the original create body to distinguish this
        revision from a file that was already there. For removal, check whether the file and
        the live index entry are both gone.

        Args:
            collection: Name of the configured authoring collection.
            slug: The same slug supplied to the write.
            expected_body: The original create or overwrite body to compare with the file.
        """

        async def inspect() -> Payload:
            await require_network_member(service)
            return await service.document_authoring_status(
                collection=collection, slug=slug, expected_body=expected_body
            )

        return await dispatch("document_authoring_status", inspect)

    @register.tool(READS)
    async def authoring_admission() -> dict[str, Any]:
        """Report aggregate write stage timings and blocker categories in this process."""

        async def inspect() -> Payload:
            await require_network_member(service)
            return service.authoring_admission()

        return await dispatch("authoring_admission", inspect)

    # --- state ----------------------------------------------------------------------------

    @register.tool(READS)
    async def index_status() -> dict[str, Any]:
        """Report what is in the index and what it was built with.

        Counts by document status, the embedding and chunking fingerprints the index is
        committed to, and the database's schema revision.
        """
        return await dispatch("index_status", service.index_status)

    @register.tool(READS)
    async def reembed_status(run_id: str) -> dict[str, Any]:
        """Read aggregate progress for one operator-created re-embedding run.

        This never exposes source identifiers, snapshot handles, model paths, or configuration.
        Creating and executing a whole-index migration remains a local operator action because
        it can consume unbounded accelerator, disk, and time.

        Args:
            run_id: The opaque recovery id chosen for ``manicule reembed start``.
        """
        return await dispatch("reembed_status", lambda: service.reembed_status(run_id))

    @register.tool(READS)
    async def vector_index_build() -> dict[str, Any]:
        """Plan the ANN index build dense search is due for, without performing one.

        Reports whether search is currently exhaustive, indexed or stale, and what a build
        would produce. Dry-run only on this surface: an IVF-PQ build over a large corpus is
        minutes of CPU, and starting one is an operator's decision rather than an assistant's.
        `manicule build-vector-index --yes` is what performs it.
        """
        return await dispatch(
            "vector_index_build",
            lambda: service.vector_index_build(dry_run=True),
        )

    @register.tool(READS)
    async def vector_checksum() -> dict[str, Any]:
        """Report whether the stored vectors are still numerically what was written.

        Every vector this version writes records a checksum over the exact float32 values that
        reach disk, and this recomputes each one and compares. It catches the corruption no
        provenance check can — a bit flip that leaves one finite component as another finite
        component, with the chunk id, embedding identity, fingerprint and dimension all intact.

        A match means the numbers on disk are the numbers that were written. It does **not**
        mean the model produced the right vector for the text; only re-embedding establishes
        that, and nothing here calls the embedder. It also does not defend against anything able
        to rewrite a vector and its checksum together.

        Read-only on this surface: rows written before checksums existed are reported as
        unverified, and `manicule vector-checksum --yes` is what backfills them. Aggregate
        counts only — no checksum value, vector component, chunk text or document identifier.
        """
        return await dispatch(
            "vector_checksum",
            lambda: service.vector_checksum(verify=True, dry_run=True),
        )

    @register.tool(READS)
    async def lifecycle_reset_derived() -> dict[str, Any]:
        """Dry-run the derived-only reset. Source manifests and retained bytes are protected."""
        return await dispatch(
            "lifecycle_reset_derived",
            lambda: service.lifecycle_reset_derived(dry_run=True),
        )

    @register.tool(READS)
    async def lifecycle_cleanup_generations() -> dict[str, Any]:
        """Dry-run cleanup of terminal obsolete derived generations."""
        return await dispatch(
            "lifecycle_cleanup_generations",
            lambda: service.lifecycle_cleanup_generations(dry_run=True),
        )

    @register.tool(READS)
    async def lifecycle_release_history(before: str) -> dict[str, Any]:
        """Dry-run historical source-version release before an ISO-8601 timestamp.

        Args:
            before: Policy cutoff with a UTC offset, such as 2026-07-01T00:00:00Z.
        """
        return await dispatch(
            "lifecycle_release_history",
            lambda: service.lifecycle_release_history(
                datetime.fromisoformat(before.replace("Z", "+00:00")), dry_run=True
            ),
        )

    @register.tool(READS)
    async def lifecycle_delete_snapshot(run_id: str) -> dict[str, Any]:
        """Report aggregate local data loss for snapshot deletion; never performs deletion.

        Args:
            run_id: Opaque promoted acquisition-run identity reported by snapshot status.
        """
        return await dispatch(
            "lifecycle_delete_snapshot",
            lambda: service.lifecycle_delete_snapshot(run_id, dry_run=True),
        )

    @register.tool(READS)
    async def stats() -> dict[str, Any]:
        """Count documents and chunks, grouped by source, media type and status."""
        return await dispatch("stats", service.stats)

    # Read-only because `fix` is not on this surface: the repairs that write to the machine and
    # may fetch from the network are passed by the command line alone, and
    # `tests/app/test_surface_parity.py` holds that line.
    @register.tool(READS)
    async def doctor() -> dict[str, Any]:
        """Check configuration, plugins, storage, the index and the network bind.

        Builds nothing expensive: no model runtime is loaded and no document is read, so this
        is safe to run on an installation that is not working.
        """
        return await dispatch("doctor", service.doctor)

    # --- connectors -----------------------------------------------------------------------

    @register.tool(READS)
    async def connector_list() -> dict[str, Any]:
        """List configured sources, with what each one's last sync recorded."""
        return await dispatch("connector_list", service.connector_list)

    @register.tool(READS)
    async def snapshot_status(name: str) -> dict[str, Any]:
        """Read aggregate status for a configured source's active durable snapshot.

        Args:
            name: The configured connector instance name.
        """
        return await dispatch("snapshot_status", lambda: service.snapshot_status(name))

    @register.tool(READS)
    async def snapshot_verify(snapshot_id: str) -> dict[str, Any]:
        """Verify a workspace-owned snapshot manifest without returning its members.

        Args:
            snapshot_id: The opaque id returned by snapshot status.
        """
        return await dispatch("snapshot_verify", lambda: service.snapshot_verify(snapshot_id))

    @register.tool(READS)
    async def rebuild_plan(snapshot_id: str) -> dict[str, Any]:
        """Price an offline replacement generation without parsing, embedding, or source access.

        Args:
            snapshot_id: Opaque promoted snapshot identity returned by snapshot status.
        """
        return await dispatch("rebuild_plan", lambda: service.rebuild_plan(snapshot_id))

    @register.tool(READS)
    async def rebuild_status(generation_id: str) -> dict[str, Any]:
        """Read one durable offline replacement-generation checkpoint.

        Args:
            generation_id: Opaque generation identity returned by rebuild plan.
        """
        return await dispatch("rebuild_status", lambda: service.rebuild_status(generation_id))

    @register.tool(hints(reads=False, removes=False, repeatable=False, reaches_out=True))
    async def connector_sync(
        name: str, limit: int | None = None, acquire_only: bool = False
    ) -> dict[str, Any]:
        """Run one configured connector, ingesting what changed since its watermark.

        Args:
            name: The instance name from the ``connectors`` section of configuration.
            limit: Stop after this many discovered documents.
            acquire_only: Promote the retained snapshot and leave derivation for a later resume.
        """
        return await dispatch(
            "connector_sync",
            lambda: service.connector_sync(name, limit=limit, acquire_only=acquire_only),
        )

    @register.tool(hints(reads=False, removes=True, repeatable=True, reaches_out=True))
    async def connector_reconcile(name: str, dry_run: bool = False) -> dict[str, Any]:
        """Find documents that have left a connector's source, and soft-delete them.

        Incremental sync cannot see a deletion, so this asks the source which ids it still has
        and soft-deletes the live documents it does not (restorable inside the grace period).
        A pass that would delete more than the configured ceiling is refused and recorded as a
        proposal: answer it with ``connector_reconcile_resolve``. The result is counts only.

        Args:
            name: The instance name from the ``connectors`` section of configuration.
            dry_run: Enumerate and report what would be deleted, deleting nothing. A dry run
                cannot be applied later; applying enumerates the source again.
        """
        return await dispatch(
            "connector_reconcile",
            lambda: service.connector_reconcile(name, dry_run=dry_run),
        )

    @register.tool(hints(reads=False, removes=True, repeatable=True, reaches_out=False))
    async def connector_reconcile_resolve(
        name: str, action: Literal["confirm", "discard"]
    ) -> dict[str, Any]:
        """Confirm or discard the deletion proposal that a reconciliation pass was refused.

        Args:
            name: The instance name from the ``connectors`` section of configuration.
            action: ``confirm`` soft-deletes exactly the documents the proposal named, without
                enumerating the source again. ``discard`` deletes nothing and clears it.
        """
        return await dispatch(
            "connector_reconcile_resolve",
            lambda: service.connector_reconcile_resolve(name, confirm=action == "confirm"),
        )

    # --- configuration --------------------------------------------------------------------

    @register.tool(READS)
    async def config_get(key: str = "") -> dict[str, Any]:
        """Read configuration, with every credential masked.

        Args:
            key: A dotted key such as ``rag.profile``. Omit for the whole tree.
        """
        return await dispatch("config_get", lambda: service.config_get(key))

    @register.tool(hints(reads=False, removes=True, repeatable=True, reaches_out=False))
    async def config_set(key: str, value: str) -> dict[str, Any]:
        """Write one setting to the config file, validating the whole tree first.

        Args:
            key: A dotted key such as ``rag.profile``.
            value: Parsed as JSON when it parses — ``false``, ``12``, ``["a"]`` — and kept as
                a string when it does not, so ``qwen2.5:14b`` needs no quoting.

        A credential is refused rather than written: those belong in the environment, where
        they are not copied into backups and exports.
        """
        return await dispatch("config_set", lambda: service.config_set(key, value))

    # --- workspaces -----------------------------------------------------------------------

    @register.tool(READS)
    async def workspace_list() -> dict[str, Any]:
        """List the workspaces this installation knows about, and say which is active.

        Document counts are reported for the active workspace only. This process is scoped to
        one tenant and cannot read another's rows, including to count them.
        """
        return await dispatch("workspace_list", service.workspace_list)

    @register.tool(hints(reads=False, removes=True, repeatable=True, reaches_out=False))
    async def workspace_switch(name: str, create: bool = False) -> dict[str, Any]:
        """Record a different active workspace. It takes effect at the next start.

        Deliberately not immediate: a process holding some handles scoped to the old workspace
        and some to the new one is the state in which a cross-tenant read stops being
        impossible.

        Args:
            name: The workspace to make active.
            create: Accept a name that does not exist yet.
        """
        return await dispatch(
            "workspace_switch", lambda: service.workspace_switch(name, create=create)
        )

    # --- plugins --------------------------------------------------------------------------

    # Read-only and `reaches_out` together, which is the pair a name would have got wrong:
    # `registry=True` fetches the community listing over the network. It writes nothing either
    # way, so the first hint is true and the fourth is what says a call may leave this machine.
    @register.tool(hints(reads=True, removes=False, repeatable=True, reaches_out=True))
    async def plugin_list(registry: bool = False) -> dict[str, Any]:
        """List installed plugins and the components each one registers.

        Args:
            registry: Also fetch the community listing. Only consulted when
                ``plugins.allow_install`` is on, because a plugin runs with this process's
                full authority and browsing a catalog of them is opt-in.
        """
        return await dispatch("plugin_list", lambda: service.plugin_list(registry=registry))

    # `reaches_out`, which the name argues against and the code settles: a name that is not
    # installed sends `plugin_add` to the community registry to find out whether it exists, so
    # that the refusal can name the command that would install it.
    @register.tool(hints(reads=False, removes=False, repeatable=True, reaches_out=True))
    async def plugin_add(name: str) -> dict[str, Any]:
        """Enable an installed plugin.

        This never installs anything. Installing a plugin fetches and runs code with this
        process's full authority, and a tool an assistant can call unattended must not be able
        to do that. A plugin that is not installed is reported with the command that would
        install it.

        Args:
            name: The plugin's name, as ``plugin_list`` reports it.
        """
        return await dispatch("plugin_add", lambda: service.plugin_add(name))

    @register.tool(hints(reads=False, removes=False, repeatable=True, reaches_out=False))
    async def plugin_remove(name: str) -> dict[str, Any]:
        """Disable a plugin. The distribution stays installed and is not touched.

        Args:
            name: The plugin's name, as ``plugin_list`` reports it.
        """
        return await dispatch("plugin_remove", lambda: service.plugin_remove(name))

    collections = _register_collections(register, service, dispatch)

    # Every tool, named twice — once by its decorator and once in `TOOL_NAMES` — and the two
    # are compared here rather than in a test. A tool added without being listed would
    # otherwise be a surface nothing describes, and a name listed without a tool would be a
    # tool a client is told about and cannot call. Both are startup failures.
    declared = {
        # `__name__`, because FastMCP derives a tool's name from its function's and the
        # decorator hands the function straight back. Reading the name off the registry
        # instead would need an await, and this is a wiring check rather than a query.
        tool.__name__
        for tool in (
            ask,
            research,
            search,
            index_path,
            document_create,
            document_remove,
            document_move,
            document_authoring_status,
            authoring_admission,
            document_list,
            document_get,
            document_resolve,
            document_delete,
            document_reindex,
            index_status,
            reembed_status,
            lifecycle_reset_derived,
            lifecycle_cleanup_generations,
            lifecycle_release_history,
            lifecycle_delete_snapshot,
            vector_checksum,
            vector_index_build,
            stats,
            doctor,
            connector_list,
            snapshot_status,
            snapshot_verify,
            rebuild_plan,
            rebuild_status,
            connector_sync,
            connector_reconcile,
            connector_reconcile_resolve,
            config_get,
            config_set,
            workspace_list,
            workspace_switch,
            plugin_list,
            plugin_add,
            plugin_remove,
            *collections,
        )
    }
    _check_wiring(register, declared, read_only=read_only)
    if service.settings.logging.requests:
        mcp.add_middleware(RequestLoggingMiddleware(frozenset(register.carried)))
    return Surface(server=mcp, tools=tuple(sorted(register.carried)))


def _check_wiring(register: _Registrar, declared: set[str], *, read_only: bool) -> None:
    """The two startup failures, out of :func:`build_surface` so that it stays readable.

    Raises:
        AssertionError: A tool is registered and unlisted, or listed and unregistered, or the
            read-only surface carries one that does not report itself read-only.
    """
    # `register.named` as well as `declared`: the first is what every registration recorded on
    # its way through, the second is what `build_surface` can see. They differ only if a tool was
    # registered and then dropped from that tuple, which is the drift this pair exists to catch —
    # and on the read-only surface it is the *only* thing that can catch it, since the tool
    # itself is deliberately not on the server to be listed.
    if declared != set(TOOL_NAMES) or set(register.named) != set(TOOL_NAMES):
        found = declared | set(register.named)
        missing = sorted(set(TOOL_NAMES) - found)
        extra = sorted(found - set(TOOL_NAMES))
        msg = (
            f"the MCP tool surface and TOOL_NAMES disagree. Registered but unlisted: "
            f"{extra or 'none'}. Listed but not registered: {missing or 'none'}."
        )
        raise AssertionError(msg)
    if not read_only:
        return
    reads = {name for name in register.named if register.named[name].read_only_hint is True}
    expected = reads | NETWORK_AUTHORING
    if register.carried != expected:  # pragma: no cover - `_Registrar.tool` decides both sides
        extra = sorted(register.carried - expected)
        missing = sorted(expected - register.carried)
        msg = (
            f"the network MCP surface is not the read-only set plus {sorted(NETWORK_AUTHORING)}. "
            f"Carried and not admitted: {extra or 'none'}. Admitted and not carried: "
            f"{missing or 'none'}. That surface is served over a socket, so anything in the "
            f"first list is a write operation reachable from the network."
        )
        raise AssertionError(msg)


__all__ = [
    "INSTRUCTIONS",
    "NETWORK_AUTHORING",
    "READS",
    "READ_ONLY_NOTICE",
    "SERVER_NAME",
    "TOOL_NAMES",
    "Surface",
    "build_server",
    "build_surface",
    "hints",
    "require_network_admin",
    "require_network_member",
]
