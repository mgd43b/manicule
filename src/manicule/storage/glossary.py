"""Reading and writing scoped glossary entries.

Two operations, and the interesting one is the read.

**The write** replaces a document's entries wholesale, on the same principle
:meth:`~manicule.storage.docstore.SqliteDocStore.replace_chunks` follows: a document is
re-ingested as a whole, so a merge would leave definitions from a version of the page that no
longer exists, still citable, still answering questions.

**The read is a tenancy boundary**, and it is enforced in one statement rather than by
filtering afterwards. Three restrictions apply and each excludes something different:

* the **workspace**, through the join to ``documents`` and this handle's own id;
* **liveness and status**, so a soft-deleted or mid-ingest document contributes no vocabulary
  — its chunks and its vectors need not agree yet, and a definition read out of one would cite
  a passage a search cannot return;
* the **query's own filter**, resolved through :func:`~manicule.storage.organization.resolve_filter`
  — the same function collection-scoped search resolves through, deliberately, so there is one
  notion of what a collection contains rather than a second one that drifts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import delete, insert, select

from manicule.core.content import DocumentStatus
from manicule.core.glossary import DefinitionForm, GlossaryEntry
from manicule.core.ids import glossary_entry_id
from manicule.core.retrieval import Filter
from manicule.storage import models
from manicule.storage.engine import admitted_writer
from manicule.storage.organization import resolve_filter
from manicule.storage.scoped import WorkspaceScoped

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


VOCABULARY_FILTER_FIELDS = frozenset(
    {
        "workspace_ids",
        "document_ids",
        "sources",
        "media_types",
        "collection_ids",
        "tag_ids",
        "updated_after",
        "updated_before",
        "readers",
    }
)
"""Which of a filter's fields restrict *which glossary a query may consult*.

Every document-level field, and deliberately not ``kinds`` or ``langs``. Those restrict which
**chunks** a search may return, and this lookup returns no chunks — it returns vocabulary. A
query restricted to ``kinds=table`` is asking for table passages, not asking to be kept
ignorant of what an acronym in its own text means, and applying the restriction here would
hide a definition rather than exclude a result.

They are not thereby ignored. The expanded query carries the whole filter into the pipeline
unchanged, and the retriever checks a promoted definition passage against them before it may
be returned — so a chunk-level restriction still decides what comes back, which is what it is
for.

The two fields are **projected out before the guard runs**, exactly as
:func:`~manicule.retrieval.prefilter.join_filter` projects them out before a query over
``documents``. That is the difference between "honored" and "ignored", and it is the whole
reason this is written as a narrower filter rather than as a larger set of excuses: nothing
here is handed a restriction it then declines to apply.
"""


def vocabulary_filter(source: Filter) -> Filter:
    """The document-level half of ``source``: what a vocabulary lookup can apply.

    The same move :func:`~manicule.retrieval.prefilter.join_filter` makes, for the same reason
    and with the same consequence — the guard below then sees a filter every field of which
    this query really does honor.
    """
    return Filter(
        workspace_ids=source.workspace_ids,
        document_ids=source.document_ids,
        sources=source.sources,
        media_types=source.media_types,
        collection_ids=source.collection_ids,
        tag_ids=source.tag_ids,
        updated_after=source.updated_after,
        updated_before=source.updated_before,
        readers=source.readers,
    )


class GlossaryMixin(WorkspaceScoped):
    """Glossary entries, scoped to this handle's workspace.

    Satisfies :class:`~manicule.retrieval.ports.GlossarySource` structurally. It is a mixin on
    :class:`~manicule.storage.scoped.WorkspaceScoped` for the reason every other surface here
    is: one handle, one workspace, one session factory, however many protocols it satisfies.
    """

    @admitted_writer
    async def replace_glossary_entries(
        self, document_id: str, entries: Sequence[GlossaryEntry], *, fingerprint: str
    ) -> None:
        """Make this document's entries exactly ``entries``, and record what produced them.

        Refuses entries attributed to another document rather than silently rewriting their
        ``document_id``: an entry that arrived under the wrong document is a caller bug, and
        correcting it here would file one document's vocabulary under another's scope.

        **The rows and ``documents.glossary_fp`` move in one transaction**, which is what makes
        the lineage a fact about the rows rather than a claim beside them. Two statements in two
        transactions leave a window, and one direction of that window is the failure this
        feature exists to prevent: entries rewritten, fingerprint not yet advanced is merely a
        document that will be repaired again for nothing, but fingerprint advanced and entries
        not rewritten is a document reporting itself current while serving the old detector's
        definitions.

        **An empty ``entries`` still writes the fingerprint.** "The current detector read this
        document and found no definitions" is a derived result and is recorded as one; without
        it, a corpus of ordinary prose would be indistinguishable from a corpus nobody has run a
        detector over, and every sweep would select every document for ever.

        Args:
            document_id: Which document's vocabulary this is.
            entries: Exactly what it states now, possibly nothing.
            fingerprint: Canonical
                :class:`~manicule.core.fingerprints.GlossaryFingerprint` of the detector that
                produced ``entries``.

        Raises:
            ValueError: An entry names a different document.
        """
        foreign = sorted({entry.document_id for entry in entries} - {document_id})
        if foreign:
            named = ", ".join(repr(item) for item in foreign)
            msg = (
                f"glossary entries for document {document_id!r} name document(s) {named}. "
                f"Nothing was written: rewriting the attribution would file one document's "
                f"vocabulary under another's scope, and scope is what decides who can read it."
            )
            raise ValueError(msg)

        async with self._sessions.begin() as session:
            row = await self._live_document(session, document_id)
            if row is None:
                # Not an error. A document that vanished mid-run has nothing to say, and
                # raising here would turn a race into a failed ingest. There is no row to stamp
                # a fingerprint on either, which is the honest outcome: lineage is a column of
                # `documents`, and this document is not one.
                await self._clear_entries(session, document_id)
                return
            row.glossary_fp = fingerprint
            await self._replace_entries(session, document_id, entries)

    async def _replace_entries(
        self, session: AsyncSession, document_id: str, entries: Sequence[GlossaryEntry]
    ) -> None:
        """Replace entries inside a transaction owned by this mixin or an atomic publisher."""
        await self._clear_entries(session, document_id)
        if not entries:
            return
        # All primary keys are derived. Send the two batches in foreign-key order
        # without allocating and tracking an ORM object per entry and alias.
        rows: list[dict[str, object]] = []
        aliases: list[dict[str, str]] = []
        for entry in entries:
            entry_id = glossary_entry_id(entry.chunk_id, entry.acronym, entry.expansion)
            rows.append(
                {
                    "id": entry_id,
                    "document_id": document_id,
                    "chunk_id": entry.chunk_id,
                    "acronym": entry.acronym,
                    "display": entry.display,
                    "expansion": entry.expansion,
                    "location": entry.location,
                    "form": entry.form.value,
                    "confidence": entry.confidence,
                }
            )
            aliases.extend(
                {"entry_id": entry_id, "key": alias} for alias in dict.fromkeys(entry.aliases)
            )
        await session.execute(insert(models.GlossaryEntry), rows)
        if aliases:
            await session.execute(insert(models.GlossaryAlias), aliases)

    async def glossary_lineage(self, document_id: str) -> str | None:
        """Which detector last decided this document's entries, or ``None`` if none has.

        **One column, no join, and that is requirement 3 in one method.** Asking "is this
        document's vocabulary current" must not cost the vocabulary: a corpus-wide answer is a
        scan of an indexed text column, and a scan that dragged in ``glossary_entries`` would
        read every definition in the index to answer a question about none of them.

        The two absent answers are different and neither is inferred from the other. ``None``
        for a document nothing has ever detected against, and a fingerprint whose ``detector``
        reads ``disabled`` for one last ingested while detection was switched off — which is a
        document that may hold perfectly good entries from before the switch.
        """
        async with self._sessions() as session:
            row = await self._live_document(session, document_id)
            return row.glossary_fp if row is not None else None

    async def _clear_entries(self, session: AsyncSession, document_id: str) -> None:
        await session.execute(
            delete(models.GlossaryEntry).where(models.GlossaryEntry.document_id == document_id)
        )

    async def glossary_entries(self, document_id: str) -> Sequence[GlossaryEntry]:
        """Every entry one document states, for diagnostics and for tests.

        Scoped like everything else: a document id from another workspace returns nothing
        rather than that workspace's vocabulary.
        """
        async with self._sessions() as session:
            row = await self._live_document(session, document_id)
            if row is None:
                return []
            rows = (
                (
                    await session.execute(
                        select(models.GlossaryEntry)
                        .where(models.GlossaryEntry.document_id == document_id)
                        .order_by(models.GlossaryEntry.acronym, models.GlossaryEntry.id)
                    )
                )
                .scalars()
                .all()
            )
            return await self._with_aliases(session, rows)

    async def entries_for(
        self,
        keys: Sequence[str],
        filter: Filter,  # noqa: A002 - mirrors the vocabulary every other scoped read uses
    ) -> Sequence[GlossaryEntry]:
        """Every entry in scope whose acronym or alias is one of ``keys``.

        Raises:
            CrossWorkspaceCollisionError: The filter names another workspace.
            ValueError: The filter restricts on a field this lookup cannot honor.
        """
        scoped = vocabulary_filter(filter)
        self._require_honorable(scoped, VOCABULARY_FILTER_FIELDS, "look glossary terms up")
        wanted = [key for key in dict.fromkeys(keys) if key]
        if not wanted:
            return []

        resolved = await resolve_filter(scoped, collections=self, tags=self)  # pyright: ignore[reportArgumentType]
        if resolved is None:
            # The filter named a collection or tag holding nothing. No document is in scope, so
            # no vocabulary is either — collapsing this to "no restriction" would let an empty
            # collection consult the whole workspace's glossary.
            return []

        # An OR across the alias join made SQLite visit every indexed document.
        # IN deduplicates entries found through multiple keys before loading their text.
        entry = models.GlossaryEntry
        alias = models.GlossaryAlias
        matching = (
            select(entry.id)
            .where(entry.acronym.in_(wanted))
            .union_all(select(alias.entry_id).where(alias.key.in_(wanted)))
        )
        visible = select(models.Document.id).where(
            models.Document.id == entry.document_id,
            models.Document.status == DocumentStatus.INDEXED,
            *self._live_document_conditions(resolved),
        )
        statement = (
            select(entry)
            .where(entry.id.in_(matching), visible.exists())
            .order_by(entry.acronym, entry.confidence.desc(), entry.id)
        )
        async with self._sessions() as session:
            rows = (await session.scalars(statement)).all()
            return await self._with_aliases(session, rows)

    async def _with_aliases(
        self, session: AsyncSession, rows: Sequence[models.GlossaryEntry]
    ) -> list[GlossaryEntry]:
        if not rows:
            return []
        aliases: dict[str, list[str]] = {}
        found = (
            await session.execute(
                select(models.GlossaryAlias).where(
                    models.GlossaryAlias.entry_id.in_([row.id for row in rows])
                )
            )
        ).scalars()
        for alias in found:
            aliases.setdefault(alias.entry_id, []).append(alias.key)
        return [
            GlossaryEntry(
                acronym=row.acronym,
                display=row.display,
                expansion=row.expansion,
                document_id=row.document_id,
                chunk_id=row.chunk_id,
                location=row.location,
                form=DefinitionForm(row.form),
                confidence=row.confidence,
                aliases=tuple(sorted(aliases.get(row.id, ()))),
            )
            for row in rows
        ]


__all__ = [
    "VOCABULARY_FILTER_FIELDS",
    "GlossaryMixin",
    "vocabulary_filter",
]
