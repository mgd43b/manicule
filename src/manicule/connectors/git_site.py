"""A website connector over page blobs or rendered output of one pinned Git commit."""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from manicule.connectors import globs
from manicule.connectors.config import GitSiteConfig
from manicule.connectors.errors import GitNeedsAuthError
from manicule.connectors.git_mirror import GitAuthenticationError, GitMirror
from manicule.connectors.git_reader import (
    GitBlobTooLargeError,
    GitSourceError,
    GitTreeEntry,
    PinnedGitReader,
    path_below,
)
from manicule.connectors.git_remote import is_remote, mirror_directory
from manicule.connectors.git_site_prepare import prepare_site
from manicule.connectors.site_routes import (
    MAX_MANIFEST_BYTES,
    SiteRouteRecord,
    canonical_site_url,
    infer_site_records,
    parse_site_manifest,
    records_from_manifest,
)
from manicule.core.content import RawDocument
from manicule.core.errors import ConfigError
from manicule.core.provenance import (
    PROVENANCE_KEY,
    LocalSnapshot,
    Provenance,
    SourceMetadata,
)
from manicule.core.sources import DiscoveredDoc, DocRef, SourceId, Watermark, sync_scope

__all__ = ["GitSiteConnector"]

_PROFILE = "git-site-v1"
_COMMIT = "git_commit"
_OBJECT_ID = "git_blob"
_PATH = "git_path"
_ROUTE_DIGEST = "route_digest"
_MEDIA_TYPE = "media_type"
_VERSION_TOKEN = "version_token"  # noqa: S105 - a change token, not a credential


@dataclass(frozen=True, slots=True)
class _Page:
    record: SiteRouteRecord
    object_id: str
    size: int | None
    content: bytes | None
    uri: str
    media_type: str
    version_token: str


@dataclass(frozen=True, slots=True)
class _Inventory:
    commit: str
    reader: PinnedGitReader
    pages: tuple[_Page, ...]
    by_identity: dict[str, _Page]
    watermark: Watermark


def _media_type(record: SiteRouteRecord) -> str:
    if record.media_type is not None:
        return record.media_type
    return {
        ".md": "text/markdown",
        ".mdx": "text/mdx",
        ".html": "text/html",
        ".htm": "text/html",
    }.get(PurePosixPath(record.source).suffix.lower(), "application/octet-stream")


def _token(object_id: str, record: SiteRouteRecord, uri: str) -> str:
    material = json.dumps(
        {
            "blob": object_id,
            **({"uri": uri} if record.exact else {}),
            "profile": _PROFILE,
            "route": record.digest,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.blake2b(material, digest_size=20).hexdigest()


class GitSiteConnector:
    """Index the public pages of one commit, with an optional operator-run build."""

    full_inventory_authority = "direct_current_content"

    restart_unpromoted_inventory = True
    """Unpromoted refs depend on a process-local inventory. Rebuild before replay."""

    enumerates_full_inventory = True
    """Discovery walks the whole scope on every run, so every manifest is a full inventory.

    The watermark is accepted and deliberately discarded (see :meth:`discover`), which means
    this run's own cursor state cannot be read as evidence that its enumeration was
    incremental — it inherits a committed watermark exactly as a genuinely incremental
    connector does. Declaring it is what lets an offline rebuild treat the newest manifest as
    membership and deletion evidence rather than reaching back through history for a proof it
    already holds (`docs/ingest.md` §10.4).
    """

    def __init__(
        self, config: GitSiteConfig, *, name: str = "git-site", mirror_root: Path | None = None
    ) -> None:
        self.name = name
        self._config = config
        self._remote = is_remote(config.repository)
        if self._remote:
            if mirror_root is None:
                raise ConfigError("an https repository needs a directory to mirror into")
            self._repository = mirror_directory(mirror_root, config.repository)
        else:
            self._repository = Path(config.repository).expanduser()
        self._lock = asyncio.Lock()
        self._prepared: _Inventory | None = None
        self._current: _Inventory | None = None
        self._completed_scope: object | None = None
        self._completed: Watermark | None = None
        self._inventories: dict[str, _Inventory] = {}
        self._run_inventory: contextvars.ContextVar[_Inventory | None] = contextvars.ContextVar(
            f"git-site-inventory-{id(self)}", default=None
        )

    @property
    def source_scope(self) -> str:
        try:
            repository = self._repository.resolve(strict=False)
        except OSError:
            repository = self._repository.absolute()
        location = self._config.repository if self._remote else repository
        material = f"{location}\0{self._config.content_root}".encode()
        return f"git-site:{hashlib.blake2b(material, digest_size=20).hexdigest()}"

    @property
    def scope_fingerprint(self) -> str:
        return self._config.scope_fingerprint(self.source_scope)

    @property
    def reconciliation_scope(self) -> str:
        return f"git-site:{self.scope_fingerprint}"

    @property
    def watermark(self) -> Watermark | None:
        return self._completed

    async def setup(self) -> None:
        """Keep network and build failures inside discovery, where sync can report them."""
        if self._remote or self._config.prepare:
            return
        async with self._lock:
            if self._prepared is None and self._current is None:
                self._prepared = await self._pin_inventory()

    async def teardown(self) -> None:
        """Reap every lazily-created Git batch process."""
        readers = {
            id(inventory.reader): inventory.reader for inventory in self._inventories.values()
        }
        if self._prepared is not None:
            readers[id(self._prepared.reader)] = self._prepared.reader
        for reader in readers.values():
            await reader.aclose()

    async def _inventory_for_discovery(self) -> _Inventory:
        async with self._lock:
            if self._prepared is not None:
                inventory = self._prepared
                self._prepared = None
            else:
                inventory = await self._pin_inventory()
            if self._current is not None:
                await self._current.reader.aclose()
            if self._config.prepare:
                # Never grow a history of rendered bodies in a long-lived server.
                self._inventories.clear()
            self._inventories[inventory.commit] = inventory
            self._current = inventory
            self._completed_scope = None
            return inventory

    async def _reader(self) -> PinnedGitReader:
        revision = self._config.revision
        if self._remote:
            token = None
            if self._config.token_env:
                token = os.getenv(self._config.token_env, "").strip()
                if not token:
                    raise GitNeedsAuthError("the configured Git token is unavailable")
            mirror = GitMirror(
                self._config.repository,
                self._repository,
                token=token,
                username=self._config.username,
                timeout_s=self._config.fetch_timeout_s,
                credential_helper=self._config.credential_helper,
            )
            try:
                revision = await mirror.refresh(revision)
            except GitAuthenticationError as exc:
                raise GitNeedsAuthError(str(exc)) from exc
        # A page ceiling must not truncate the routing manifest or the build inputs.
        page_limit = None if self._config.prepare else self._config.max_bytes
        return PinnedGitReader(
            self._repository,
            revision=revision,
            max_blob_bytes=max(MAX_MANIFEST_BYTES, page_limit or 256 * 1024 * 1024),
        )

    async def _pin_inventory(self) -> _Inventory:
        reader = await self._reader()
        try:
            entries = await reader.setup(content_root=self._config.content_root)
            if self._config.prepare:
                rendered = await prepare_site(
                    self._config.prepare, reader, max_bytes=self._config.max_bytes
                )
                pages = tuple(
                    self._page(page.record, page.digest, len(page.content), page.content)
                    for page in rendered
                )
            else:
                pages = await self._git_pages(reader, entries)
            return _Inventory(
                commit=reader.commit,
                reader=reader,
                pages=pages,
                by_identity={page.record.identity: page for page in pages},
                watermark=Watermark(
                    value=reader.commit,
                    observed_at=datetime.now(UTC),
                    metadata={
                        "full_inventory_authority": self.full_inventory_authority,
                        "route_policy": _PROFILE,
                    },
                ),
            )
        except BaseException:
            await asyncio.shield(reader.aclose())
            raise

    def _page(
        self,
        record: SiteRouteRecord,
        object_id: str,
        size: int | None,
        content: bytes | None = None,
    ) -> _Page:
        uri = canonical_site_url(self._config.base_url, record.route, exact=record.exact)
        return _Page(
            record=record,
            object_id=object_id,
            size=size,
            content=content,
            uri=uri,
            media_type="text/html" if content is not None else _media_type(record),
            version_token=_token(object_id, record, uri),
        )

    async def _git_pages(
        self, reader: PinnedGitReader, entries: tuple[GitTreeEntry, ...]
    ) -> tuple[_Page, ...]:
        """Validate all route facts atomically before making an inventory visible."""
        ordinary = tuple(entry for entry in entries if entry.ordinary_blob)
        admitted = tuple(
            entry
            for entry in ordinary
            if entry.path != self._config.route_manifest
            and globs.admitted(
                path_below(entry.path, self._config.content_root),
                include=self._config.include,
                exclude=self._config.exclude,
            )
        )
        if self._config.max_bytes is not None:
            oversized = next(
                (entry for entry in admitted if (entry.size or 0) > self._config.max_bytes), None
            )
            if oversized is not None:
                raise GitBlobTooLargeError(
                    f"Git page {oversized.path!r} exceeds the configured "
                    f"{self._config.max_bytes}-byte limit"
                )

        if self._config.route_manifest is None:
            records = infer_site_records(
                (entry.path for entry in admitted), content_root=self._config.content_root
            )
        else:
            manifest_entry = await reader.lookup(self._config.route_manifest)
            if manifest_entry is None or not manifest_entry.ordinary_blob:
                raise GitSourceError("configured route manifest is not an ordinary pinned Git blob")
            manifest = parse_site_manifest(
                await reader.read_entry(manifest_entry, max_bytes=MAX_MANIFEST_BYTES)
            )
            records = records_from_manifest(
                manifest,
                (entry.path for entry in admitted),
                content_root=self._config.content_root,
            )

        by_path = {entry.path: entry for entry in admitted}
        return tuple(
            self._page(record, by_path[record.source].object_id, by_path[record.source].size)
            for record in records
        )

    async def discover(self, watermark: Watermark | None) -> AsyncIterator[DiscoveredDoc]:
        """Yield a body-free inventory from exactly one resolved commit."""
        del watermark  # Full inventories use per-page tokens to skip unchanged documents.
        self._run_inventory.set(None)
        inventory = await self._inventory_for_discovery()
        for page in inventory.pages:
            yield DiscoveredDoc(
                ref=DocRef(
                    source_id=page.record.identity,
                    uri=page.uri,
                    metadata={
                        _COMMIT: inventory.commit,
                        _OBJECT_ID: page.object_id,
                        _PATH: page.record.source,
                        _ROUTE_DIGEST: page.record.digest,
                        _MEDIA_TYPE: page.media_type,
                    },
                ),
                version_token=page.version_token,
                title=page.record.title or PurePosixPath(page.record.source).stem,
                media_type=page.media_type,
                size_bytes=page.size,
            )
        # This line is reached only when the async generator is fully exhausted.
        self._completed = inventory.watermark
        self._run_inventory.set(inventory)
        self._completed_scope = sync_scope.get()

    async def fetch(self, ref: DocRef) -> RawDocument:
        """Read the exact artifact or blob named by a reference from its pinned inventory."""
        commit = ref.metadata.get(_COMMIT)
        if not isinstance(commit, str):
            raise GitSourceError("Git site reference has no pinned commit")
        inventory = self._inventories.get(commit)
        page = inventory.by_identity.get(ref.source_id) if inventory is not None else None
        if inventory is None or page is None:
            raise GitSourceError("Git site reference does not belong to a known inventory")
        expected = {
            _OBJECT_ID: page.object_id,
            _PATH: page.record.source,
            _ROUTE_DIGEST: page.record.digest,
            _MEDIA_TYPE: page.media_type,
        }
        if (
            any(ref.metadata.get(key) != value for key, value in expected.items())
            or ref.uri != page.uri
        ):
            raise GitSourceError("Git site reference contradicts its pinned inventory")
        body = page.content
        if body is None:
            body = await inventory.reader.read_blob(
                page.object_id, max_bytes=self._config.max_bytes
            )
        provenance = Provenance(
            source=SourceMetadata(
                title=page.record.title or PurePosixPath(page.record.source).stem,
                canonical_uri=page.uri,
                source_id=page.record.identity,
                version=page.object_id,
                content_type=page.media_type,
            ),
            snapshot=LocalSnapshot(path=page.record.source),
        )
        return RawDocument(
            source_id=page.record.identity,
            uri=page.uri,
            media_type=page.media_type,
            content=body,
            metadata={
                PROVENANCE_KEY: provenance.as_metadata_value(),
                _VERSION_TOKEN: page.version_token,
                _COMMIT: inventory.commit,
                _OBJECT_ID: page.object_id,
                _PATH: page.record.source,
                _ROUTE_DIGEST: page.record.digest,
            },
        )

    async def reconcile(self) -> AsyncIterator[SourceId]:
        """Yield the identity of every page at the configured revision, resolved now.

        Inside a run that has already discovered, this task's own pinned inventory is used, so a
        reconciliation that follows a sync in one task agrees with what that sync saw. Anywhere
        else — a scheduled pass after a restart, a manual command, a pass long after the last
        sync — it pins a fresh inventory. Reusing the last sync's would be wrong in both
        directions: after a restart there is none to reuse, and after a sync it names the commit
        that sync pinned, so pages the revision has since dropped would still be reported present
        and never leave the index. The fresh reader is closed when the enumeration ends.
        """
        inventory = self._run_inventory.get()
        if (scope := sync_scope.get()) is not None:
            if scope.recovered_ids is not None:
                for identity in scope.recovered_ids:
                    yield identity
                return
            if scope is not self._completed_scope:
                raise GitSourceError("the completed sync inventory is no longer current")
            inventory = self._current
        if inventory is not None:
            for page in inventory.pages:
                yield page.record.identity
            return
        fresh = await self._pin_inventory()
        try:
            for page in fresh.pages:
                yield page.record.identity
        finally:
            await asyncio.shield(fresh.reader.aclose())
