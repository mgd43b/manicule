"""Materialize one pinned source tree and freeze an operator-built publication."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import signal
import stat
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from pydantic import StrictBool

from manicule.connectors.git_reader import GitSourceError
from manicule.connectors.site_routes import (
    MAX_MANIFEST_BYTES,
    RouteInventory,
    SiteManifestPage,
    SiteRouteRecord,
    decode_site_manifest,
)

if TYPE_CHECKING:
    from manicule.connectors.config import GitSitePreparation
    from manicule.connectors.git_reader import PinnedGitReader

_MANIFEST = "manifest.json"


@dataclass(frozen=True, slots=True)
class RenderedPage:
    record: SiteRouteRecord
    content: bytes
    digest: str


class _ArtifactDeclaration(SiteManifestPage):
    exact: StrictBool = True


class _Publication(RouteInventory[_ArtifactDeclaration]):
    commit: str


async def _offload[Result](operation: Callable[[], Result]) -> Result:
    """Join the filesystem worker before releasing its directory or descriptor."""
    work = asyncio.create_task(asyncio.to_thread(operation))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        # Another cancellation cannot be allowed to cancel the join itself.
        joined = asyncio.gather(work, return_exceptions=True)
        while not joined.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.shield(joined)
        raise


def _write_blob(target: Path, body: bytes, *, executable: bool) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as output:
        output.write(body)
    if executable:
        target.chmod(0o700)


async def _checkout(reader: PinnedGitReader, root: Path) -> None:
    """Export the exact blobs, with no Git metadata, filters, hooks or mutable worktree."""
    for entry in reader.entries:
        if not entry.ordinary_blob:
            raise GitSourceError("site preparation requires ordinary files in the checkout")
        body = await reader.read_entry(entry)
        await _offload(
            partial(_write_blob, root / entry.path, body, executable=entry.mode == "100755")
        )


async def _run(config: GitSitePreparation, checkout: Path, stage: Path, commit: str) -> None:
    home = checkout.parent / "home"
    home.mkdir()
    env = {
        **config.env,
        "HOME": str(home),
        "MANICULE_SITE_OUTPUT": str(stage),
        "MANICULE_SITE_COMMIT": commit,
    }
    process = await asyncio.create_subprocess_exec(
        *config.argv,
        cwd=checkout,
        env=env,
        start_new_session=True,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        status = await asyncio.wait_for(process.wait(), timeout=config.timeout_s)
    except TimeoutError as exc:
        raise GitSourceError("site preparation timed out") from exc
    finally:
        # A descendant left writing output could change the inventory during validation.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        await asyncio.shield(process.wait())
    if status:
        raise GitSourceError(f"site preparation failed with exit status {status}")


def _read(stage: int, source: str, limit: int) -> bytes:
    """Open every component relative to the original staging directory, without links."""
    *parents, name = source.split("/")
    with contextlib.ExitStack() as stack:
        directory = stage
        for part in parents:
            directory = os.open(
                part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory
            )
            stack.callback(os.close, directory)
        descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        stack.callback(os.close, descriptor)
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise GitSourceError("site artifact must be a regular file with a single link")
        if info.st_size > limit:
            raise GitSourceError("site publication exceeds its byte limit")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            body = stream.read(info.st_size + 1)
        if len(body) != info.st_size:
            raise GitSourceError("site artifact changed during validation")
        return body


def _validate(
    stage: int, commit: str, budget: int, max_bytes: int | None
) -> tuple[RenderedPage, ...]:
    data = _read(stage, _MANIFEST, MAX_MANIFEST_BYTES)
    manifest = _Publication.model_validate(decode_site_manifest(data))
    if manifest.commit != commit:
        raise GitSourceError("site manifest does not match the pinned commit")
    pages: list[RenderedPage] = []
    for page in sorted(manifest.pages, key=lambda p: p.source):
        if not page.exact or not page.id or page.source == _MANIFEST:
            raise GitSourceError("each rendered page needs a stable id, exact route and artifact")
        if page.media_type not in (None, "text/html"):
            raise GitSourceError("rendered pages must be HTML")
        body = _read(stage, page.source, min(budget, max_bytes or budget))
        budget -= len(body)
        pages.append(
            RenderedPage(SiteRouteRecord.from_page(page), body, hashlib.sha256(body).hexdigest())
        )
    return tuple(pages)


async def prepare_site(
    config: GitSitePreparation, reader: PinnedGitReader, *, max_bytes: int | None
) -> tuple[RenderedPage, ...]:
    """Return only validated bytes, independent of any subsequent filesystem changes."""
    temp = TemporaryDirectory(prefix="manicule-site-")
    try:
        root = Path(temp.name)
        checkout, stage = root / "checkout", root / "output"
        checkout.mkdir()
        stage.mkdir()
        await _checkout(reader, checkout)
        await reader.aclose()
        directory = os.open(stage, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            await _run(config, checkout, stage, reader.commit)
            return await _offload(
                partial(_validate, directory, reader.commit, config.max_output_bytes, max_bytes)
            )
        except OSError as exc:
            raise GitSourceError("cannot run site preparation or read a declared artifact") from exc
        finally:
            os.close(directory)
    finally:
        await _offload(temp.cleanup)
