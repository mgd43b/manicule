"""The Git website connector pins identity, routes and bytes to one commit."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from pydantic import JsonValue, ValidationError

from manicule.app.service import ApplicationService
from manicule.config.settings import ConnectorSettings, IngestSettings
from manicule.connectors.config import GitSiteConfig
from manicule.connectors.git_mirror import GitMirror
from manicule.connectors.git_reader import GitSourceError
from manicule.connectors.git_site import GitSiteConnector
from manicule.connectors.site_routes import SiteRouteError
from manicule.core.content import RawDocument
from manicule.core.protocols import Connector
from manicule.core.provenance import PROVENANCE_KEY, Provenance
from manicule.core.sources import DiscoveredDoc, DocRef, SyncScope, sync_scope
from manicule.ingest.ports import AcquisitionStore
from manicule.testing import assert_connector_contract, assert_protocol_signatures
from tests.app.runtime_fixture import runtime_with_pipeline
from tests.connectors.git_site_fixture import FILE, HTML, published_site
from tests.fakes import HashEmbedder

_GIT = shutil.which("git") or "git"


def _git(repository: Path, *arguments: str) -> str:
    completed = subprocess.run(  # noqa: S603 - test-owned fixed executable and arguments
        [_GIT, "-C", str(repository), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _commit(repository: Path, message: str) -> str:
    _git(repository, "add", ".")
    _git(
        repository,
        "-c",
        "user.name=Manicule Tests",
        "-c",
        "user.email=tests@example.test",
        "commit",
        "-m",
        message,
    )
    return _git(repository, "rev-parse", "HEAD")


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    root = tmp_path / "site"
    root.mkdir()
    _git(root, "init", "--quiet")
    (root / "docs").mkdir()
    (root / "docs" / "index.md").write_text("# Home\n", encoding="utf-8")
    (root / "docs" / "guide.md").write_text("# Guide\n", encoding="utf-8")
    (root / "docs" / "drafts").mkdir()
    (root / "docs" / "drafts" / "secret.md").write_text("secret", encoding="utf-8")
    _commit(root, "initial")
    return root


def _config(repository: Path, **changes: object) -> GitSiteConfig:
    values: dict[str, object] = {
        "repository": str(repository),
        "content_root": "docs",
        "base_url": "https://docs.example.test/manual",
    }
    values.update(changes)
    return GitSiteConfig.model_validate(values)


async def _discovered(connector: GitSiteConnector) -> list[DiscoveredDoc]:
    return [document async for document in connector.discover(None)]


async def test_inferred_routes_fetch_exact_blobs_and_publish_provenance(repository: Path) -> None:
    connector = GitSiteConnector(_config(repository), name="handbook")
    await connector.setup()
    assert connector.watermark is None
    try:
        discovered = await _discovered(connector)
        assert [(item.source_id, item.ref.uri) for item in discovered] == [
            ("/guide/", "https://docs.example.test/manual/guide/"),
            ("/", "https://docs.example.test/manual/"),
        ]
        assert all(item.size_bytes is not None for item in discovered)
        assert connector.watermark is not None
        assert connector.watermark.value == _git(repository, "rev-parse", "HEAD")

        raw = await connector.fetch(discovered[0].ref)
        assert raw.content == b"# Guide\n"
        assert raw.uri == "https://docs.example.test/manual/guide/"
        assert raw.metadata["git_commit"] == connector.watermark.value
        provenance = Provenance.model_validate(raw.metadata[PROVENANCE_KEY])
        assert provenance.source is not None
        assert provenance.source.canonical_uri == raw.uri
        assert provenance.snapshot is not None
        assert provenance.snapshot.path == "docs/guide.md"
        assert [identity async for identity in connector.reconcile()] == ["/guide/", "/"]
    finally:
        await connector.teardown()


async def test_a_sync_keeps_reading_its_commit_after_head_moves(repository: Path) -> None:
    connector = GitSiteConnector(_config(repository))
    await connector.setup()
    try:
        first = await _discovered(connector)
        old_commit = connector.watermark.value if connector.watermark is not None else ""
        guide = next(item for item in first if item.source_id == "/guide/")

        (repository / "docs" / "guide.md").write_text("# Revised\n", encoding="utf-8")
        new_commit = _commit(repository, "revise")

        assert (await connector.fetch(guide.ref)).content == b"# Guide\n"
        second = await _discovered(connector)
        revised = next(item for item in second if item.source_id == "/guide/")
        assert revised.version_token != guide.version_token
        assert (await connector.fetch(revised.ref)).content == b"# Revised\n"
        assert connector.watermark is not None
        assert old_commit != new_commit == connector.watermark.value
    finally:
        await connector.teardown()


async def test_manifest_ids_survive_source_moves_and_route_metadata_changes(
    repository: Path,
) -> None:
    manifest = repository / "routes.json"
    manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "pages": [
                    {"source": "docs/index.md", "id": "home", "route": "/"},
                    {
                        "source": "docs/guide.md",
                        "id": "guide",
                        "route": "/start/",
                        "title": "Start here",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    _commit(repository, "routes")
    connector = GitSiteConnector(_config(repository, route_manifest="routes.json"))
    await connector.setup()
    try:
        first = await _discovered(connector)
        old = next(item for item in first if item.source_id == "guide")
        assert old.ref.uri.endswith("/manual/start/")

        (repository / "docs" / "guide.md").rename(repository / "docs" / "tutorial.md")
        loaded = json.loads(manifest.read_text(encoding="utf-8"))
        loaded["pages"][1].update(
            {"source": "docs/tutorial.md", "route": "/tutorial/", "title": "Tutorial"}
        )
        manifest.write_text(json.dumps(loaded), encoding="utf-8")
        _commit(repository, "move guide")

        second = await _discovered(connector)
        moved = next(item for item in second if item.source_id == "guide")
        assert moved.version_token != old.version_token
        assert moved.ref.uri.endswith("/manual/tutorial/")
        assert (await connector.fetch(moved.ref)).content == b"# Guide\n"
    finally:
        await connector.teardown()


async def test_manifest_mismatch_fails_before_any_document_is_yielded(repository: Path) -> None:
    (repository / "routes.json").write_text(
        json.dumps(
            {
                "version": 1,
                "pages": [{"source": "docs/index.md", "route": "/"}],
            }
        ),
        encoding="utf-8",
    )
    _commit(repository, "incomplete routes")
    connector = GitSiteConnector(_config(repository, route_manifest="routes.json"))
    with pytest.raises(SiteRouteError, match="omitted admitted sources"):
        await connector.setup()
    await connector.teardown()


async def test_forged_reference_is_refused_without_reading_an_arbitrary_blob(
    repository: Path,
) -> None:
    connector = GitSiteConnector(_config(repository))
    await connector.setup()
    try:
        page = (await _discovered(connector))[0]
        forged = DocRef(
            source_id=page.source_id,
            uri=page.ref.uri,
            metadata={**page.ref.metadata, "git_path": "docs/index.md"},
        )
        with pytest.raises(GitSourceError, match="contradicts its pinned inventory"):
            await connector.fetch(forged)
    finally:
        await connector.teardown()


async def test_a_second_pipeline_sync_skips_unchanged_git_bodies(repository: Path) -> None:
    """Tree and route metadata are enough to decide that an immutable blob is unchanged."""
    from tests.ingest.test_pipeline import build  # noqa: PLC0415 - reuse the in-memory harness

    connector = GitSiteConnector(_config(repository))
    await connector.setup()
    fetched = 0
    original_fetch = connector.fetch

    async def counted_fetch(ref: DocRef) -> RawDocument:
        nonlocal fetched
        fetched += 1
        return await original_fetch(ref)

    connector.fetch = counted_fetch
    pipeline, store, _ = build()
    try:
        first = await pipeline.run(connector, retain_source_bytes=False)
        fetched_after_first = fetched
        second = await pipeline.run(connector, retain_source_bytes=False)

        assert first.indexed == 2
        assert fetched_after_first == 2
        assert second.skipped_version == 2
        assert fetched == fetched_after_first
        document = await store.find_document("git-site", "/guide/")
        assert document is not None
        assert document.original_ref is None
    finally:
        await connector.teardown()


@pytest.mark.contract
async def test_git_site_satisfies_the_connector_contract(repository: Path) -> None:
    connector = GitSiteConnector(_config(repository))
    await connector.setup()
    try:
        await assert_connector_contract(connector)
        assert_protocol_signatures(connector, Connector)
    finally:
        await connector.teardown()


def test_git_site_configuration_is_closed_and_canonical(repository: Path) -> None:
    """A setting that appears to be in force and silently is not is worse than one that fails.

    The two glob fields are validated by the same rule, so both are checked here: a pattern
    that can never match reads exactly like one that is simply not being hit yet, and on
    ``exclude`` that is the difference between a draft being kept out of a public site and a
    draft being published.
    """
    config = _config(repository, base_url="HTTPS://DOCS.EXAMPLE.TEST:443/manual/")
    assert config.base_url == "https://docs.example.test/manual/"
    with pytest.raises(ValidationError):
        _config(repository, repository_extra="ignored")
    with pytest.raises(ValidationError):
        _config(repository, content_root="../private")
    with pytest.raises(ValidationError):
        _config(repository, include=("/absolute/*.md",))
    with pytest.raises(ValidationError):
        _config(repository, exclude=("../outside/**",))


async def test_a_standalone_pass_after_a_restart_enumerates_the_current_revision(
    repository: Path,
) -> None:
    """A fresh process has run no discovery, so there is no inventory to reuse."""
    connector = GitSiteConnector(_config(repository), name="handbook")
    try:
        assert [identity async for identity in connector.reconcile()] == ["/guide/", "/"]
    finally:
        await connector.teardown()


async def test_a_standalone_pass_sees_a_page_the_revision_has_since_dropped(
    repository: Path,
) -> None:
    """After a sync, the next pass must not reuse the commit that sync pinned.

    Discovery runs in a task of its own so its pinned inventory is not this task's, which is
    how a scheduled pass relates to the sync before it.
    """
    connector = GitSiteConnector(_config(repository), name="handbook")
    await connector.setup()
    try:
        await asyncio.create_task(_discovered(connector))
        (repository / "docs" / "guide.md").unlink()
        _commit(repository, "drop the guide")

        assert [identity async for identity in connector.reconcile()] == ["/"]
    finally:
        await connector.teardown()


async def test_explicit_file_route_survives_validation_fetch_and_storage(repository: Path) -> None:
    from tests.ingest.test_pipeline import build  # noqa: PLC0415

    manifest = repository / "routes.json"
    guide: dict[str, object] = {
        "source": "docs/guide.md",
        "route": "/guide/topic.htm",
        "id": "stable",
    }
    pages = [guide, {"source": "docs/index.md", "route": "/home"}]
    pipeline, store, _ = build()
    for exact in (False, True):
        if exact:
            guide["exact"] = True
        manifest.write_text(json.dumps({"version": 1, "pages": pages}))
        _commit(repository, "opt into exact file route" if exact else "directory routes")
        connector = GitSiteConnector(
            _config(
                repository,
                route_manifest="routes.json",
                base_url="https://docs.example.test/en-us/docs/",
            )
        )
        try:
            await connector.setup()
            report = await pipeline.run(connector, retain_source_bytes=False)
            assert not report.error
            stored = await store.find_document("git-site", "stable")
            assert stored
            assert stored.provenance
            assert stored.provenance.source
            url = "https://docs.example.test/en-us/docs/guide/topic.htm" + ("" if exact else "/")
            assert stored.uri == stored.provenance.source.canonical_uri == url
            assert await store.find_document("git-site", "/home/")
        finally:
            await connector.teardown()


_BUILD = """
import json, os, sys, time
from pathlib import Path
out = Path(os.environ["MANICULE_SITE_OUTPUT"])
commit = os.environ["MANICULE_SITE_COMMIT"]
assert not any(out.iterdir())
assert not Path(".git").exists() and not Path("untracked").exists()
assert os.environ["TZ"] == "UTC"
assert set(os.environ) <= {
    "TZ", "HOME", "LC_CTYPE", "__CF_USER_TEXT_ENCODING", "MANICULE_SITE_COMMIT",
    "MANICULE_SITE_OUTPUT",
}
assert not any(Path.home().iterdir())
assert sys.argv[1] == "$UNEXPANDED"
with Path(sys.argv[2]).open("a") as log:
    log.write(commit + "\\n")
mode = Path("docs/guide.md").read_text().strip()
if mode == "fail":
    sys.exit(1)
if mode == "timeout":
    time.sleep(30)
pages = [{"id":"guide", "source":"page.html", "route":"/guide/install.htm"}]
(out / "page.html").write_bytes(RENDERED)
(out / "draft.html").write_text("Unpublished draft")
if mode != "remove":
    pages.append({"id":"other", "source":"other.htm", "route":"/other.html"})
    (out / "other.htm").write_text("<p>Previously published</p>")
if mode == "symlink":
    (out / "other.htm").unlink()
    (out / "other.htm").symlink_to(Path("docs/guide.md").resolve())
if mode == "hardlink":
    (out / "other.htm").unlink()
    (out / "other.htm").hardlink_to(Path("docs/guide.md"))
if mode == "parent-link":
    (out / "link").symlink_to(Path("docs").resolve())
    pages[-1]["source"] = "link/guide.md"
if mode in {"missing", "../outside", "/absolute"}:
    pages[-1]["source"] = mode
if mode == "no-id":
    del pages[-1]["id"]
if mode == "duplicate":
    pages[-1]["id"] = "guide"
if mode == "collision":
    pages[-1]["route"] = "/guide/%69nstall.htm"
if mode == "escape":
    pages[-1]["route"] = "/%2e%2e/escape"
if mode == "wrong-commit":
    commit = "0" * 40
manifest = {"version": 1, "commit": commit, "pages": pages}
if mode == "bad-version":
    manifest["version"] = True
if mode == "manifest-link":
    Path("outside").write_text(json.dumps(manifest))
    (out / "manifest.json").symlink_to(Path("outside").resolve())
else:
    (out / "manifest.json").write_text(json.dumps(manifest))
"""


def _prepare_options(tmp_path: Path) -> dict[str, JsonValue]:
    builder = tmp_path / "approved.py"
    builder.write_text(_BUILD.replace("RENDERED", repr(HTML)))
    return {
        "argv": [sys.executable, "-I", str(builder), "$UNEXPANDED", str(tmp_path / "builds")],
        "env": {"TZ": "UTC"},
        "timeout_s": 5,
    }


def _local_transport(monkeypatch: pytest.MonkeyPatch, origin: str) -> None:
    # The production mirror still speaks only HTTPS. Redirect it to this test's loopback Git.
    original = GitMirror.environment

    def local(self: GitMirror) -> dict[str, str]:
        env = original(self)
        index = int(env["GIT_CONFIG_COUNT"])
        env["GIT_CONFIG_COUNT"] = str(index + 1)
        env[f"GIT_CONFIG_KEY_{index}"] = f"url.{origin}/.insteadOf"
        env[f"GIT_CONFIG_VALUE_{index}"] = "https://git.example.test/"
        env["GIT_ALLOW_PROTOCOL"] = "http"
        return env

    monkeypatch.setattr(GitMirror, "environment", local)


async def _assert_citation(service: ApplicationService, origin: str) -> str:
    hits = (await service.search("xenolith")).hits
    hit = next(hit for hit in hits if "xenolith" in hit.text)
    assert hit.uri == origin + FILE
    assert hit.anchor["fragment"] == "compiled-42"
    async with httpx.AsyncClient(trust_env=False) as client:
        assert (await client.get(hit.uri)).content == HTML
        assert (await client.get(hit.uri + "/")).status_code == 404
        assert (await client.get(hit.uri.removesuffix(".htm") + "/")).status_code == 404
    return hit.uri


_HELPER = (
    '#!/bin/sh\nif [ "$1" = get ]; then printf "username=bot\\npassword=fixture-password\\n"; fi\n'
)


def _credential_helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    helper = tmp_path / "helper"
    helper.write_text(_HELPER)
    helper.chmod(0o700)
    monkeypatch.setenv("BROWSER_SESSION", "private")
    monkeypatch.setenv("GIT_ASKPASS", str(helper))
    monkeypatch.setenv("SSH_ASKPASS", str(helper))
    monkeypatch.setenv("FETCH_TOKEN", "fixture-password")
    return helper


async def test_remote_publication_search_and_recovery(
    repository: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = _credential_helper(tmp_path, monkeypatch)
    (repository / "untracked").touch()
    (repository / "docs/guide.md").write_text("fail")
    embedder = HashEmbedder()
    with published_site(repository) as origin:
        _local_transport(monkeypatch, origin)
        settings = ConnectorSettings(
            type="git-site",
            options={
                "repository": "https://git.example.test/site",
                "base_url": origin + "/en-us/docs/",
                "credential_helper": str(helper),
                "prepare": _prepare_options(tmp_path),
            },
        )
        async with runtime_with_pipeline(
            tmp_path,
            embedder=embedder,
            connectors={"guide": settings},
            ingest=IngestSettings(reconcile_max_delete_fraction=0.5),
        ) as runtime:
            service = ApplicationService(runtime)
            first = await service.connector_sync("guide")
            assert first.ingested == 2, first.error
            assert first.watermark_advanced
            assert (tmp_path / "builds").read_text().splitlines() == [
                _git(repository, "rev-parse", "HEAD")
            ]
            uri = await _assert_citation(service, origin)
            embedder.seen.clear()
            again = await service.connector_sync("guide")
            assert again.skipped == 2, again
            assert not embedder.seen

            store = await runtime.documents()
            assert isinstance(store, AcquisitionStore)
            connector = await runtime.connector("guide")
            assert isinstance(connector, GitSiteConnector)
            checkpoint = await store.get_acquisition_watermark("guide", connector.scope_fingerprint)
            assert checkpoint is not None
            (repository / "untracked").unlink()
            helper.write_text("#!/bin/sh\nexit 1\n")
            denied = await service.connector_sync("guide")
            assert denied.enumeration_failure_code == "needs_auth", denied
            assert (
                await service.snapshot_status("guide")
            ).lifecycle.enumeration_failure_code == "needs_auth"
            assert not denied.watermark_advanced
            assert (
                await store.get_acquisition_watermark("guide", connector.scope_fingerprint)
                == checkpoint
            )
            assert len((tmp_path / "builds").read_text().splitlines()) == 2
            helper.write_text(_HELPER)
            for mode in ("fail", "missing"):
                (repository / "docs/guide.md").write_text(mode)
                _commit(repository, mode)
                failed = await service.connector_sync("guide")
                assert not failed.enumeration_completed
                assert not failed.watermark_advanced
                assert failed.reconciliation is None
                assert (
                    await store.get_acquisition_watermark("guide", connector.scope_fingerprint)
                    == checkpoint
                )
                assert await store.count_documents(source="guide") == 2
                assert any(h.uri == uri for h in (await service.search("xenolith")).hits)
            (repository / "docs/guide.md").write_text("remove")
            _commit(repository, "remove a page")
            final = await service.connector_sync("guide")
            assert final.reconciliation is not None, final
            assert final.reconciliation.deleted == 1
            assert await store.count_documents(source="guide") == 1


async def test_preparation_rebuilds_the_same_commit_without_reusing_stale_bytes(
    repository: Path, tmp_path: Path
) -> None:
    config = GitSiteConfig.model_validate(
        {
            "repository": str(repository),
            "prepare": _prepare_options(tmp_path),
            "base_url": "https://docs.example.test/",
        }
    )
    connector = GitSiteConnector(config)
    try:
        first = await _discovered(connector)
        page = next(item for item in first if item.source_id == "guide")
        assert (await connector.fetch(page.ref)).content == HTML
        builder = tmp_path / "approved.py"
        builder.write_text(builder.read_text().replace("xenolith", "second"))
        revised = next(item for item in await _discovered(connector) if item.source_id == "guide")
        assert revised.version_token != page.version_token
        assert b"second" in (await connector.fetch(revised.ref)).as_bytes()
        with pytest.raises(GitSourceError):
            await connector.fetch(page.ref)
    finally:
        await connector.teardown()


@pytest.mark.parametrize(
    "mode",
    [
        "symlink",
        "parent-link",
        "hardlink",
        "manifest-link",
        "bad-version",
        "missing",
        "../outside",
        "/absolute",
        "no-id",
        "duplicate",
        "collision",
        "escape",
        "wrong-commit",
        "timeout",
        "oversized",
    ],
)
async def test_invalid_publications_never_yield_a_prefix(
    repository: Path, tmp_path: Path, mode: str
) -> None:
    (repository / "docs/guide.md").write_text(mode)
    _commit(repository, mode)
    prepare = _prepare_options(tmp_path)
    if mode == "timeout":
        prepare["timeout_s"] = 0.2
    if mode == "oversized":
        prepare["max_output_bytes"] = len(HTML)
    config = GitSiteConfig.model_validate(
        {
            "repository": str(repository),
            "base_url": "https://docs.example.test/",
            "prepare": prepare,
        }
    )
    connector = GitSiteConnector(config)
    try:
        with pytest.raises((GitSourceError, ValidationError)):
            await anext(connector.discover(None))
        assert connector.watermark is None
    finally:
        await connector.teardown()


@pytest.mark.parametrize(
    "options",
    [
        {"prepare": {"argv": "/bin/echo text"}},
        {"prepare": {"argv": []}},
        {"prepare": {"argv": ["./build"]}},
        {"prepare": {"argv": ["/bin/echo"], "env": {"GIT_ASKPASS": "secret"}}},
        {"prepare": {"argv": ["/bin/echo"], "timeout_s": 0}},
        {"prepare": {"argv": ["/bin/echo"]}, "route_manifest": "paths.json"},
        {"credential_helper": "!untrusted command"},
        {"credential_helper": "/bin/helper", "token_env": "FETCH_TOKEN"},
    ],
)
def test_build_and_credentials_are_closed_operator_settings(options: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        GitSiteConfig.model_validate(
            {
                "repository": "https://git.example.test/site",
                "base_url": "https://docs.example.test/",
                **options,
            }
        )


async def test_unset_fetch_token_stops_before_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.ingest.test_pipeline import build  # noqa: PLC0415

    monkeypatch.delenv("FETCH_TOKEN", raising=False)
    config = GitSiteConfig.model_validate(
        {
            "repository": "https://git.example.test/site",
            "token_env": "FETCH_TOKEN",
            "base_url": "https://docs.example.test/",
            "prepare": _prepare_options(tmp_path),
        }
    )
    connector = GitSiteConnector(config, mirror_root=tmp_path)
    await connector.setup()
    pipeline, _, _ = build()
    report = await pipeline.run(connector, retain_source_bytes=False)
    assert report.enumeration_failure_code == "needs_auth"
    assert not (tmp_path / "builds").exists()


async def test_page_size_limit_does_not_cap_a_larger_route_manifest(repository: Path) -> None:
    (repository / "docs/topic.htm").write_text("<p>Hi</p>")
    (repository / "routes.json").write_text(
        json.dumps(
            {
                "version": 1,
                "pages": [{"source": "docs/topic.htm", "route": "/topic.htm", "exact": True}],
            }
        )
    )
    _commit(repository, "publish a tiny HTML artifact")
    connector = GitSiteConnector(
        _config(repository, route_manifest="routes.json", include=["**/*.htm"], max_bytes=9)
    )
    try:
        (page,) = await _discovered(connector)
        assert page.media_type == "text/html"
        assert (await connector.fetch(page.ref)).as_bytes() == b"<p>Hi</p>"
    finally:
        await connector.teardown()


def _prepared_settings(repository: Path, tmp_path: Path) -> dict[str, ConnectorSettings]:
    return {
        "guide": ConnectorSettings(
            type="git-site",
            options={
                "repository": str(repository),
                "base_url": "https://docs.example.test/",
                "prepare": _prepare_options(tmp_path),
            },
        )
    }


async def test_offline_derivation_reconciles_the_retained_publication(
    repository: Path, tmp_path: Path
) -> None:
    settings = _prepared_settings(repository, tmp_path)
    ingest = IngestSettings(reconcile_max_delete_fraction=0.5)
    async with runtime_with_pipeline(tmp_path, connectors=settings, ingest=ingest) as runtime:
        service = ApplicationService(runtime)
        assert (await service.connector_sync("guide")).ingested == 2
        (repository / "docs/guide.md").write_text("remove")
        _commit(repository, "remove")
        acquired = await service.connector_sync("guide", acquire_only=True)
        assert acquired.watermark_advanced
    (tmp_path / "approved.py").unlink()
    async with runtime_with_pipeline(tmp_path, connectors=settings, ingest=ingest) as runtime:
        report = await ApplicationService(runtime).connector_sync("guide")
        assert report.reconciliation is not None
        assert report.reconciliation.deleted == 1
        assert len((tmp_path / "builds").read_text().splitlines()) == 2


@pytest.mark.parametrize("bounded", [True, False])
async def test_interrupted_publication_restarts_with_a_fresh_inventory(
    repository: Path, tmp_path: Path, bounded: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _prepared_settings(repository, tmp_path)
    async with runtime_with_pipeline(
        tmp_path, connectors=settings, ingest=IngestSettings(max_journal_records=2)
    ) as runtime:
        service = ApplicationService(runtime)
        if bounded:
            first = await service.connector_sync("guide", limit=1)
            assert not first.enumeration_completed
        else:

            async def interrupted(ref: DocRef) -> RawDocument:
                raise GitSourceError("interrupted")

            monkeypatch.setattr(await runtime.connector("guide"), "fetch", interrupted)
            first = await service.connector_sync("guide")
            assert first.enumeration_completed
        assert not first.watermark_advanced
    builder = tmp_path / "approved.py"
    builder.write_text(builder.read_text().replace("Previously published", "redelivery"))
    async with runtime_with_pipeline(
        tmp_path, connectors=settings, ingest=IngestSettings(max_journal_records=2)
    ) as runtime:
        service = ApplicationService(runtime)
        final = await service.connector_sync("guide")
        assert final.watermark_advanced, final.error
        assert any("redelivery" in h.text for h in (await service.search("redelivery")).hits)


async def test_late_offline_reconciliation_cannot_delete_a_newer_publication(
    repository: Path, tmp_path: Path
) -> None:
    settings = _prepared_settings(repository, tmp_path)
    (repository / "docs/guide.md").write_text("remove")
    _commit(repository, "one page")
    async with runtime_with_pipeline(tmp_path, connectors=settings) as runtime:
        service = ApplicationService(runtime)
        await service.connector_sync("guide", acquire_only=True)
        ingestion = await runtime.ingestion()
        with sync_scope.set(SyncScope()):
            resumed = await ingestion.sync("guide")
            assert resumed.complete
            (repository / "docs/guide.md").write_text("restore")
            _commit(repository, "two pages")
            newer = await service.connector_sync("guide")
            assert newer.watermark_advanced
            late = await ingestion.reconcile("guide", dry_run=False, max_delete_fraction=0.5)
            assert late.skipped
            assert await (await runtime.documents()).count_documents(source="guide") == 2


async def test_repeated_cancellation_waits_for_staging_io() -> None:
    import threading  # noqa: PLC0415

    from manicule.connectors.git_site_prepare import (  # noqa: PLC0415
        _offload,  # pyright: ignore[reportPrivateUsage] - exercise the cancellation boundary
    )

    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()

    def pending_write() -> None:
        loop.call_soon_threadsafe(started.set)
        release.wait(timeout=10)
        finished.set()

    task = asyncio.create_task(_offload(pending_write))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        for _ in range(3):
            task.cancel()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not task.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished.is_set()
