"""Real local storage, discovery and retrieval with deterministic test embeddings."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from manicule.app.runtime import Runtime
from manicule.config.settings import ConnectorSettings, IngestSettings, Settings
from manicule.container import keys
from manicule.plugins.registry import discover
from tests.fakes import HashEmbedder
from tests.ingest.fakes import BlockChunker

if TYPE_CHECKING:
    from pathlib import Path


def runtime_with_pipeline(
    environment: Path,
    *,
    detect_on_ingest: bool = True,
    retain_source_bytes: bool = True,
    workspace: str = "default",
    embedder: Any | None = None,
    connectors: dict[str, ConnectorSettings] | None = None,
    ingest: IngestSettings | None = None,
) -> Runtime:
    """A runtime whose ``pipeline()`` can actually be resolved.

    Both components are bound rather than stubbed past. The chunker is the reason: a real one
    counts tokens with a stand-in vocabulary until an embedder is bound, and ingest refuses a
    provisional fingerprint outright — correctly, and unhelpfully for a test about a different
    fingerprint entirely. Binding a chunker whose boundaries are already measured lets the
    pipeline build so that what it stamps can be read off it.
    """
    found = discover()
    bound = found.registry.bind("test")
    # Named ``local`` rather than something invented: provider names are what the credential
    # policy reads, and anything outside the keyless set is required to carry an API key.
    selected_embedder = HashEmbedder() if embedder is None else embedder
    bound.add(keys.EMBEDDER.named("local"), lambda _: selected_embedder)
    bound.add(keys.CHUNKER.named("block"), lambda _: BlockChunker())
    settings = Settings(
        data_dir=environment / "data",
        workspace=workspace,
        connectors=connectors or {},
        ingest=ingest or IngestSettings(),
        embedding={"provider": "local"},  # pyright: ignore[reportArgumentType]
        storage={"retain_source_bytes": retain_source_bytes},  # pyright: ignore[reportArgumentType]
        rag={  # pyright: ignore[reportArgumentType]
            "chunker": "block",
            "glossary": {"detect_on_ingest": detect_on_ingest},
        },
    )
    return Runtime(settings, discovery=found)
