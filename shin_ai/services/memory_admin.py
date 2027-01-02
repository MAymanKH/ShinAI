"""Offline memory recovery, backup and Qdrant maintenance."""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
from contextlib import closing
from itertools import batched
from pathlib import Path

from shin_ai.services.chroma_recovery import import_chroma
from shin_ai.services.embeddings import close_embedding_service
from shin_ai.services.memory_index import QdrantIndex, index_batch
from shin_ai.settings import get_settings
from shin_ai.utils.db import MemoryArchive, get_archive
from shin_ai.utils.identity_links import (
    VALID_PLATFORMS,
    link_identity,
    list_identity_links,
    normalize_identity,
    unlink_identity,
)


def backup(archive: MemoryArchive, destination: Path) -> None:
    if not archive.path.is_file():
        raise FileNotFoundError(archive.path)
    destination.touch(mode=0o600, exist_ok=False)
    try:
        with archive.connect() as db, closing(sqlite3.connect(destination)) as copy:
            db.backup(copy)
            if copy.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError("Archive backup failed validation")
    except BaseException:
        destination.unlink(missing_ok=True)
        raise


async def sync(
    archive: MemoryArchive,
    index: QdrantIndex,
    *,
    rebuild: bool = False,
    reembed: bool = False,
    force: bool = False,
) -> dict:
    if reembed:
        if archive.needs_reembed(force=force):
            await index.ensure_fresh_collection(archive.spec)
            archive.reset_embeddings(force=force)
    else:
        archive.indexed_dimension()
        if rebuild:
            archive.requeue()
    completed = 0
    while count := await index_batch(archive, index):
        completed += count
        if completed % 12800 == 0:
            print(f"Indexed {completed} memories", flush=True)
    return archive.status()


async def verify(archive: MemoryArchive, index: QdrantIndex) -> dict:
    dimension = archive.indexed_dimension()
    status = archive.status()
    if status["pending"] or status["vectors"] != status["total"]:
        raise ValueError("Pending or missing vectors. Finish sync before verifying.")
    with archive.connect() as db:
        if status["total"] and (
            not dimension
            or db.execute(
                "SELECT 1 FROM vectors WHERE length(vector) != ? LIMIT 1", (dimension * 4,)
            ).fetchone()
        ):
            raise ValueError("Invalid archive vector dimensions")
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("Archive SQLite quick_check failed")
        await index.verify_collection(dimension, status["total"], spec=archive.spec)
        ids = (row[0] for row in db.execute("SELECT id FROM memories JOIN vectors USING(id)"))
        verified = 0
        for group in batched(ids, 512):
            await index.verify_ids(list(group))
            verified += len(group)
        if verified != status["total"]:
            raise ValueError("Archive and vector IDs differ")
    return {**status, "verified": verified}


async def _maintain(archive, command, *, force: bool = False):
    settings = get_settings()
    index = QdrantIndex(settings.memory)
    try:
        async with index.client:
            if command == "verify":
                return await verify(archive, index)
            return await sync(
                archive,
                index,
                rebuild=command == "rebuild",
                reembed=command == "reembed",
                force=force,
            )
    finally:
        await close_embedding_service()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    recover = commands.add_parser(
        "import-chroma", help="Import chat_memories from a stopped Chroma directory"
    )
    recover.add_argument("source", type=Path)
    recover.add_argument(
        "--dry-run", action="store_true", help="Inspect the source without writing the archive"
    )
    recover.add_argument(
        "--reembed-all", action="store_true", help="Use SQLite documents only, ignoring all old vectors"
    )
    recover.add_argument(
        "--source-model",
        default=None,
        help="Explicitly declare the Chroma source model when reusing vectors from a non-default model",
    )
    commands.add_parser("status", help="Show local counts without connecting to Qdrant")
    commands.add_parser("backup", help="Make a consistent, verified SQLite backup").add_argument(
        "destination", type=Path
    )
    commands.add_parser("sync", help="Index pending rows, embedding missing vectors")
    commands.add_parser("rebuild", help="Requeue all rows and upsert from the local archive")
    reembed_cmd = commands.add_parser(
        "reembed",
        help="Clear cached vectors when switching embedding models, truncation, or prompts and re-index into a fresh collection",
    )
    reembed_cmd.add_argument(
        "--force",
        action="store_true",
        help="Clear and recompute vectors even if the archive already records the active embedding spec",
    )
    commands.add_parser("verify", help="Check SQLite and verify every local ID in Qdrant")
    identities_cmd = commands.add_parser("identities", help="List persisted account identity links")
    identities_cmd.add_argument(
        "--platform",
        choices=sorted(VALID_PLATFORMS),
        default=None,
        help="Filter links to one platform",
    )
    link_cmd = commands.add_parser(
        "link-identity",
        help="Explicitly link a verified alias account ID to a canonical account ID",
    )
    link_cmd.add_argument("platform", choices=sorted(VALID_PLATFORMS))
    link_cmd.add_argument("alias_id")
    link_cmd.add_argument("canonical_id")
    unlink_cmd = commands.add_parser(
        "unlink-identity",
        help="Remove a persisted alias account link",
    )
    unlink_cmd.add_argument("platform", choices=sorted(VALID_PLATFORMS))
    unlink_cmd.add_argument("alias_id")
    args = parser.parse_args()
    archive = get_archive()
    if args.command == "import-chroma":
        result = import_chroma(
            args.source,
            archive,
            dry_run=args.dry_run,
            reembed_all=args.reembed_all,
            source_model=args.source_model,
        )
    elif not archive.path.is_file():
        parser.error(f"No memory archive at {archive.path}")
    elif args.command == "backup":
        backup(archive, args.destination)
        result = {"backup": str(args.destination)}
    elif args.command == "status":
        result = archive.status()
    elif args.command == "identities":
        links = list_identity_links(platform=args.platform, archive=archive)
        result = {"links": links, "count": len(links)}
    elif args.command == "link-identity":
        try:
            result = link_identity(
                args.platform,
                args.alias_id,
                args.canonical_id,
                source="manual",
                archive=archive,
            )
        except ValueError as error:
            parser.error(str(error))
    elif args.command == "unlink-identity":
        try:
            unlinked = unlink_identity(args.platform, args.alias_id, archive=archive)
        except ValueError as error:
            parser.error(str(error))
        result = {
            "platform": args.platform,
            "alias_id": normalize_identity(args.platform, args.alias_id),
            "unlinked": unlinked,
        }
    else:
        result = asyncio.run(_maintain(archive, args.command, force=getattr(args, "force", False)))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
