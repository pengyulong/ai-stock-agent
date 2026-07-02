#!/usr/bin/env python3
"""Rebuild KB embeddings for all active knowledge entries."""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml

from knowledge_base.kb_embedder import KBEmbedder


TEXT_FIELDS = (
    "search_text",
    "context_before",
    "improvement_action",
    "improvement_result",
    "tags",
)


def load_config(root: Path) -> Dict[str, Any]:
    config_path = root / "config.yaml"
    if not config_path.exists():
        return {}
    return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}


def load_active_entries(db_path: Path) -> List[Dict[str, Any]]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = [
        dict(row)
        for row in conn.execute(
            """
            SELECT *
            FROM knowledge_entries
            WHERE status = 'active'
            ORDER BY source, factor_category, id
            """
        )
    ]
    conn.close()
    return rows


def entry_text(entry: Dict[str, Any]) -> str:
    return "\n".join(str(entry.get(field) or "") for field in TEXT_FIELDS)[:2000]


def backup_files(root: Path) -> Dict[str, str]:
    backup_dir = root / "knowledge_base" / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backups = {}
    for source in (
        root / "knowledge_base" / "kb_store.db",
        root / "knowledge_base" / "kb_embeddings.npy",
        root / "knowledge_base" / "kb_embedding_ids.json",
    ):
        if not source.exists():
            continue
        target = backup_dir / f"{source.stem}_before_embedding_rebuild_{stamp}{source.suffix}"
        shutil.copy2(source, target)
        backups[source.name] = str(target)
    return backups


def write_embeddings(root: Path, entry_ids: List[str], embeddings: np.ndarray) -> Dict[str, Any]:
    emb_path = root / "knowledge_base" / "kb_embeddings.npy"
    ids_path = root / "knowledge_base" / "kb_embedding_ids.json"
    np.save(emb_path, embeddings)
    ids_path.write_text(json.dumps(entry_ids, ensure_ascii=False), encoding="utf-8")
    zero_norm_count = int((np.linalg.norm(embeddings, axis=1) < 1e-12).sum()) if len(embeddings) else 0
    return {
        "embedding_ids": len(entry_ids),
        "embedding_shape": tuple(embeddings.shape),
        "zero_norm_count": zero_norm_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild active KB embeddings.")
    parser.add_argument("--root", default=".", help="Project root")
    parser.add_argument("--apply", action="store_true", help="Write rebuilt embeddings")
    parser.add_argument("--batch-size", type=int, default=20)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    config = load_config(root)
    kb_config = config.get("knowledge_base", {})
    db_path = root / kb_config.get("db_path", "knowledge_base/kb_store.db")
    entries = load_active_entries(db_path)
    texts = [entry_text(entry) for entry in entries]
    entry_ids = [entry["id"] for entry in entries]

    print("# KB Embedding Rebuild")
    print(f"active_entries: {len(entries)}")
    print(f"db_path: {db_path}")
    print(f"local_embedding_url: {kb_config.get('embedding_local_url', '')}")
    print(f"embedding_model: {kb_config.get('embedding_model', '')}")

    if not args.apply:
        print("DRY_RUN: no embeddings generated. Re-run with --apply to rebuild.")
        return

    backups = backup_files(root)
    embedder = KBEmbedder(
        model=kb_config.get("embedding_model", "text-embedding-3-small"),
        dim=int(kb_config.get("embedding_dim", 1536)),
        batch_size=args.batch_size,
        local_embedding_url=kb_config.get("embedding_local_url") or None,
        api_key=kb_config.get("embedding_api_key") or None,
        base_url=kb_config.get("embedding_base_url") or None,
    )
    embeddings = embedder.embed_texts(texts)
    if len(embeddings) != len(entry_ids):
        raise RuntimeError(f"Embedding count mismatch: {len(embeddings)} vs {len(entry_ids)}")
    result = write_embeddings(root, entry_ids, embeddings)

    print("\n# Applied")
    print(f"backups: {backups}")
    print(f"result: {result}")


if __name__ == "__main__":
    main()
