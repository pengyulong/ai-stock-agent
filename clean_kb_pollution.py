#!/usr/bin/env python3
"""Clean polluted active knowledge entries from the ETF factor knowledge base.

Default mode is dry-run. Use --apply to back up files, mark polluted active
entries as deprecated, and sync embeddings to active entries.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

POLLUTION_TERMS = (
    "compute_strategy",
    "target_weights",
    "current_holdings",
    "entry_prices",
    "Top-K",
    "top_k",
    "STOP_LOSS",
    "force_rebalance",
    "rebalance",
    "train_rank_ic_mean",
    "train_rank_ic_ir",
    "val_rank_ic_mean",
    "train_IC",
    "val_IC",
    "train_IR",
    "止损",
    "仓位",
    "权重",
    "调仓",
    "现金",
    "熊市",
    "牛市",
    "震荡市",
    "结构市",
    "固定年份",
)

TEXT_FIELDS = (
    "search_text",
    "context_before",
    "improvement_action",
    "improvement_result",
    "code_example",
    "tags",
)

TEMPLATE_NOISE_TERMS = (
    "修改 compute_factor(features) 因子表达",
    "微调 compute_factor(features) 因子表达",
    "新增/调整以下关键部分",
)

CHILD_SCORE_PATTERNS = (
    re.compile(r"combined_score\s*(?:from|从)?\s*([0-9.]+)\s*(?:→|->|to|提升至|至)\s*([0-9.]+)"),
    re.compile(r"combined_score(?:提升|[^0-9]{0,10})至\s*([0-9.]+)"),
)


def load_active_entries(db_path: Path) -> List[Dict[str, Any]]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = [
        dict(row)
        for row in conn.execute(
            """
            SELECT ke.*, ka.total_applications, ka.application_successes, ka.quality_score
            FROM knowledge_entries ke
            LEFT JOIN knowledge_analytics ka ON ke.id = ka.entry_id
            WHERE ke.status = 'active'
            """
        )
    ]
    conn.close()
    return rows


def combined_text(entry: Dict[str, Any]) -> str:
    return "\n".join(str(entry.get(field) or "") for field in TEXT_FIELDS)


def parse_child_score(entry: Dict[str, Any]) -> float | None:
    text = " ".join(str(entry.get(field) or "") for field in ("improvement_result", "search_text"))
    for index, pattern in enumerate(CHILD_SCORE_PATTERNS):
        match = pattern.search(text)
        if not match:
            continue
        try:
            return float(match.group(2 if index == 0 else 1))
        except ValueError:
            return None
    return None


def find_polluted(
    entries: List[Dict[str, Any]],
    *,
    include_seed: bool,
    min_inflated_rating: float,
    max_inflated_child_score: float,
) -> List[Tuple[Dict[str, Any], List[str]]]:
    matches = []
    for entry in entries:
        if entry.get("source") == "seed" and not include_seed:
            continue

        combined = combined_text(entry)
        hits = [f"term:{term}" for term in POLLUTION_TERMS if term in combined]

        if entry.get("source") != "seed":
            if any(term in combined for term in TEMPLATE_NOISE_TERMS):
                hits.append("template_diff_noise")

            child_score = parse_child_score(entry)
            success_rating = float(entry.get("success_rating") or 0.0)
            if (
                child_score is not None
                and success_rating >= min_inflated_rating
                and child_score < max_inflated_child_score
            ):
                hits.append(f"inflated_relative_gain_child_score<{max_inflated_child_score:g}")

        if hits:
            matches.append((entry, hits))
    return matches


def backup_files(root: Path) -> Dict[str, str]:
    backup_dir = root / "knowledge_base" / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    files = {
        "db": root / "knowledge_base" / "kb_store.db",
        "embeddings": root / "knowledge_base" / "kb_embeddings.npy",
        "embedding_ids": root / "knowledge_base" / "kb_embedding_ids.json",
    }
    backups = {}
    for name, source in files.items():
        if not source.exists():
            continue
        target = backup_dir / f"{source.stem}_before_pollution_clean_{stamp}{source.suffix}"
        shutil.copy2(source, target)
        backups[name] = str(target)
    return backups


def mark_deprecated(db_path: Path, entry_ids: List[str]) -> None:
    if not entry_ids:
        return
    conn = sqlite3.connect(db_path)
    now = datetime.now().isoformat()
    conn.executemany(
        "UPDATE knowledge_entries SET status = 'deprecated', updated_at = ? WHERE id = ?",
        [(now, entry_id) for entry_id in entry_ids],
    )
    conn.commit()
    conn.close()


def sync_embeddings(root: Path) -> Dict[str, Any]:
    db_path = root / "knowledge_base" / "kb_store.db"
    ids_path = root / "knowledge_base" / "kb_embedding_ids.json"
    emb_path = root / "knowledge_base" / "kb_embeddings.npy"

    conn = sqlite3.connect(db_path)
    active_ids = {row[0] for row in conn.execute("SELECT id FROM knowledge_entries WHERE status = 'active'")}
    conn.close()

    if not ids_path.exists() or not emb_path.exists():
        return {"active_ids": len(active_ids), "embedding_ids": 0, "kept": 0, "zero_norm_count": None}

    embedding_ids = json.loads(ids_path.read_text())
    embeddings = np.load(emb_path)
    keep_indices = [index for index, entry_id in enumerate(embedding_ids) if entry_id in active_ids]
    kept_ids = [embedding_ids[index] for index in keep_indices]
    kept_embeddings = embeddings[keep_indices] if keep_indices else np.empty((0, embeddings.shape[1]), dtype=embeddings.dtype)

    np.save(emb_path, kept_embeddings)
    ids_path.write_text(json.dumps(kept_ids, ensure_ascii=False), encoding="utf-8")

    zero_norm_count = int((np.linalg.norm(kept_embeddings, axis=1) < 1e-12).sum()) if len(kept_embeddings) else 0
    return {
        "active_ids": len(active_ids),
        "embedding_ids_before": len(embedding_ids),
        "embedding_ids_after": len(kept_ids),
        "kept": len(keep_indices),
        "missing_active_embeddings": len(active_ids - set(kept_ids)),
        "extra_embeddings": len(set(kept_ids) - active_ids),
        "zero_norm_count": zero_norm_count,
    }


def print_report(active_count: int, matches: List[Tuple[Dict[str, Any], List[str]]], max_examples: int) -> None:
    print("# KB Pollution Clean Preview")
    print(f"active_total: {active_count}")
    print(f"polluted_matches: {len(matches)}")
    print(f"by_source: {dict(Counter(entry['source'] for entry, _ in matches))}")
    print(f"by_category: {dict(Counter(entry['factor_category'] for entry, _ in matches))}")
    term_counts = Counter(term for _, hits in matches for term in hits)
    print(f"term_counts: {dict(term_counts.most_common())}")
    child_scores = [parse_child_score(entry) for entry, _ in matches]
    parsed_child_scores = [score for score in child_scores if score is not None]
    if parsed_child_scores:
        print(
            "parsed_child_score: "
            f"min={min(parsed_child_scores):.3f}, "
            f"median={sorted(parsed_child_scores)[len(parsed_child_scores) // 2]:.3f}, "
            f"max={max(parsed_child_scores):.3f}, "
            f"count={len(parsed_child_scores)}"
        )
    print("\n## Samples")
    for entry, hits in matches[:max_examples]:
        print(
            f"{entry['id']} source={entry['source']} category={entry['factor_category']} "
            f"rating={entry['success_rating']} child_score={parse_child_score(entry)} hits={hits}"
        )
        print(f"  context={str(entry.get('context_before') or '')[:160]}")
        print(f"  action={str(entry.get('improvement_action') or '')[:160]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Dry-run or apply KB pollution cleanup.")
    parser.add_argument("--root", default=".", help="Project root")
    parser.add_argument("--apply", action="store_true", help="Back up files and mark polluted active entries as deprecated")
    parser.add_argument("--max-examples", type=int, default=20)
    parser.add_argument("--include-seed", action="store_true", help="Also clean polluted seed entries")
    parser.add_argument("--min-inflated-rating", type=float, default=0.95)
    parser.add_argument("--max-inflated-child-score", type=float, default=0.45)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    db_path = root / "knowledge_base" / "kb_store.db"
    active_entries = load_active_entries(db_path)
    matches = find_polluted(
        active_entries,
        include_seed=args.include_seed,
        min_inflated_rating=args.min_inflated_rating,
        max_inflated_child_score=args.max_inflated_child_score,
    )
    print_report(len(active_entries), matches, args.max_examples)

    if not args.apply:
        print("\nDRY_RUN: no database changes made. Re-run with --apply to clean.")
        return

    backups = backup_files(root)
    mark_deprecated(db_path, [entry["id"] for entry, _ in matches])
    sync_result = sync_embeddings(root)

    remaining = find_polluted(
        load_active_entries(db_path),
        include_seed=args.include_seed,
        min_inflated_rating=args.min_inflated_rating,
        max_inflated_child_score=args.max_inflated_child_score,
    )
    print("\n# Applied")
    print(f"backups: {backups}")
    print(f"deprecated_count: {len(matches)}")
    print(f"remaining_polluted_active: {len(remaining)}")
    print(f"embedding_sync: {sync_result}")


if __name__ == "__main__":
    main()
