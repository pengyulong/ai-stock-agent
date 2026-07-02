#!/usr/bin/env python3
"""Offline replay for knowledge-base writeback utility scoring.

This script is read-only: it reads ``knowledge_base/kb_store.db`` and compares
legacy ``success_rating`` with a proposed multi-objective utility.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from knowledge_base.kb_writer import compute_writeback_success_rating


FEATURE_TAGS = (
    "returns_5d",
    "returns_10d",
    "returns_20d",
    "returns_60d",
    "momentum_5d",
    "momentum_20d",
    "momentum_60d",
    "volatility_20d",
    "volatility_60d",
    "ma5_bias",
    "ma10_bias",
    "ma20_bias",
    "ma60_bias",
    "vol_ratio",
    "amplitude",
    "amplitude_ma5",
    "share_chg_pct",
    "nav_premium",
    "north_money",
    "south_money",
)


@dataclass(frozen=True)
class WritebackRecord:
    queue_id: int
    parent_metrics: Dict[str, Any]
    child_metrics: Dict[str, Any]
    problem_codes: List[str]
    factor_category: str
    tags: List[str]
    context_before: str = ""
    improvement_action: str = ""
    improvement_result: str = ""
    entry_id: str | None = None


@dataclass(frozen=True)
class UtilityScore:
    final_utility: float
    old_success_rating: float
    components: Dict[str, float]
    bucket: str


@dataclass(frozen=True)
class ScoredRecord:
    record: WritebackRecord
    score: UtilityScore


@dataclass(frozen=True)
class KnowledgeCandidate:
    entry_id: str
    source: str
    factor_category: str
    success_rating: float
    context_before: str
    queue_id: int | None = None


@dataclass(frozen=True)
class PreviewItem:
    entry: KnowledgeCandidate
    record: WritebackRecord | None
    score: UtilityScore | None
    reason: str


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        result = float(value)
        if math.isnan(result) or math.isinf(result):
            return default
        return result
    except (TypeError, ValueError):
        return default


def metric(metrics: Dict[str, Any], name: str, default: float = 0.0) -> float:
    return safe_float(metrics.get(name), default)


def compute_old_success_rating(record: WritebackRecord) -> float:
    parent_score = metric(record.parent_metrics, "combined_score")
    child_score = metric(record.child_metrics, "combined_score")
    if parent_score <= 0:
        return 0.0
    improvement_ratio = (child_score - parent_score) / parent_score
    return clamp(improvement_ratio * 5.0)


def saturating_gain(value: float, scale: float) -> float:
    if value <= 0:
        return 0.0
    return clamp(math.log1p(value / scale) / math.log1p(1.0 / scale))


def absolute_quality(child_score: float) -> float:
    # Smoothly maps the current observed range. Scores near 0.25 remain weak,
    # 0.45 becomes useful, and 0.65+ approaches elite quality.
    return clamp((child_score - 0.15) / 0.50)


def progress_value(parent_score: float, child_score: float) -> float:
    abs_improvement = child_score - parent_score
    if abs_improvement <= 0:
        return 0.0
    relative = abs_improvement / max(parent_score, 0.20)
    absolute_component = saturating_gain(abs_improvement, 0.12)
    relative_component = saturating_gain(relative, 0.50)
    return clamp(0.65 * absolute_component + 0.35 * relative_component)


def robustness_value(parent_metrics: Dict[str, Any], child_metrics: Dict[str, Any]) -> float:
    child_calmar = metric(child_metrics, "avg_calmar")
    child_drawdown = metric(child_metrics, "worst_drawdown")
    child_folds = metric(child_metrics, "profitable_folds")
    child_consistency = metric(child_metrics, "consistency")

    calmar_score = clamp(child_calmar / 2.0)
    drawdown_score = clamp((child_drawdown + 0.30) / 0.20)
    folds_score = clamp(child_folds / 6.0)
    consistency_score = clamp(child_consistency)

    base = (
        0.35 * calmar_score
        + 0.30 * drawdown_score
        + 0.20 * folds_score
        + 0.15 * consistency_score
    )

    parent_calmar = metric(parent_metrics, "avg_calmar")
    parent_drawdown = metric(parent_metrics, "worst_drawdown")
    parent_folds = metric(parent_metrics, "profitable_folds")
    improvement_bonus = 0.0
    if child_calmar > parent_calmar:
        improvement_bonus += 0.04
    if child_drawdown > parent_drawdown:
        improvement_bonus += 0.04
    if child_folds > parent_folds:
        improvement_bonus += 0.04
    return clamp(base + improvement_bonus)


def novelty_value(record: WritebackRecord) -> float:
    feature_count = len([tag for tag in record.tags if tag in FEATURE_TAGS])
    has_gate = any(tag in record.tags for tag in ("soft_gate", "multi_factor"))
    category_bonus = 0.10 if record.factor_category not in {"composite", "flow_confirmation"} else 0.0
    return clamp(0.20 + 0.08 * min(feature_count, 6) + (0.12 if has_gate else 0.0) + category_bonus)


def stage_weights(child_score: float) -> Dict[str, float]:
    if child_score < 0.25:
        return {"absolute_quality": 0.35, "progress": 0.35, "robustness": 0.20, "novelty": 0.10}
    if child_score < 0.45:
        return {"absolute_quality": 0.40, "progress": 0.25, "robustness": 0.25, "novelty": 0.10}
    if child_score < 0.60:
        return {"absolute_quality": 0.45, "progress": 0.15, "robustness": 0.30, "novelty": 0.10}
    return {"absolute_quality": 0.45, "progress": 0.10, "robustness": 0.35, "novelty": 0.10}


def score_band(score: float) -> str:
    if score < 0.25:
        return "score_0_0.25"
    if score < 0.40:
        return "score_0.25_0.4"
    if score < 0.50:
        return "score_0.4_0.5"
    if score < 0.60:
        return "score_0.5_0.6"
    return "score_0.6_plus"


def descriptor_bucket(record: WritebackRecord) -> str:
    problem = record.problem_codes[0] if record.problem_codes else "NO_PROBLEM"
    features = [tag for tag in record.tags if tag in FEATURE_TAGS]
    feature_key = "+".join(sorted(features)[:3]) if features else "no_feature_tag"
    return "|".join(
        [
            record.factor_category or "unknown",
            problem,
            feature_key,
            score_band(metric(record.child_metrics, "combined_score")),
        ]
    )


def compute_new_utility(record: WritebackRecord) -> UtilityScore:
    child_score = metric(record.child_metrics, "combined_score")
    final_utility = compute_writeback_success_rating(
        record.parent_metrics,
        record.child_metrics,
        factor_category=record.factor_category,
        tags=record.tags,
    )
    components = {
        "absolute_quality": absolute_quality(child_score),
        "progress": progress_value(metric(record.parent_metrics, "combined_score"), child_score),
        "robustness": robustness_value(record.parent_metrics, record.child_metrics),
        "novelty": novelty_value(record),
    }

    return UtilityScore(
        final_utility=clamp(final_utility),
        old_success_rating=compute_old_success_rating(record),
        components=components,
        bucket=descriptor_bucket(record),
    )


def parse_json_field(value: Any, default: Any) -> Any:
    if not value:
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return default


def detect_category_from_code(code: str) -> str:
    code_lower = code.lower()
    if any(kw in code_lower for kw in ["share_chg_pct", "north_money", "south_money"]):
        return "flow_confirmation"
    if any(kw in code_lower for kw in ["nav_premium", "premium"]):
        return "premium_sentiment"
    if any(kw in code_lower for kw in ["ma5_bias", "ma10_bias", "ma20_bias", "ma60_bias"]):
        return "mean_reversion"
    if "momentum" in code_lower and any(kw in code_lower for kw in ["volatility", "amplitude"]):
        return "risk_adjusted_momentum"
    if any(kw in code_lower for kw in ["volatility", "amplitude", "vol_ratio"]):
        return "volatility_defensive"
    if all(kw in code_lower for kw in ["momentum_20d", "momentum_60d"]):
        return "multi_timeframe_momentum"
    if any(kw in code_lower for kw in ["momentum", "returns"]):
        return "momentum"
    if "+" in code_lower or "-" in code_lower or "*" in code_lower:
        return "composite"
    return "unknown"


def extract_tags_from_code(code: str) -> List[str]:
    code_lower = code.lower()
    tags = [tag for tag in FEATURE_TAGS if tag in code_lower]
    if "+" in code_lower or "-" in code_lower or "*" in code_lower:
        tags.append("multi_factor")
    if "max(" in code_lower or "min(" in code_lower:
        tags.append("soft_gate")
    return list(dict.fromkeys(tags))[:8]


def entry_id_from_search_text(search_text: str) -> str:
    return f"kb_{hashlib.md5(search_text.encode()).hexdigest()[:12]}"


def load_writeback_records(db_path: Path) -> List[WritebackRecord]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT id, parent_code, child_code, parent_metrics, child_metrics,
               problem_codes, summarized_knowledge
        FROM writeback_queue
        WHERE status = 'stored'
        ORDER BY id
        """
    ).fetchall()
    conn.close()

    records = []
    for row in rows:
        parent_metrics = parse_json_field(row["parent_metrics"], {})
        child_metrics = parse_json_field(row["child_metrics"], {})
        problem_codes = parse_json_field(row["problem_codes"], [])
        knowledge = parse_json_field(row["summarized_knowledge"], {})
        child_code = row["child_code"] or ""
        search_text = knowledge.get("search_text") or ""
        records.append(
            WritebackRecord(
                queue_id=int(row["id"]),
                parent_metrics=parent_metrics,
                child_metrics=child_metrics,
                problem_codes=problem_codes,
                factor_category=knowledge.get("factor_category") or detect_category_from_code(child_code),
                tags=knowledge.get("tags") or extract_tags_from_code(child_code),
                context_before=knowledge.get("context_before", ""),
                improvement_action=knowledge.get("improvement_action", ""),
                improvement_result=knowledge.get("improvement_result", ""),
                entry_id=entry_id_from_search_text(search_text) if search_text else None,
            )
        )
    return records


def load_active_candidates(db_path: Path) -> List[KnowledgeCandidate]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT id, source, factor_category, success_rating, context_before
        FROM knowledge_entries
        WHERE status = 'active'
        ORDER BY updated_at DESC
        """
    ).fetchall()
    conn.close()
    return [
        KnowledgeCandidate(
            entry_id=row["id"],
            source=row["source"],
            factor_category=row["factor_category"],
            success_rating=safe_float(row["success_rating"]),
            context_before=row["context_before"] or "",
        )
        for row in rows
    ]


def load_active_rerate_records(db_path: Path) -> List[ScoredRecord]:
    records = load_writeback_records(db_path)
    by_entry_id = {record.entry_id: record for record in records if record.entry_id}

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    active_rows = conn.execute(
        """
        SELECT id, success_rating
        FROM knowledge_entries
        WHERE status = 'active' AND source = 'evolution'
        ORDER BY success_rating DESC
        """
    ).fetchall()
    conn.close()

    scored = []
    for row in active_rows:
        record = by_entry_id.get(row["id"])
        if record is None:
            continue
        scored.append(ScoredRecord(record, compute_new_utility(record)))
    return scored


def bucket_values(values: Sequence[float], edges: Sequence[float]) -> Dict[str, int]:
    counts = Counter()
    for value in values:
        previous = 0.0
        placed = False
        for edge in edges:
            if value < edge:
                counts[f"{previous:.2f}-{edge:.2f}"] += 1
                placed = True
                break
            previous = edge
        if not placed:
            counts[f">={edges[-1]:.2f}"] += 1
    return dict(counts)


def score_records(records: Sequence[WritebackRecord]) -> List[ScoredRecord]:
    return [ScoredRecord(record, compute_new_utility(record)) for record in records]


def summarize_replay(records: Sequence[WritebackRecord], bucket_top_k: int = 3) -> Dict[str, Any]:
    scored = score_records(records)
    old_scores = [item.score.old_success_rating for item in scored]
    new_scores = [item.score.final_utility for item in scored]
    child_scores = [metric(item.record.child_metrics, "combined_score") for item in scored]

    by_bucket: Dict[str, List[ScoredRecord]] = defaultdict(list)
    for item in scored:
        by_bucket[item.score.bucket].append(item)

    kept_by_bucket = []
    for bucket, items in by_bucket.items():
        kept = sorted(items, key=lambda item: item.score.final_utility, reverse=True)[:bucket_top_k]
        kept_by_bucket.extend(kept)

    demotions = [
        item for item in scored
        if item.score.old_success_rating >= 0.95 and item.score.final_utility <= 0.65
    ]

    return {
        "total_records": len(scored),
        "old_full_score_count": sum(score >= 0.95 for score in old_scores),
        "new_high_utility_count": sum(score >= 0.80 for score in new_scores),
        "large_demotions_count": len(demotions),
        "bucket_count": len(by_bucket),
        "bucket_top_k_kept_count": len(kept_by_bucket),
        "old_distribution": bucket_values(old_scores, [0.2, 0.4, 0.6, 0.8, 0.95]),
        "new_distribution": bucket_values(new_scores, [0.2, 0.4, 0.6, 0.8, 0.95]),
        "child_score_distribution": bucket_values(child_scores, [0.25, 0.4, 0.5, 0.6]),
        "demotions": sorted(demotions, key=lambda item: item.score.old_success_rating - item.score.final_utility, reverse=True),
        "kept_by_bucket": sorted(kept_by_bucket, key=lambda item: item.score.final_utility, reverse=True),
    }


def preview_low_quality_candidates(
    records: Sequence[WritebackRecord],
    active_entries: Sequence[KnowledgeCandidate],
    bucket_top_k: int = 3,
    utility_threshold: float = 0.45,
) -> Dict[str, Any]:
    scored = score_records(records)
    by_entry_id = {item.record.entry_id: item for item in scored if item.record.entry_id}
    by_queue_id = {item.record.queue_id: item for item in scored}

    by_bucket: Dict[str, List[ScoredRecord]] = defaultdict(list)
    for item in scored:
        by_bucket[item.score.bucket].append(item)

    kept_entry_ids = set()
    kept_queue_ids = set()
    for items in by_bucket.values():
        for item in sorted(items, key=lambda candidate: candidate.score.final_utility, reverse=True)[:bucket_top_k]:
            kept_queue_ids.add(item.record.queue_id)
            if item.record.entry_id:
                kept_entry_ids.add(item.record.entry_id)

    candidates: List[PreviewItem] = []
    kept: List[PreviewItem] = []
    unlinked: List[PreviewItem] = []

    for entry in active_entries:
        if entry.source == "seed":
            kept.append(PreviewItem(entry, None, None, "seed_preserved"))
            continue
        if entry.source != "evolution":
            kept.append(PreviewItem(entry, None, None, "non_evolution_preserved"))
            continue

        item = by_entry_id.get(entry.entry_id)
        if item is None and entry.queue_id is not None:
            item = by_queue_id.get(entry.queue_id)
        if item is None:
            unlinked.append(PreviewItem(entry, None, None, "no_writeback_match"))
            continue

        is_bucket_elite = entry.entry_id in kept_entry_ids or (
            entry.queue_id is not None and entry.queue_id in kept_queue_ids
        )
        if is_bucket_elite:
            kept.append(PreviewItem(entry, item.record, item.score, "bucket_elite"))
        elif item.score.final_utility < utility_threshold:
            candidates.append(PreviewItem(entry, item.record, item.score, "low_utility_non_elite"))
        else:
            kept.append(PreviewItem(entry, item.record, item.score, "utility_above_threshold"))

    return {
        "active_total": len(active_entries),
        "candidate_count": len(candidates),
        "kept_count": len(kept),
        "unlinked_count": len(unlinked),
        "bucket_top_k": bucket_top_k,
        "utility_threshold": utility_threshold,
        "by_source": dict(Counter(item.entry.source for item in candidates)),
        "by_category": dict(Counter(item.entry.factor_category for item in candidates)),
        "candidates": sorted(candidates, key=lambda item: item.score.final_utility if item.score else 1.0),
        "kept": kept,
        "unlinked": unlinked,
    }


def backup_kb_files(root: Path, label: str) -> Dict[str, str]:
    backup_dir = root / "knowledge_base" / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    targets = [
        root / "knowledge_base" / "kb_store.db",
        root / "knowledge_base" / "kb_embeddings.npy",
        root / "knowledge_base" / "kb_embedding_ids.json",
    ]
    backups = {}
    for source in targets:
        if not source.exists():
            continue
        backup_path = backup_dir / f"{source.stem}_before_{label}_{stamp}{source.suffix}"
        shutil.copy2(source, backup_path)
        backups[source.name] = str(backup_path)
    return backups


def sync_active_embeddings(root: Path) -> Dict[str, Any]:
    db_path = root / "knowledge_base" / "kb_store.db"
    ids_path = root / "knowledge_base" / "kb_embedding_ids.json"
    emb_path = root / "knowledge_base" / "kb_embeddings.npy"
    conn = sqlite3.connect(db_path)
    active_ids = {row[0] for row in conn.execute("SELECT id FROM knowledge_entries WHERE status = 'active'")}
    conn.close()
    if not ids_path.exists() or not emb_path.exists():
        return {"remaining_active_ids": len(active_ids), "embedding_ids_after": 0, "missing_active_embeddings": len(active_ids), "extra_embeddings": 0, "zero_norm_count": None}
    embedding_ids = json.loads(ids_path.read_text(encoding="utf-8"))
    embeddings = np.load(emb_path)
    keep_indices = [index for index, entry_id in enumerate(embedding_ids) if entry_id in active_ids]
    kept_ids = [embedding_ids[index] for index in keep_indices]
    kept_embeddings = embeddings[keep_indices] if keep_indices else np.empty((0, embeddings.shape[1]), dtype=embeddings.dtype)
    np.save(emb_path, kept_embeddings)
    ids_path.write_text(json.dumps(kept_ids, ensure_ascii=False), encoding="utf-8")
    zero_norm_count = int((np.linalg.norm(kept_embeddings, axis=1) < 1e-12).sum()) if len(kept_embeddings) else 0
    return {
        "remaining_active_ids": len(active_ids),
        "embedding_ids_before": len(embedding_ids),
        "embedding_ids_after": len(kept_ids),
        "missing_active_embeddings": len(active_ids - set(kept_ids)),
        "extra_embeddings": len(set(kept_ids) - active_ids),
        "zero_norm_count": zero_norm_count,
    }


def apply_low_quality_cleanup(root: Path, preview: Dict[str, Any]) -> Dict[str, Any]:
    candidate_ids = [item.entry.entry_id for item in preview["candidates"]]
    backups = backup_kb_files(root, "low_quality_clean")
    if candidate_ids:
        db_path = root / "knowledge_base" / "kb_store.db"
        conn = sqlite3.connect(db_path)
        now = datetime.now().isoformat()
        conn.executemany(
            "UPDATE knowledge_entries SET status = 'deprecated', updated_at = ? WHERE id = ?",
            [(now, entry_id) for entry_id in candidate_ids],
        )
        conn.commit()
        conn.close()
    embedding_sync = sync_active_embeddings(root)
    return {
        "backups": backups,
        "deprecated_count": len(candidate_ids),
        "remaining_active_ids": embedding_sync["remaining_active_ids"],
        "embedding_sync": embedding_sync,
    }


def preview_active_rerate(db_path: Path) -> Dict[str, Any]:
    scored = load_active_rerate_records(db_path)
    old_scores = [item.score.old_success_rating for item in scored]
    new_scores = [item.score.final_utility for item in scored]
    child_scores = [metric(item.record.child_metrics, "combined_score") for item in scored]
    deltas = [new - old for old, new in zip(old_scores, new_scores)]
    return {
        "matched_active_evolution": len(scored),
        "old_distribution": bucket_values(old_scores, [0.2, 0.4, 0.6, 0.8, 0.95]),
        "new_distribution": bucket_values(new_scores, [0.2, 0.4, 0.6, 0.8, 0.95]),
        "child_score_distribution": bucket_values(child_scores, [0.25, 0.4, 0.5, 0.6]),
        "avg_delta": sum(deltas) / len(deltas) if deltas else 0.0,
        "max_demotions": sorted(scored, key=lambda item: item.score.final_utility - item.score.old_success_rating)[:12],
        "top_new": sorted(scored, key=lambda item: item.score.final_utility, reverse=True)[:12],
        "scored": scored,
    }


def apply_active_rerate(root: Path, preview: Dict[str, Any]) -> Dict[str, Any]:
    backups = backup_kb_files(root, "success_rating_rerate")
    scored = preview["scored"]
    db_path = root / "knowledge_base" / "kb_store.db"
    now = datetime.now().isoformat()
    conn = sqlite3.connect(db_path)
    conn.executemany(
        """
        UPDATE knowledge_entries
        SET success_rating = ?, updated_at = ?
        WHERE id = ? AND status = 'active' AND source = 'evolution'
        """,
        [(item.score.final_utility, now, item.record.entry_id) for item in scored if item.record.entry_id],
    )
    conn.commit()
    conn.close()
    return {"backups": backups, "rerated_count": len(scored)}


def print_active_rerate_preview(preview: Dict[str, Any], max_examples: int) -> None:
    print("# KB Active Success Rating Rerate Preview")
    print(f"matched_active_evolution: {preview['matched_active_evolution']}")
    print(f"old_distribution: {preview['old_distribution']}")
    print(f"new_distribution: {preview['new_distribution']}")
    print(f"child_score_distribution: {preview['child_score_distribution']}")
    print(f"avg_delta: {preview['avg_delta']:.4f}")

    print("\n## Max demotions")
    for item in preview["max_demotions"][:max_examples]:
        record = item.record
        print(
            f"{record.entry_id} old={item.score.old_success_rating:.3f} "
            f"new={item.score.final_utility:.3f} "
            f"child={metric(record.child_metrics, 'combined_score'):.3f} "
            f"bucket={item.score.bucket}"
        )
        print(f"  context={record.context_before[:150]}")

    print("\n## Top new ratings")
    for item in preview["top_new"][:max_examples]:
        record = item.record
        print(
            f"{record.entry_id} new={item.score.final_utility:.3f} "
            f"old={item.score.old_success_rating:.3f} "
            f"child={metric(record.child_metrics, 'combined_score'):.3f} "
            f"bucket={item.score.bucket}"
        )
        print(f"  context={record.context_before[:150]}")

    print("\nDRY_RUN: no database changes made.")


def print_low_quality_preview(preview: Dict[str, Any], max_examples: int) -> None:
    print("# KB Low Quality Preview")
    print(f"active_total: {preview['active_total']}")
    print(f"candidate_count: {preview['candidate_count']}")
    print(f"kept_count: {preview['kept_count']}")
    print(f"unlinked_count: {preview['unlinked_count']}")
    print(f"bucket_top_k: {preview['bucket_top_k']}")
    print(f"utility_threshold: {preview['utility_threshold']}")
    print(f"by_source: {preview['by_source']}")
    print(f"by_category: {preview['by_category']}")
    print("\n## Candidate samples")
    for item in preview["candidates"][:max_examples]:
        score = item.score
        record = item.record
        child_score = metric(record.child_metrics, "combined_score") if record else 0.0
        print(
            f"{item.entry.entry_id} reason={item.reason} utility={score.final_utility:.3f} "
            f"old={score.old_success_rating:.3f} child={child_score:.3f} "
            f"bucket={score.bucket}"
        )
        print(f"  context={item.entry.context_before[:160]}")
    print("\nDRY_RUN: no database changes made.")


def print_report(summary: Dict[str, Any], max_examples: int) -> None:
    print("# KB Utility Replay")
    print(f"total_records: {summary['total_records']}")
    print(f"old_full_score_count: {summary['old_full_score_count']}")
    print(f"new_high_utility_count: {summary['new_high_utility_count']}")
    print(f"large_demotions_count: {summary['large_demotions_count']}")
    print(f"bucket_count: {summary['bucket_count']}")
    print(f"bucket_top_k_kept_count: {summary['bucket_top_k_kept_count']}")
    print(f"old_distribution: {summary['old_distribution']}")
    print(f"new_distribution: {summary['new_distribution']}")
    print(f"child_score_distribution: {summary['child_score_distribution']}")

    print("\n## Largest demotions")
    for item in summary["demotions"][:max_examples]:
        record = item.record
        child_score = metric(record.child_metrics, "combined_score")
        parent_score = metric(record.parent_metrics, "combined_score")
        print(
            f"queue={record.queue_id} old={item.score.old_success_rating:.3f} "
            f"new={item.score.final_utility:.3f} parent={parent_score:.3f} "
            f"child={child_score:.3f} bucket={item.score.bucket}"
        )
        print(f"  components={{{', '.join(f'{k}: {v:.3f}' for k, v in item.score.components.items())}}}")
        if record.context_before:
            print(f"  context={record.context_before[:140]}")

    print("\n## Top kept by descriptor bucket")
    for item in summary["kept_by_bucket"][:max_examples]:
        record = item.record
        child_score = metric(record.child_metrics, "combined_score")
        print(
            f"queue={record.queue_id} utility={item.score.final_utility:.3f} "
            f"child={child_score:.3f} bucket={item.score.bucket}"
        )
        if record.context_before:
            print(f"  context={record.context_before[:140]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay KB writeback utility scoring without modifying the database.")
    parser.add_argument("--db", default="knowledge_base/kb_store.db", help="Path to kb_store.db")
    parser.add_argument("--bucket-top-k", type=int, default=3, help="How many records to keep per descriptor bucket")
    parser.add_argument("--max-examples", type=int, default=12, help="Number of examples to print")
    parser.add_argument("--low-quality-preview", action="store_true", help="Preview low-quality active evolution entries without modifying DB")
    parser.add_argument("--apply-low-quality", action="store_true", help="Back up DB files, deprecate low-quality candidates, and sync embeddings")
    parser.add_argument("--rerate-active-preview", action="store_true", help="Preview recomputing success_rating for active evolution entries")
    parser.add_argument("--apply-rerate-active", action="store_true", help="Back up DB files and recompute success_rating for active evolution entries")
    parser.add_argument("--utility-threshold", type=float, default=0.45, help="Utility threshold for low-quality preview")
    args = parser.parse_args()

    db_path = Path(args.db)
    records = load_writeback_records(db_path)
    if args.rerate_active_preview or args.apply_rerate_active:
        preview = preview_active_rerate(db_path)
        print_active_rerate_preview(preview, max_examples=args.max_examples)
        if args.apply_rerate_active:
            result = apply_active_rerate(Path.cwd(), preview)
            print("\n# Applied active success_rating rerate")
            print(f"backups: {result['backups']}")
            print(f"rerated_count: {result['rerated_count']}")
        return

    if args.low_quality_preview or args.apply_low_quality:
        active_entries = load_active_candidates(db_path)
        preview = preview_low_quality_candidates(
            records,
            active_entries,
            bucket_top_k=args.bucket_top_k,
            utility_threshold=args.utility_threshold,
        )
        print_low_quality_preview(preview, max_examples=args.max_examples)
        if args.apply_low_quality:
            result = apply_low_quality_cleanup(Path.cwd(), preview)
            print("\n# Applied low-quality cleanup")
            print(f"backups: {result['backups']}")
            print(f"deprecated_count: {result['deprecated_count']}")
            print(f"remaining_active_ids: {result['remaining_active_ids']}")
            print(f"embedding_sync: {result['embedding_sync']}")
        return

    summary = summarize_replay(records, bucket_top_k=args.bucket_top_k)
    print_report(summary, max_examples=args.max_examples)


if __name__ == "__main__":
    main()
