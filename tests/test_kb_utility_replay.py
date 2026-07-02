import json
import sqlite3
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from replay_kb_utility import (
    KnowledgeCandidate,
    WritebackRecord,
    apply_low_quality_cleanup,
    compute_new_utility,
    compute_old_success_rating,
    descriptor_bucket,
    preview_low_quality_candidates,
    summarize_replay,
)


def make_record(parent_score, child_score, **child_overrides):
    parent_metrics = {
        "combined_score": parent_score,
        "avg_calmar": 0.5,
        "worst_drawdown": -0.22,
        "profitable_folds": 3,
        "consistency": 0.4,
    }
    child_metrics = {
        "combined_score": child_score,
        "avg_calmar": child_overrides.get("avg_calmar", 0.8),
        "worst_drawdown": child_overrides.get("worst_drawdown", -0.20),
        "profitable_folds": child_overrides.get("profitable_folds", 4),
        "consistency": child_overrides.get("consistency", 0.5),
    }
    return WritebackRecord(
        queue_id=child_overrides.get("queue_id", 1),
        parent_metrics=parent_metrics,
        child_metrics=child_metrics,
        problem_codes=["LOW_SCORE"],
        factor_category=child_overrides.get("factor_category", "risk_adjusted_momentum"),
        tags=child_overrides.get("tags", ["momentum_20d", "volatility_20d"]),
        context_before="父代低分",
        improvement_action="增加风险调整动量",
        improvement_result="改善综合评分",
    )


def test_old_success_rating_over_rewards_low_absolute_score_large_relative_gain():
    record = make_record(0.02, 0.24)

    assert compute_old_success_rating(record) == 1.0
    assert compute_new_utility(record).final_utility < 0.55


def test_new_utility_rewards_high_quality_and_robust_improvement():
    weak_record = make_record(0.16, 0.21, avg_calmar=0.6, worst_drawdown=-0.24, profitable_folds=3)
    strong_record = make_record(0.47, 0.65, avg_calmar=1.5, worst_drawdown=-0.15, profitable_folds=4)

    weak = compute_new_utility(weak_record)
    strong = compute_new_utility(strong_record)

    assert strong.final_utility > weak.final_utility
    assert strong.components["absolute_quality"] > weak.components["absolute_quality"]
    assert strong.components["robustness"] > weak.components["robustness"]


def test_descriptor_bucket_groups_by_category_problem_features_and_score_band():
    record = make_record(0.31, 0.46, tags=["momentum_60d", "volatility_60d", "amplitude"])

    assert descriptor_bucket(record) == "risk_adjusted_momentum|LOW_SCORE|amplitude+momentum_60d+volatility_60d|score_0.4_0.5"


def test_summarize_replay_reports_demotions_and_bucket_elites():
    records = [
        make_record(0.02, 0.24),
        make_record(0.16, 0.31, avg_calmar=0.6, worst_drawdown=-0.24, profitable_folds=3),
        make_record(0.47, 0.65, avg_calmar=1.5, worst_drawdown=-0.15, profitable_folds=4),
    ]

    summary = summarize_replay(records, bucket_top_k=1)

    assert summary["total_records"] == 3
    assert summary["old_full_score_count"] == 3
    assert summary["large_demotions_count"] >= 2
    assert summary["bucket_count"] == 3


def test_preview_low_quality_candidates_keeps_seed_and_bucket_elites():
    low = make_record(0.02, 0.24, queue_id=1)
    low_same_bucket = make_record(0.03, 0.23, queue_id=2)
    elite_same_bucket = make_record(0.04, 0.24, avg_calmar=1.2, worst_drawdown=-0.16, profitable_folds=4, queue_id=3)
    high = make_record(0.47, 0.65, avg_calmar=1.5, worst_drawdown=-0.15, profitable_folds=4, queue_id=4)
    records = [low, low_same_bucket, elite_same_bucket, high]
    active_entries = [
        KnowledgeCandidate("seed_keep", "seed", "risk_adjusted_momentum", 0.8, "seed context"),
        KnowledgeCandidate("evo_low", "evolution", "risk_adjusted_momentum", 1.0, "low context", queue_id=1),
        KnowledgeCandidate("evo_low_same_bucket", "evolution", "risk_adjusted_momentum", 1.0, "low2 context", queue_id=2),
        KnowledgeCandidate("evo_elite_same_bucket", "evolution", "risk_adjusted_momentum", 1.0, "elite context", queue_id=3),
        KnowledgeCandidate("evo_high", "evolution", "risk_adjusted_momentum", 1.0, "high context", queue_id=4),
    ]

    preview = preview_low_quality_candidates(records, active_entries, bucket_top_k=1, utility_threshold=0.45)

    candidate_ids = {item.entry.entry_id for item in preview["candidates"]}
    kept_ids = {item.entry.entry_id for item in preview["kept"]}
    assert "seed_keep" not in candidate_ids
    assert "evo_low" in candidate_ids or "evo_low_same_bucket" in candidate_ids
    assert "evo_elite_same_bucket" in kept_ids
    assert "evo_high" in kept_ids


def test_apply_low_quality_cleanup_deprecates_candidates_and_syncs_embeddings(tmp_path):
    root = tmp_path
    kb_dir = root / "knowledge_base"
    kb_dir.mkdir()
    backups_dir = kb_dir / "backups"
    backups_dir.mkdir()
    db_path = kb_dir / "kb_store.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE knowledge_entries (
            id TEXT PRIMARY KEY,
            source TEXT,
            factor_category TEXT,
            success_rating REAL,
            context_before TEXT,
            status TEXT,
            updated_at TEXT
        )
        """
    )
    conn.executemany(
        "INSERT INTO knowledge_entries VALUES (?, ?, ?, ?, ?, 'active', '')",
        [
            ("seed_keep", "seed", "risk_adjusted_momentum", 0.8, "seed"),
            ("evo_low", "evolution", "risk_adjusted_momentum", 1.0, "low"),
            ("evo_elite", "evolution", "risk_adjusted_momentum", 1.0, "elite"),
        ],
    )
    conn.commit()
    conn.close()
    np.save(kb_dir / "kb_embeddings.npy", np.arange(9, dtype=np.float32).reshape(3, 3))
    (kb_dir / "kb_embedding_ids.json").write_text(json.dumps(["seed_keep", "evo_low", "evo_elite"]), encoding="utf-8")

    low = make_record(0.20, 0.24, avg_calmar=0.55, worst_drawdown=-0.24, profitable_folds=3, queue_id=1)
    elite = make_record(0.04, 0.24, avg_calmar=1.2, worst_drawdown=-0.16, profitable_folds=4, queue_id=2)
    entries = [
        KnowledgeCandidate("seed_keep", "seed", "risk_adjusted_momentum", 0.8, "seed"),
        KnowledgeCandidate("evo_low", "evolution", "risk_adjusted_momentum", 1.0, "low", queue_id=1),
        KnowledgeCandidate("evo_elite", "evolution", "risk_adjusted_momentum", 1.0, "elite", queue_id=2),
    ]
    preview = preview_low_quality_candidates([low, elite], entries, bucket_top_k=1, utility_threshold=0.45)
    assert {item.entry.entry_id for item in preview["candidates"]} == {"evo_low"}

    result = apply_low_quality_cleanup(root, preview)

    conn = sqlite3.connect(db_path)
    statuses = dict(conn.execute("SELECT id, status FROM knowledge_entries"))
    conn.close()
    assert statuses == {"seed_keep": "active", "evo_low": "deprecated", "evo_elite": "active"}
    assert result["deprecated_count"] == 1
    assert result["remaining_active_ids"] == 2
    assert result["embedding_sync"]["missing_active_embeddings"] == 0
    assert result["embedding_sync"]["extra_embeddings"] == 0
    assert len(list(backups_dir.glob("*_before_low_quality_clean_*"))) == 3
