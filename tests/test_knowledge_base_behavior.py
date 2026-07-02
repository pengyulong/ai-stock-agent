import json
import logging
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


ALLOWED_FEATURES = {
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
    "vol_momentum_5d",
    "vol_ma5_ratio",
    "amplitude",
    "amplitude_ma5",
    "upper_shadow_ratio",
    "lower_shadow_ratio",
    "body_ratio",
    "close_position",
    "gap",
    "bullish_ratio_5d",
    "bullish_ratio_20d",
    "share_chg_pct",
    "nav_premium",
    "north_money",
    "south_money",
}

ALLOWED_CATEGORIES = {
    "momentum",
    "risk_adjusted_momentum",
    "volatility_defensive",
    "mean_reversion",
    "flow_confirmation",
    "premium_sentiment",
    "multi_timeframe_momentum",
    "regime_proxy",
    "optional_global_flow",
    "composite",
    "all",
    "design_principle",
    "feature_insight",
    "reference_implementation",
}

FORBIDDEN_PROTOCOL_TERMS = (
    "compute_strategy",
    "target_weights",
    "current_holdings",
    "entry_prices",
    "top_k",
    "STOP_LOSS",
    "force_rebalance",
    "止损",
    "仓位",
    "调仓",
    "现金",
)

FORBIDDEN_YEAR_LABELS = (
    "2022年(熊市)",
    "2023年(结构市)",
    "熊市年份",
    "结构市",
    "先跑熊市年",
)


def test_problem_codes_use_current_etf_metrics_not_ic_names():
    from knowledge_base.kb_retriever import KnowledgeRetriever

    retriever = KnowledgeRetriever.__new__(KnowledgeRetriever)

    codes = retriever._extract_problem_codes(
        {
            "combined_score": 0.18,
            "avg_return": 0.08,
            "avg_calmar": 0.6,
            "worst_year_return": -0.12,
            "worst_drawdown": -0.25,
            "profitable_folds": 3,
            "avg_trades_per_year": 35,
            "consistency": 0.35,
        }
    )

    assert "LOW_SCORE" in codes
    assert "RETURN_LOW" in codes
    assert "CALMAR_LOW" in codes
    assert "DRAWDOWN_HIGH" in codes
    assert "WORST_PERIOD_LOSS" in codes
    assert "PROFIT_FOLDS_LOW" in codes
    assert "TRADE_TOO_HIGH" in codes
    assert "CONSISTENCY_LOW" in codes
    assert "IC_WEAK" not in codes
    assert "IR_LOW" not in codes
    assert "VAL_IC_WEAK" not in codes


def test_structured_diagnostics_still_take_precedence():
    from knowledge_base.kb_retriever import KnowledgeRetriever

    retriever = KnowledgeRetriever.__new__(KnowledgeRetriever)

    codes = retriever._extract_problem_codes(
        {
            "combined_score": 0.18,
            "_diagnostics_raw": {
                "priority_issues": [
                    {"code": "CUSTOM_FACTOR_ISSUE", "issue": "custom"},
                    {"code": "ALL_GOOD", "issue": "ignore"},
                ]
            },
        }
    )

    assert codes == ["CUSTOM_FACTOR_ISSUE"]


def test_query_text_uses_current_etf_metrics_not_ic_terms():
    from knowledge_base.kb_retriever import KnowledgeRetriever

    retriever = KnowledgeRetriever.__new__(KnowledgeRetriever)

    text = retriever._build_query_text(
        {
            "combined_score": 0.25,
            "avg_return": 0.08,
            "avg_calmar": 0.6,
            "worst_year_return": -0.12,
            "worst_drawdown": -0.25,
            "profitable_folds": 3,
            "avg_trades_per_year": 8,
            "consistency": 0.35,
        },
        ["LOW_SCORE", "DRAWDOWN_HIGH"],
        "risk_adjusted_momentum",
    )

    assert "combined_score=0.2500" in text
    assert "avg_return=0.0800" in text
    assert "avg_calmar=0.6000" in text
    assert "worst_drawdown=-0.2500" in text
    assert "train_IC" not in text
    assert "val_IC" not in text
    assert "train_IR" not in text


def test_full_strategy_entries_are_marked_deprecated_by_migration(tmp_path):
    from knowledge_base.kb_manager import KnowledgeBase

    kb = KnowledgeBase(str(tmp_path / "kb.db"), embedding_dim=4)
    old_id = kb.add_entry(
        {
            "id": "old_strategy_logic",
            "problem_codes": ["LOW_SCORE"],
            "factor_category": "strategy",
            "tags": ["Top-K", "止损", "compute_strategy"],
            "context_before": "旧版完整策略经验",
            "improvement_action": "修改compute_strategy并调整Top-K和仓位",
            "improvement_result": "旧版结果",
            "code_example": "def compute_strategy(etf_data, current_date, current_holdings, entry_prices): return {}",
            "search_text": "compute_strategy Top-K 权重 止损 调仓",
            "source": "evolution",
            "status": "active",
        }
    )

    dry_run = kb.deprecate_non_factor_entries(dry_run=True)
    assert old_id in [item["id"] for item in dry_run]
    assert kb.get_entry(old_id)["status"] == "active"

    migrated = kb.deprecate_non_factor_entries(dry_run=False)
    assert old_id in [item["id"] for item in migrated]
    assert kb.get_entry(old_id)["status"] == "deprecated"


def test_factor_entries_are_not_deprecated_by_migration(tmp_path):
    from knowledge_base.kb_manager import KnowledgeBase

    kb = KnowledgeBase(str(tmp_path / "kb.db"), embedding_dim=4)
    entry_id = kb.add_entry(
        {
            "id": "factor_only_logic",
            "problem_codes": ["DRAWDOWN_HIGH"],
            "factor_category": "risk_adjusted_momentum",
            "tags": ["momentum_20d", "volatility_20d"],
            "context_before": "高波动 ETF 容易扩大回撤",
            "improvement_action": "用 volatility_20d 扣减 momentum_20d 分数",
            "improvement_result": "提升弱趋势状态下的排名稳健性",
            "code_example": "mom = features.get(\"momentum_20d\", 0.0)\nvol = features.get(\"volatility_20d\", 0.0)\nscore = mom - vol",
            "search_text": "momentum_20d volatility_20d drawdown control",
            "source": "seed",
            "status": "active",
        }
    )

    assert kb.deprecate_non_factor_entries(dry_run=True) == []
    assert kb.get_entry(entry_id)["status"] == "active"


def test_embedding_cache_save_merges_stale_worker_snapshots(tmp_path):
    from knowledge_base.kb_manager import KnowledgeBase

    db_path = tmp_path / "kb.db"
    kb1 = KnowledgeBase(str(db_path), embedding_dim=4)
    kb1._embedding_cache_path = str(tmp_path / "kb_embeddings.npy")
    kb1._embedding_id_map_path = str(tmp_path / "kb_embedding_ids.json")
    kb1._embedding_lock_path = str(tmp_path / "kb_embeddings.lock")
    kb1._embeddings = None
    kb1._embedding_ids = []

    kb2 = KnowledgeBase(str(db_path), embedding_dim=4)
    kb2._embedding_cache_path = kb1._embedding_cache_path
    kb2._embedding_id_map_path = kb1._embedding_id_map_path
    kb2._embedding_lock_path = kb1._embedding_lock_path
    kb2._embeddings = None
    kb2._embedding_ids = []

    kb1.update_embeddings("entry_a", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    kb2.update_embeddings("entry_b", np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))

    kb1._save_embedding_cache()
    kb2._save_embedding_cache()

    ids = json.loads(Path(kb1._embedding_id_map_path).read_text(encoding="utf-8"))
    embeddings = np.load(kb1._embedding_cache_path)

    assert ids == ["entry_a", "entry_b"]
    assert embeddings.shape == (2, 4)


def test_template_writeback_uses_current_metrics_not_ic_terms(tmp_path):
    from knowledge_base.kb_manager import KnowledgeBase
    from knowledge_base.kb_writer import KnowledgeWriter

    class DummyEmbedder:
        def embed_text(self, text):
            return [0.0] * 4

    writer = KnowledgeWriter(
        KnowledgeBase(str(tmp_path / "kb.db"), embedding_dim=4),
        DummyEmbedder(),
        use_llm_summary=False,
    )

    knowledge = writer._template_extract_knowledge(
        "def compute_factor(features):\n    return float(features.get('momentum_20d', 0.0))",
        "def compute_factor(features):\n    mom = features.get('momentum_20d', 0.0)\n    vol = features.get('volatility_20d', 0.0)\n    return float(mom - vol)",
        {
            "combined_score": 0.30,
            "avg_return": 0.06,
            "avg_calmar": 0.5,
            "worst_year_return": -0.18,
            "worst_drawdown": -0.28,
            "profitable_folds": 3,
            "avg_trades_per_year": 9,
            "consistency": 0.3,
        },
        {
            "combined_score": 0.39,
            "avg_return": 0.11,
            "avg_calmar": 0.9,
            "worst_year_return": -0.10,
            "worst_drawdown": -0.20,
            "profitable_folds": 4,
            "avg_trades_per_year": 10,
            "consistency": 0.45,
        },
        ["DRAWDOWN_HIGH"],
        0.30,
    )

    combined = json.dumps(knowledge, ensure_ascii=False)
    assert "combined_score 0.300 → 0.390" in combined
    assert "avg_calmar 0.500 → 0.900" in combined
    assert "worst_drawdown -0.280 → -0.200" in combined
    assert "train_IC" not in combined
    assert "val_IC" not in combined
    assert "train_IR" not in combined


def test_writeback_success_rating_demotes_low_absolute_score_large_relative_gain():
    from knowledge_base.kb_writer import compute_writeback_success_rating

    rating = compute_writeback_success_rating(
        {
            "combined_score": 0.02,
            "avg_calmar": 0.2,
            "worst_drawdown": -0.28,
            "profitable_folds": 2,
            "consistency": 0.2,
        },
        {
            "combined_score": 0.24,
            "avg_calmar": 0.7,
            "worst_drawdown": -0.22,
            "profitable_folds": 3,
            "consistency": 0.35,
        },
        factor_category="risk_adjusted_momentum",
        tags=["momentum_20d", "volatility_20d"],
    )

    assert rating < 0.55


def test_writeback_success_rating_rewards_high_score_robust_improvement():
    from knowledge_base.kb_writer import compute_writeback_success_rating

    weak_rating = compute_writeback_success_rating(
        {
            "combined_score": 0.16,
            "avg_calmar": 0.4,
            "worst_drawdown": -0.24,
            "profitable_folds": 3,
            "consistency": 0.35,
        },
        {
            "combined_score": 0.21,
            "avg_calmar": 0.6,
            "worst_drawdown": -0.24,
            "profitable_folds": 3,
            "consistency": 0.4,
        },
        factor_category="flow_confirmation",
        tags=["share_chg_pct", "momentum_20d"],
    )
    strong_rating = compute_writeback_success_rating(
        {
            "combined_score": 0.60,
            "avg_calmar": 1.30,
            "worst_drawdown": -0.18,
            "profitable_folds": 4,
            "consistency": 0.55,
        },
        {
            "combined_score": 0.65,
            "avg_calmar": 1.60,
            "worst_drawdown": -0.15,
            "profitable_folds": 4,
            "consistency": 0.62,
        },
        factor_category="risk_adjusted_momentum",
        tags=["momentum_60d", "momentum_20d", "volatility_60d", "volatility_20d", "amplitude"],
    )

    assert strong_rating > weak_rating
    assert strong_rating >= 0.65  # new caps: child_score=0.65 is at boundary


def test_expert_advisor_rule_plan_targets_etf_rotation_not_stock_fundamentals():
    from knowledge_base.kb_expert import ExpertAdvisor

    advisor = ExpertAdvisor.__new__(ExpertAdvisor)
    plans = advisor._rule_based_plan(
        {
            "needs_exploration": True,
            "needs_diversity": True,
            "dominant_category": "composite",
        }
    )

    combined = json.dumps(plans, ensure_ascii=False)
    assert "ETF" in combined or "etf" in combined
    assert "LightGBM" not in combined
    assert "基本面" not in combined
    assert "个股" not in combined
    assert "machine learning" not in combined


def test_expert_advisor_validation_rejects_untranslated_stock_research():
    from knowledge_base.kb_expert import ExpertAdvisor

    advisor = ExpertAdvisor.__new__(ExpertAdvisor)
    advisor._current_run_id = "expert_test"
    valid = advisor._validate_entries(
        [
            {
                "context_before": "传统因子衰减",
                "improvement_action": "使用 LightGBM 组合 ROE、PB、新闻情绪和 L2 订单数据",
                "improvement_result": "提升个股预测力",
                "factor_category": "quality",
                "problem_codes": ["IC_WEAK"],
                "tags": ["LightGBM", "ROE"],
                "code_example": "",
            }
        ]
    )

    assert valid == []


def test_expert_advisor_rejection_logs_reason(caplog):
    from knowledge_base.kb_expert import ExpertAdvisor

    advisor = ExpertAdvisor.__new__(ExpertAdvisor)
    advisor._current_run_id = "expert_test"

    with caplog.at_level("INFO", logger="knowledge_base.kb_expert"):
        valid = advisor._validate_entries(
            [
                {
                    "context_before": "传统因子衰减",
                    "improvement_action": "使用 LightGBM 组合 ROE、PB",
                    "improvement_result": "提升个股预测力",
                    "factor_category": "quality",
                    "tags": ["LightGBM", "ROE"],
                }
            ]
        )

    assert valid == []
    assert "event=entry_rejected" in caplog.text
    assert "run_id=expert_test" in caplog.text


def test_expert_advisor_validation_accepts_etf_feature_translation():
    from knowledge_base.kb_expert import ExpertAdvisor

    advisor = ExpertAdvisor.__new__(ExpertAdvisor)
    valid = advisor._validate_entries(
        [
            {
                "context_before": "多周期 ETF 趋势有效但高波动阶段回撤偏大",
                "improvement_action": "将外部趋势跟随研究转译为 momentum_60d 与 volatility_20d 的风险调整表达",
                "improvement_result": "预期提升 Calmar 并降低 worst_drawdown",
                "feature_mapping": "trend -> momentum_60d; risk -> volatility_20d",
                "factor_category": "risk_adjusted_momentum",
                "problem_codes": ["CALMAR_LOW", "IC_WEAK"],
                "tags": ["momentum_60d", "volatility_20d", "multi_factor"],
                "code_example": "mom60 = features.get(\"momentum_60d\", 0.0)\nvol20 = features.get(\"volatility_20d\", 0.0)\nscore = mom60 - 0.8 * vol20",
            }
        ]
    )

    assert len(valid) == 1
    assert valid[0]["factor_category"] == "risk_adjusted_momentum"
    assert valid[0]["problem_codes"] == ["CALMAR_LOW"]
    assert "momentum_60d" in valid[0]["tags"]


def test_knowledge_base_merge_expert_evidence_updates_existing_entry(tmp_path):
    from knowledge_base.kb_manager import KnowledgeBase

    kb = KnowledgeBase(str(tmp_path / "kb.db"), embedding_dim=4)
    entry_id = kb.add_entry(
        {
            "problem_codes": ["CALMAR_LOW"],
            "factor_category": "risk_adjusted_momentum",
            "tags": ["momentum_60d", "volatility_20d", "expert_advisor"],
            "market_condition": "all",
            "context_before": "ETF 动量因子在高波动下回撤较大",
            "improvement_action": "用 momentum_60d 扣减 volatility_20d",
            "improvement_result": "预期降低回撤",
            "code_example": "mom60 = features.get(\"momentum_60d\", 0.0)",
            "search_text": "CALMAR_LOW risk_adjusted_momentum momentum_60d volatility_20d",
            "success_rating": 0.5,
            "source": "expert_advisor",
            "source_url": "old_source",
            "status": "active",
        }
    )

    updated = kb.merge_expert_evidence(
        entry_id,
        {
            "tags": ["momentum_60d", "amplitude", "expert_run:expert_test"],
            "improvement_result": "新增证据：高振幅也会放大回撤",
            "source_url": "new_source expert_advisor_success:expert_test",
            "search_text": "amplitude risk crowding",
        },
    )

    assert updated is True
    merged = kb.get_entries_by_ids([entry_id])[0]
    assert "amplitude" in merged["tags"]
    assert "expert_run:expert_test" in merged["tags"]
    assert "新增证据：高振幅也会放大回撤" in merged["improvement_result"]
    assert "new_source" in merged["source_url"]
    assert "amplitude risk crowding" in merged["search_text"]


def test_knowledge_base_merge_expert_evidence_keeps_new_search_text_when_old_is_long(tmp_path):
    from knowledge_base.kb_manager import KnowledgeBase

    kb = KnowledgeBase(str(tmp_path / "kb.db"), embedding_dim=4)
    old_search_text = "old_prefix " + "x" * 1984
    new_search_text = "unique_new_evidence amplitude risk crowding"
    entry_id = kb.add_entry(
        {
            "problem_codes": ["CALMAR_LOW"],
            "factor_category": "risk_adjusted_momentum",
            "tags": ["momentum_60d", "expert_advisor"],
            "market_condition": "all",
            "context_before": "ETF 动量因子在高波动下回撤较大",
            "improvement_action": "用 momentum_60d 扣减 volatility_20d",
            "improvement_result": "预期降低回撤",
            "code_example": "mom60 = features.get(\"momentum_60d\", 0.0)",
            "search_text": old_search_text,
            "success_rating": 0.5,
            "source": "expert_advisor",
            "source_url": "old_source",
            "status": "active",
        }
    )

    updated = kb.merge_expert_evidence(entry_id, {"search_text": new_search_text})

    assert updated is True
    merged_search_text = kb.get_entries_by_ids([entry_id])[0]["search_text"]
    assert new_search_text in merged_search_text
    assert len(merged_search_text) <= 2000


def test_knowledge_base_merge_expert_evidence_does_not_duplicate_same_evidence(tmp_path):
    from knowledge_base.kb_manager import KnowledgeBase

    kb = KnowledgeBase(str(tmp_path / "kb.db"), embedding_dim=4)
    entry_id = kb.add_entry(
        {
            "problem_codes": ["CALMAR_LOW"],
            "factor_category": "risk_adjusted_momentum",
            "tags": ["momentum_60d", "expert_advisor"],
            "market_condition": "all",
            "context_before": "ETF 动量因子在高波动下回撤较大",
            "improvement_action": "用 momentum_60d 扣减 volatility_20d",
            "improvement_result": "预期降低回撤",
            "code_example": "mom60 = features.get(\"momentum_60d\", 0.0)",
            "search_text": "CALMAR_LOW risk_adjusted_momentum",
            "success_rating": 0.5,
            "source": "expert_advisor",
            "source_url": "old_source",
            "status": "active",
        }
    )
    evidence = {
        "tags": ["amplitude", "expert_run:expert_test"],
        "improvement_result": "新增证据：高振幅也会放大回撤",
        "source_url": "new_source expert_advisor_success:expert_test",
        "search_text": "unique_new_evidence amplitude risk crowding",
    }

    assert kb.merge_expert_evidence(entry_id, evidence) is True
    assert kb.merge_expert_evidence(entry_id, evidence) is True

    merged = kb.get_entries_by_ids([entry_id])[0]
    assert merged["search_text"].count(evidence["search_text"]) == 1
    assert merged["improvement_result"].count(evidence["improvement_result"]) == 1
    assert merged["source_url"].count(evidence["source_url"]) == 1


def test_knowledge_base_merge_expert_evidence_keeps_long_search_text_when_new_is_empty(tmp_path):
    from knowledge_base.kb_manager import KnowledgeBase

    kb = KnowledgeBase(str(tmp_path / "kb.db"), embedding_dim=4)
    old_search_text = "old_prefix " + "x" * 2200
    entry_id = kb.add_entry(
        {
            "problem_codes": ["CALMAR_LOW"],
            "factor_category": "risk_adjusted_momentum",
            "tags": ["momentum_60d", "expert_advisor"],
            "market_condition": "all",
            "context_before": "ETF 动量因子在高波动下回撤较大",
            "improvement_action": "用 momentum_60d 扣减 volatility_20d",
            "improvement_result": "预期降低回撤",
            "code_example": "mom60 = features.get(\"momentum_60d\", 0.0)",
            "search_text": old_search_text,
            "success_rating": 0.5,
            "source": "expert_advisor",
            "source_url": "old_source",
            "status": "active",
        }
    )

    assert kb.merge_expert_evidence(entry_id, {"tags": ["amplitude"]}) is True

    merged_search_text = kb.get_entries_by_ids([entry_id])[0]["search_text"]
    assert merged_search_text == old_search_text


def test_knowledge_base_merge_expert_evidence_treats_substring_as_new_fragment(tmp_path):
    from knowledge_base.kb_manager import KnowledgeBase

    kb = KnowledgeBase(str(tmp_path / "kb.db"), embedding_dim=4)
    entry_id = kb.add_entry(
        {
            "problem_codes": ["CALMAR_LOW"],
            "factor_category": "risk_adjusted_momentum",
            "tags": ["momentum_60d", "expert_advisor"],
            "market_condition": "all",
            "context_before": "ETF 动量因子在高波动下回撤较大",
            "improvement_action": "用 momentum_60d 扣减 volatility_20d",
            "improvement_result": "预期降低回撤",
            "code_example": "mom60 = features.get(\"momentum_60d\", 0.0)",
            "search_text": "momentum_60d volatility_20d amplitude risk crowding",
            "success_rating": 0.5,
            "source": "expert_advisor",
            "source_url": "old_source",
            "status": "active",
        }
    )

    assert kb.merge_expert_evidence(entry_id, {"search_text": "amplitude"}) is True

    merged_search_text = kb.get_entries_by_ids([entry_id])[0]["search_text"]
    assert merged_search_text.endswith(" amplitude")


def test_knowledge_base_merge_expert_evidence_detects_phrase_at_search_text_start(tmp_path):
    from knowledge_base.kb_manager import KnowledgeBase

    kb = KnowledgeBase(str(tmp_path / "kb.db"), embedding_dim=4)
    entry_id = kb.add_entry(
        {
            "problem_codes": ["CALMAR_LOW"],
            "factor_category": "risk_adjusted_momentum",
            "tags": ["momentum_60d", "expert_advisor"],
            "market_condition": "all",
            "context_before": "ETF 动量因子在高波动下回撤较大",
            "improvement_action": "用 momentum_60d 扣减 volatility_20d",
            "improvement_result": "预期降低回撤",
            "code_example": "mom60 = features.get(\"momentum_60d\", 0.0)",
            "search_text": "amplitude risk crowding CALMAR_LOW risk_adjusted_momentum",
            "success_rating": 0.5,
            "source": "expert_advisor",
            "source_url": "old_source",
            "status": "active",
        }
    )

    assert kb.merge_expert_evidence(entry_id, {"search_text": "amplitude risk crowding"}) is True

    merged_search_text = kb.get_entries_by_ids([entry_id])[0]["search_text"]
    assert merged_search_text.count("amplitude risk crowding") == 1


def test_knowledge_base_merge_expert_evidence_does_not_duplicate_source_marker_token(tmp_path):
    from knowledge_base.kb_manager import KnowledgeBase

    kb = KnowledgeBase(str(tmp_path / "kb.db"), embedding_dim=4)
    entry_id = kb.add_entry(
        {
            "problem_codes": ["CALMAR_LOW"],
            "factor_category": "risk_adjusted_momentum",
            "tags": ["momentum_60d", "expert_advisor"],
            "market_condition": "all",
            "context_before": "ETF 动量因子在高波动下回撤较大",
            "improvement_action": "用 momentum_60d 扣减 volatility_20d",
            "improvement_result": "预期降低回撤",
            "code_example": "mom60 = features.get(\"momentum_60d\", 0.0)",
            "search_text": "CALMAR_LOW risk_adjusted_momentum",
            "success_rating": 0.5,
            "source": "expert_advisor",
            "source_url": "old_source expert_advisor_success:expert_test",
            "status": "active",
        }
    )

    evidence = {"source_url": "expert_advisor_success:expert_test"}
    assert kb.merge_expert_evidence(entry_id, evidence) is True

    source_url = kb.get_entries_by_ids([entry_id])[0]["source_url"]
    assert source_url.count("expert_advisor_success:expert_test") == 1


def test_expert_advisor_successful_write_marks_entries(tmp_path):
    from knowledge_base.kb_expert import ExpertAdvisor
    from knowledge_base.kb_manager import KnowledgeBase

    class DummyEmbedder:
        def embed_text(self, text):
            return np.ones(4, dtype=np.float32)

    kb = KnowledgeBase(str(tmp_path / "kb.db"), embedding_dim=4)
    kb._embedding_cache_path = str(tmp_path / "kb_embeddings.npy")
    kb._embedding_id_map_path = str(tmp_path / "kb_embedding_ids.json")
    kb._embedding_lock_path = str(tmp_path / "kb_embeddings.lock")
    kb._embeddings = None
    kb._embedding_ids = []

    advisor = ExpertAdvisor.__new__(ExpertAdvisor)
    advisor.kb = kb
    advisor.embedder = DummyEmbedder()
    advisor.max_entries_per_run = 5
    advisor._current_run_id = "expert_test"

    written = advisor._write_to_kb(
        [
            {
                "context_before": "ETF 趋势有效但高波动拖累 Calmar",
                "improvement_action": "用 momentum_60d 扣减 volatility_20d",
                "improvement_result": "预期改善回撤",
                "factor_category": "risk_adjusted_momentum",
                "problem_codes": ["CALMAR_LOW"],
                "tags": ["momentum_60d", "volatility_20d"],
                "code_example": "mom60 = features.get(\"momentum_60d\", 0.0)",
            }
        ]
    )

    assert written == 1
    entries = kb.get_all_active_entries()
    assert len(entries) == 1
    entry = entries[0]
    assert "expert_advisor_success" in entry["tags"]
    assert "expert_run:expert_test" in entry["tags"]
    assert "expert_advisor_success:expert_test" in entry["source_url"]


def test_expert_advisor_classifies_exact_duplicate_entry(tmp_path):
    from knowledge_base.kb_expert import ExpertAdvisor
    from knowledge_base.kb_manager import KnowledgeBase

    class DummyEmbedder:
        def embed_text(self, text):
            return np.ones(4, dtype=np.float32)

    kb = KnowledgeBase(str(tmp_path / "kb.db"), embedding_dim=4)
    kb._embedding_cache_path = str(tmp_path / "kb_embeddings.npy")
    kb._embedding_id_map_path = str(tmp_path / "kb_embedding_ids.json")
    kb._embedding_lock_path = str(tmp_path / "kb_embeddings.lock")
    kb._embeddings = None
    kb._embedding_ids = []
    existing_id = kb.add_entry(
        {
            "problem_codes": ["CALMAR_LOW"],
            "factor_category": "risk_adjusted_momentum",
            "tags": ["momentum_60d", "volatility_20d", "expert_advisor"],
            "market_condition": "all",
            "context_before": "ETF 趋势有效但高波动拖累 Calmar",
            "improvement_action": "用 momentum_60d 扣减 volatility_20d",
            "improvement_result": "预期改善回撤",
            "code_example": "mom60 = features.get(\"momentum_60d\", 0.0)",
            "search_text": "CALMAR_LOW risk_adjusted_momentum ETF 趋势有效 高波动 momentum_60d volatility_20d",
            "success_rating": 0.5,
            "source": "expert_advisor",
            "source_url": "old_source",
            "status": "active",
        }
    )
    kb.update_embeddings(existing_id, np.ones(4, dtype=np.float32))

    advisor = ExpertAdvisor.__new__(ExpertAdvisor)
    advisor.kb = kb
    advisor.embedder = DummyEmbedder()
    advisor._dedup_config = {
        "duplicate_similarity": 0.95,
        "merge_similarity": 0.82,
        "min_tag_overlap": 0.6,
    }

    decision = advisor._classify_expert_entry_novelty(
        {
            "context_before": "ETF 趋势有效但高波动拖累 Calmar",
            "improvement_action": "用 momentum_60d 扣减 volatility_20d",
            "improvement_result": "预期改善回撤",
            "factor_category": "risk_adjusted_momentum",
            "problem_codes": ["CALMAR_LOW"],
            "tags": ["momentum_60d", "volatility_20d"],
            "code_example": "mom60 = features.get(\"momentum_60d\", 0.0)",
        }
    )

    assert decision["action"] == "reject"
    assert decision["matched_entry_id"] == existing_id


def test_expert_advisor_classifies_near_duplicate_as_merge(tmp_path):
    from knowledge_base.kb_expert import ExpertAdvisor
    from knowledge_base.kb_manager import KnowledgeBase

    class DummyEmbedder:
        def embed_text(self, text):
            if "amplitude" in text:
                return np.array([1.0, 1.0, 1.0, 0.8], dtype=np.float32)
            return np.ones(4, dtype=np.float32)

    kb = KnowledgeBase(str(tmp_path / "kb.db"), embedding_dim=4)
    kb._embedding_cache_path = str(tmp_path / "kb_embeddings.npy")
    kb._embedding_id_map_path = str(tmp_path / "kb_embedding_ids.json")
    kb._embedding_lock_path = str(tmp_path / "kb_embeddings.lock")
    kb._embeddings = None
    kb._embedding_ids = []
    existing_id = kb.add_entry(
        {
            "problem_codes": ["DRAWDOWN_HIGH"],
            "factor_category": "risk_adjusted_momentum",
            "tags": ["momentum_60d", "volatility_20d", "expert_advisor"],
            "market_condition": "all",
            "context_before": "高波动动量 ETF 容易扩大回撤",
            "improvement_action": "用 momentum_60d 扣减 volatility_20d",
            "improvement_result": "降低高波动标的分数",
            "code_example": "score = features.get(\"momentum_60d\", 0.0) - features.get(\"volatility_20d\", 0.0)",
            "search_text": "DRAWDOWN_HIGH risk_adjusted_momentum momentum_60d volatility_20d",
            "success_rating": 0.5,
            "source": "expert_advisor",
            "source_url": "old_source",
            "status": "active",
        }
    )
    kb.update_embeddings(existing_id, np.ones(4, dtype=np.float32))

    advisor = ExpertAdvisor.__new__(ExpertAdvisor)
    advisor.kb = kb
    advisor.embedder = DummyEmbedder()
    advisor._dedup_config = {
        "duplicate_similarity": 0.997,
        "merge_similarity": 0.80,
        "min_tag_overlap": 0.4,
    }

    decision = advisor._classify_expert_entry_novelty(
        {
            "context_before": "高波动和高振幅会同时拖累动量 ETF",
            "improvement_action": "用 momentum_60d 同时扣减 volatility_20d 和 amplitude",
            "improvement_result": "新增振幅拥挤风险证据",
            "factor_category": "risk_adjusted_momentum",
            "problem_codes": ["DRAWDOWN_HIGH"],
            "tags": ["momentum_60d", "volatility_20d", "amplitude"],
            "code_example": "score = features.get(\"momentum_60d\", 0.0) - features.get(\"amplitude\", 0.0)",
        }
    )

    assert decision["action"] == "merge"
    assert decision["matched_entry_id"] == existing_id


def test_expert_advisor_classifies_novel_entry_as_write(tmp_path):
    from knowledge_base.kb_expert import ExpertAdvisor
    from knowledge_base.kb_manager import KnowledgeBase

    class DummyEmbedder:
        def embed_text(self, text):
            if "nav_premium" in text:
                return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
            return np.ones(4, dtype=np.float32)

    kb = KnowledgeBase(str(tmp_path / "kb.db"), embedding_dim=4)
    kb._embedding_cache_path = str(tmp_path / "kb_embeddings.npy")
    kb._embedding_id_map_path = str(tmp_path / "kb_embedding_ids.json")
    kb._embedding_lock_path = str(tmp_path / "kb_embeddings.lock")
    kb._embeddings = None
    kb._embedding_ids = []
    existing_id = kb.add_entry(
        {
            "problem_codes": ["CALMAR_LOW"],
            "factor_category": "risk_adjusted_momentum",
            "tags": ["momentum_60d", "volatility_20d", "expert_advisor"],
            "market_condition": "all",
            "context_before": "ETF 动量高波动问题",
            "improvement_action": "用 momentum_60d 扣减 volatility_20d",
            "improvement_result": "预期改善回撤",
            "code_example": "mom60 = features.get(\"momentum_60d\", 0.0)",
            "search_text": "momentum_60d volatility_20d",
            "success_rating": 0.5,
            "source": "expert_advisor",
            "source_url": "old_source",
            "status": "active",
        }
    )
    kb.update_embeddings(existing_id, np.ones(4, dtype=np.float32))

    advisor = ExpertAdvisor.__new__(ExpertAdvisor)
    advisor.kb = kb
    advisor.embedder = DummyEmbedder()
    advisor._dedup_config = {
        "duplicate_similarity": 0.95,
        "merge_similarity": 0.82,
        "min_tag_overlap": 0.6,
    }

    decision = advisor._classify_expert_entry_novelty(
        {
            "context_before": "折溢价过高时 ETF 容易产生拥挤回撤",
            "improvement_action": "用 nav_premium 和 amplitude 压制情绪过热",
            "improvement_result": "预期降低追高风险",
            "factor_category": "premium_sentiment",
            "problem_codes": ["DRAWDOWN_HIGH"],
            "tags": ["nav_premium", "amplitude"],
            "code_example": "premium = features.get(\"nav_premium\", 0.0)",
        }
    )

    assert decision["action"] == "write"
    assert decision["matched_entry_id"] is None


def test_expert_advisor_classifies_second_best_candidate_when_best_overlap_is_low(tmp_path):
    from knowledge_base.kb_expert import ExpertAdvisor
    from knowledge_base.kb_manager import KnowledgeBase

    class DummyEmbedder:
        def embed_text(self, text):
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    kb = KnowledgeBase(str(tmp_path / "kb.db"), embedding_dim=4)
    kb._embedding_cache_path = str(tmp_path / "kb_embeddings.npy")
    kb._embedding_id_map_path = str(tmp_path / "kb_embedding_ids.json")
    kb._embedding_lock_path = str(tmp_path / "kb_embeddings.lock")
    kb._embeddings = None
    kb._embedding_ids = []
    high_similarity_low_overlap_id = kb.add_entry(
        {
            "problem_codes": ["DRAWDOWN_HIGH"],
            "factor_category": "premium_sentiment",
            "tags": ["nav_premium", "expert_advisor"],
            "market_condition": "all",
            "context_before": "折溢价过热",
            "improvement_action": "用 nav_premium 降低拥挤标的",
            "improvement_result": "降低追高",
            "code_example": "premium = features.get(\"nav_premium\", 0.0)",
            "search_text": "nav_premium premium sentiment",
            "success_rating": 0.5,
            "source": "expert_advisor",
            "source_url": "old_source_1",
            "status": "active",
        }
    )
    matching_candidate_id = kb.add_entry(
        {
            "problem_codes": ["DRAWDOWN_HIGH"],
            "factor_category": "risk_adjusted_momentum",
            "tags": ["momentum_60d", "volatility_20d", "expert_advisor"],
            "market_condition": "all",
            "context_before": "高波动动量 ETF 容易扩大回撤",
            "improvement_action": "用 momentum_60d 扣减 volatility_20d",
            "improvement_result": "降低高波动标的分数",
            "code_example": "score = features.get(\"momentum_60d\", 0.0) - features.get(\"volatility_20d\", 0.0)",
            "search_text": "DRAWDOWN_HIGH risk_adjusted_momentum momentum_60d volatility_20d",
            "success_rating": 0.5,
            "source": "expert_advisor",
            "source_url": "old_source_2",
            "status": "active",
        }
    )
    kb.update_embeddings(high_similarity_low_overlap_id, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    kb.update_embeddings(matching_candidate_id, np.array([0.9, 0.1, 0.0, 0.0], dtype=np.float32))

    advisor = ExpertAdvisor.__new__(ExpertAdvisor)
    advisor.kb = kb
    advisor.embedder = DummyEmbedder()
    advisor._dedup_config = {
        "duplicate_similarity": 0.999,
        "merge_similarity": 0.80,
        "min_tag_overlap": 0.4,
    }

    decision = advisor._classify_expert_entry_novelty(
        {
            "context_before": "高波动和高振幅会同时拖累动量 ETF",
            "improvement_action": "用 momentum_60d 同时扣减 volatility_20d 和 amplitude",
            "improvement_result": "新增振幅拥挤风险证据",
            "factor_category": "risk_adjusted_momentum",
            "problem_codes": ["DRAWDOWN_HIGH"],
            "tags": ["momentum_60d", "volatility_20d", "amplitude"],
            "code_example": "score = features.get(\"momentum_60d\", 0.0) - features.get(\"amplitude\", 0.0)",
        }
    )

    assert decision["action"] == "merge"
    assert decision["matched_entry_id"] == matching_candidate_id


def test_expert_advisor_write_rejects_duplicates_and_merges_near_duplicates(tmp_path):
    from knowledge_base.kb_expert import ExpertAdvisor
    from knowledge_base.kb_manager import KnowledgeBase

    class DummyEmbedder:
        def embed_text(self, text):
            if "nav_premium" in text:
                return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
            if "amplitude" in text:
                return np.array([1.0, 1.0, 1.0, 0.8], dtype=np.float32)
            return np.ones(4, dtype=np.float32)

    kb = KnowledgeBase(str(tmp_path / "kb.db"), embedding_dim=4)
    kb._embedding_cache_path = str(tmp_path / "kb_embeddings.npy")
    kb._embedding_id_map_path = str(tmp_path / "kb_embedding_ids.json")
    kb._embedding_lock_path = str(tmp_path / "kb_embeddings.lock")
    kb._embeddings = None
    kb._embedding_ids = []
    existing_id = kb.add_entry(
        {
            "problem_codes": ["CALMAR_LOW"],
            "factor_category": "risk_adjusted_momentum",
            "tags": ["momentum_60d", "volatility_20d", "expert_advisor"],
            "market_condition": "all",
            "context_before": "ETF 趋势有效但高波动拖累 Calmar",
            "improvement_action": "用 momentum_60d 扣减 volatility_20d",
            "improvement_result": "预期改善回撤",
            "code_example": "mom60 = features.get(\"momentum_60d\", 0.0)",
            "search_text": "CALMAR_LOW risk_adjusted_momentum momentum_60d volatility_20d",
            "success_rating": 0.5,
            "source": "expert_advisor",
            "source_url": "old_source",
            "status": "active",
        }
    )
    kb.update_embeddings(existing_id, np.ones(4, dtype=np.float32))

    advisor = ExpertAdvisor.__new__(ExpertAdvisor)
    advisor.kb = kb
    advisor.embedder = DummyEmbedder()
    advisor.max_entries_per_run = 5
    advisor._current_run_id = "expert_dedup_test"
    advisor.trace_enabled = True
    advisor._trace_path = str(tmp_path / "expert_advisor_traces.jsonl")
    advisor._dedup_config = {
        "enabled": True,
        "duplicate_similarity": 0.997,
        "merge_similarity": 0.80,
        "min_tag_overlap": 0.4,
    }

    written = advisor._write_to_kb(
        [
            {
                "context_before": "ETF 趋势有效但高波动拖累 Calmar",
                "improvement_action": "用 momentum_60d 扣减 volatility_20d",
                "improvement_result": "重复建议",
                "factor_category": "risk_adjusted_momentum",
                "problem_codes": ["CALMAR_LOW"],
                "tags": ["momentum_60d", "volatility_20d"],
                "code_example": "mom60 = features.get(\"momentum_60d\", 0.0)",
            },
            {
                "context_before": "高波动和高振幅会同时拖累动量 ETF",
                "improvement_action": "用 momentum_60d 同时扣减 volatility_20d 和 amplitude",
                "improvement_result": "新增振幅拥挤风险证据",
                "factor_category": "risk_adjusted_momentum",
                "problem_codes": ["DRAWDOWN_HIGH"],
                "tags": ["momentum_60d", "volatility_20d", "amplitude"],
                "code_example": "score = features.get(\"momentum_60d\", 0.0) - features.get(\"amplitude\", 0.0)",
            },
            {
                "context_before": "折溢价过高时 ETF 容易产生拥挤回撤",
                "improvement_action": "用 nav_premium 和 amplitude 压制情绪过热",
                "improvement_result": "预期降低追高风险",
                "factor_category": "premium_sentiment",
                "problem_codes": ["DRAWDOWN_HIGH"],
                "tags": ["nav_premium", "amplitude"],
                "code_example": "premium = features.get(\"nav_premium\", 0.0)",
            },
        ]
    )

    assert written == 1
    entries = kb.get_all_active_entries()
    assert len(entries) == 2
    merged = kb.get_entries_by_ids([existing_id])[0]
    assert "amplitude" in merged["tags"]
    assert "新增振幅拥挤风险证据" in merged["improvement_result"]
    records = [
        json.loads(line)
        for line in Path(advisor._trace_path).read_text(encoding="utf-8").splitlines()
    ]
    events = [record["event"] for record in records]
    assert "entry_duplicate_rejected" in events
    assert "entry_duplicate_merged" in events
    assert "entry_novelty_accepted" in events


def test_expert_advisor_successful_write_appends_jsonl_trace(tmp_path):
    from knowledge_base.kb_expert import ExpertAdvisor
    from knowledge_base.kb_manager import KnowledgeBase

    class DummyEmbedder:
        def embed_text(self, text):
            return np.ones(4, dtype=np.float32)

    kb = KnowledgeBase(str(tmp_path / "kb.db"), embedding_dim=4)
    kb._embedding_cache_path = str(tmp_path / "kb_embeddings.npy")
    kb._embedding_id_map_path = str(tmp_path / "kb_embedding_ids.json")
    kb._embedding_lock_path = str(tmp_path / "kb_embeddings.lock")
    kb._embeddings = None
    kb._embedding_ids = []

    advisor = ExpertAdvisor.__new__(ExpertAdvisor)
    advisor.kb = kb
    advisor.embedder = DummyEmbedder()
    advisor.max_entries_per_run = 5
    advisor._current_run_id = "expert_trace_test"
    advisor.trace_enabled = True
    advisor._trace_path = str(tmp_path / "expert_advisor_traces.jsonl")

    written = advisor._write_to_kb(
        [
            {
                "context_before": "ETF 趋势有效但高波动拖累 Calmar",
                "improvement_action": "用 momentum_60d 扣减 volatility_20d",
                "improvement_result": "预期改善回撤",
                "factor_category": "risk_adjusted_momentum",
                "problem_codes": ["CALMAR_LOW"],
                "tags": ["momentum_60d", "volatility_20d"],
                "code_example": "mom60 = features.get(\"momentum_60d\", 0.0)",
            }
        ]
    )

    assert written == 1
    records = [
        json.loads(line)
        for line in Path(advisor._trace_path).read_text(encoding="utf-8").splitlines()
    ]
    write_record = next(record for record in records if record["event"] == "entry_write_success")
    assert write_record["run_id"] == "expert_trace_test"
    assert write_record["category"] == "risk_adjusted_momentum"


def test_expert_advisor_write_failures_are_logged(caplog):
    from knowledge_base.kb_expert import ExpertAdvisor

    class FailingKnowledgeBase:
        def get_all_active_entries(self):
            return []

        def add_entry(self, entry):
            raise RuntimeError("db unavailable")

        def _save_embedding_cache(self):
            raise AssertionError("should not save when no entries were written")

    advisor = ExpertAdvisor.__new__(ExpertAdvisor)
    advisor.kb = FailingKnowledgeBase()
    advisor.embedder = None
    advisor.max_entries_per_run = 5
    advisor._current_run_id = "expert_test"

    with caplog.at_level(logging.INFO, logger="knowledge_base.kb_expert"):
        written = advisor._write_to_kb(
            [
                {
                    "context_before": "ETF 趋势有效但高波动拖累 Calmar",
                    "improvement_action": "用 momentum_60d 扣减 volatility_20d",
                    "improvement_result": "预期改善回撤",
                    "factor_category": "risk_adjusted_momentum",
                    "problem_codes": ["CALMAR_LOW"],
                    "tags": ["momentum_60d", "volatility_20d"],
                    "code_example": "mom60 = features.get(\"momentum_60d\", 0.0)",
                }
            ]
        )

    assert written == 0
    assert "event=entry_write_failed" in caplog.text
    assert "run_id=expert_test" in caplog.text
    assert "db unavailable" in caplog.text


def test_expert_advisor_embedding_failures_are_logged(tmp_path, caplog):
    from knowledge_base.kb_expert import ExpertAdvisor
    from knowledge_base.kb_manager import KnowledgeBase

    class FailingEmbedder:
        def embed_text(self, text):
            raise RuntimeError("embedding service down")

    kb = KnowledgeBase(str(tmp_path / "kb.db"), embedding_dim=4)
    kb._embedding_cache_path = str(tmp_path / "kb_embeddings.npy")
    kb._embedding_id_map_path = str(tmp_path / "kb_embedding_ids.json")
    kb._embedding_lock_path = str(tmp_path / "kb_embeddings.lock")
    kb._embeddings = None
    kb._embedding_ids = []

    advisor = ExpertAdvisor.__new__(ExpertAdvisor)
    advisor.kb = kb
    advisor.embedder = FailingEmbedder()
    advisor.max_entries_per_run = 5
    advisor._current_run_id = "expert_test"

    with caplog.at_level(logging.INFO, logger="knowledge_base.kb_expert"):
        written = advisor._write_to_kb(
            [
                {
                    "context_before": "ETF 趋势有效但高波动拖累 Calmar",
                    "improvement_action": "用 momentum_60d 扣减 volatility_20d",
                    "improvement_result": "预期改善回撤",
                    "factor_category": "risk_adjusted_momentum",
                    "problem_codes": ["CALMAR_LOW"],
                    "tags": ["momentum_60d", "volatility_20d"],
                    "code_example": "mom60 = features.get(\"momentum_60d\", 0.0)",
                }
            ]
        )

    assert written == 1
    assert "event=entry_write_success" in caplog.text
    assert "event=entry_embedding_failed" in caplog.text
    assert "embedding service down" in caplog.text


def test_expert_advisor_run_failures_are_logged(caplog):
    from knowledge_base.kb_expert import ExpertAdvisor

    advisor = ExpertAdvisor.__new__(ExpertAdvisor)
    advisor._current_run_id = None
    advisor._analyze_evolution_state = lambda context: (_ for _ in ()).throw(RuntimeError("state broken"))

    with caplog.at_level(logging.INFO, logger="knowledge_base.kb_expert"):
        result = advisor.run({"best_score": 0.1})

    assert result == []
    assert "event=run_failed" in caplog.text
    assert "run_id=expert_" in caplog.text
    assert "state broken" in caplog.text


def test_expert_advisor_subprocess_failures_are_structured_logs(caplog):
    from knowledge_base.kb_expert import ExpertAdvisor

    class FailingTool:
        def search(self, query):
            raise RuntimeError("search timeout")

    advisor = ExpertAdvisor.__new__(ExpertAdvisor)
    advisor._current_run_id = "expert_test"
    advisor.tools = {"web_search": FailingTool()}

    with caplog.at_level(logging.INFO, logger="knowledge_base.kb_expert"):
        results = advisor._execute_searches([{"tool": "web_search", "query": "ETF momentum"}])

    assert results == [{"tool": "web_search", "query": "ETF momentum", "results": []}]
    assert "event=search_failed" in caplog.text
    assert "tool=web_search" in caplog.text
    assert "search timeout" in caplog.text


def test_web_search_tool_uses_configured_provider_order_and_fallback(monkeypatch):
    from knowledge_base.expert_tools import WebSearchTool

    tool = WebSearchTool(
        config={
            "provider_order": ["tavily", "exa", "baidu"],
            "max_results": 2,
            "tavily": {"enabled": True, "api_key": ""},
            "exa": {"enabled": True, "api_key": ""},
            "baidu": {"enabled": True, "max_results": 2},
        }
    )

    calls = []

    def fake_baidu(query):
        calls.append(("baidu", query))
        return [{"type": "web", "title": "A股 ETF 轮动", "content": "", "source": "baidu"}]

    monkeypatch.setattr(tool, "_search_baidu", fake_baidu)

    results = tool.search("A股 ETF 轮动 动量")

    assert calls == [("baidu", "A股 ETF 轮动 动量")]
    assert results[0]["source"] == "baidu"


def test_default_web_search_config_prefers_exa_tavily_before_baidu():
    import yaml
    from knowledge_base.expert_tools import WebSearchTool

    config = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    web_config = config["expert_advisor"]["tools"]["web_search"]
    tool = WebSearchTool(config=web_config)

    assert tool.provider_order[:3] == ["exa", "tavily", "baidu"]


def test_web_search_tool_normalizes_tavily_results(monkeypatch):
    from knowledge_base.expert_tools import WebSearchTool

    class DummyResponse:
        status_code = 200

        def json(self):
            return {
                "results": [
                    {
                        "title": "ETF rotation momentum",
                        "content": "risk adjusted ETF momentum",
                        "url": "https://example.com/etf",
                        "score": 0.91,
                        "published_date": "2026-01-01",
                    }
                ]
            }

    calls = []

    def fake_post(url, headers, json, timeout):
        calls.append((url, headers, json, timeout))
        return DummyResponse()

    import requests

    monkeypatch.setattr(requests, "post", fake_post)
    tool = WebSearchTool(
        config={
            "provider_order": ["tavily"],
            "max_results": 3,
            "tavily": {
                "enabled": True,
                "api_key": "test-key",
                "max_results": 3,
                "topic": "finance",
                "include_raw_content": True,
            },
        }
    )

    results = tool.search("ETF rotation")

    assert calls[0][0] == "https://api.tavily.com/search"
    assert calls[0][1]["Authorization"] == "Bearer test-key"
    assert calls[0][2]["topic"] == "finance"
    assert calls[0][2]["include_raw_content"] is True
    assert results == [
        {
            "type": "web",
            "title": "ETF rotation momentum",
            "content": "risk adjusted ETF momentum",
            "url": "https://example.com/etf",
            "score": 0.91,
            "published_date": "2026-01-01",
            "source": "tavily",
        }
    ]


def test_web_search_tool_normalizes_exa_results(monkeypatch):
    from knowledge_base.expert_tools import WebSearchTool

    class DummyResponse:
        status_code = 200

        def json(self):
            return {
                "results": [
                    {
                        "title": "ETF fund flow rotation",
                        "text": "ETF share change confirms trend",
                        "url": "https://example.com/exa",
                        "score": 0.88,
                        "publishedDate": "2026-02-02",
                    }
                ]
            }

    calls = []

    def fake_post(url, headers, json, timeout):
        calls.append((url, headers, json, timeout))
        return DummyResponse()

    import requests

    monkeypatch.setattr(requests, "post", fake_post)
    tool = WebSearchTool(
        config={
            "provider_order": ["exa"],
            "max_results": 2,
            "exa": {
                "enabled": True,
                "api_key": "exa-key",
                "max_results": 2,
                "text_max_characters": 500,
                "include_domains": ["example.com"],
            },
        }
    )

    results = tool.search("ETF fund flow")

    assert calls[0][0] == "https://api.exa.ai/search"
    assert calls[0][1]["x-api-key"] == "exa-key"
    assert calls[0][2]["numResults"] == 2
    assert calls[0][2]["contents"]["text"]["maxCharacters"] == 500
    assert calls[0][2]["includeDomains"] == ["example.com"]
    assert results[0]["source"] == "exa"
    assert results[0]["content"] == "ETF share change confirms trend"


def test_expert_advisor_passes_web_search_config():
    from knowledge_base.kb_expert import ExpertAdvisor

    advisor = ExpertAdvisor.__new__(ExpertAdvisor)
    advisor.cache = None

    tools = advisor._init_tools(
        {
            "market_regime": {"enabled": False},
            "academic_paper": {"enabled": False},
            "tushare_factor": {"enabled": False},
            "web_search": {
                "enabled": True,
                "provider_order": ["exa", "baidu"],
                "max_results": 4,
                "exa": {"enabled": False},
                "baidu": {"enabled": True},
            },
        }
    )

    assert tools["web_search"].provider_order == ["baidu"]
    assert tools["web_search"].max_results == 4


def test_expert_template_renderer_renders_jinja_templates():
    from knowledge_base.expert_agent import ExpertTemplateRenderer

    renderer = ExpertTemplateRenderer()
    text = renderer.render(
        "search_intent.j2",
        state={
            "best_score": 0.3,
            "stagnation_level": "moderate",
            "stagnation_rounds": 20,
            "dominant_category": "composite",
            "factor_diversity": 0.2,
            "kb_active_entries": 100,
        },
        best_program_code="def compute_factor(features): return 0.0",
        rejection_feedback=[],
        max_queries=3,
        allowed_features=["momentum_60d", "volatility_20d"],
        allowed_categories=["risk_adjusted_momentum"],
    )

    assert "{{" not in text
    assert "momentum_60d" in text
    assert "Schema" in text

    react = renderer.render(
        "react_agent.j2",
        state={
            "best_score": 0.3,
            "stagnation_level": "moderate",
            "stagnation_rounds": 20,
            "dominant_category": "composite",
            "factor_diversity": 0.2,
            "kb_active_entries": 100,
            "needs_exploration": True,
        },
        best_program_code="def compute_factor(features): return 0.0",
        scratchpad=[],
        counters={"search_count": 0, "accepted_count": 0, "rejected_count": 0, "entry_count": 0},
        limits={"max_search_actions": 4},
        allowed_features=["momentum_60d", "volatility_20d"],
        allowed_problem_codes=["CALMAR_LOW"],
        allowed_categories=["risk_adjusted_momentum"],
    )

    assert '"thought"' in react
    assert '"action"' in react
    assert "search|evaluate_evidence|synthesize_knowledge|finish" in react


def test_etf_relevance_evaluator_accepts_direct_etf_evidence_without_llm():
    from knowledge_base.expert_agent import ETFRelevanceEvaluator

    evaluator = ETFRelevanceEvaluator(llm_client=None)
    result = evaluator.evaluate(
        query="A股 行业ETF 轮动策略 动量 风险优化 研报",
        tool="web_search",
        item={
            "title": "基于动量与风险优化双重视角的ETF行业轮动策略研究",
            "content": "本文研究 ETF 行业轮动，使用动量与波动率控制回撤。",
            "url": "https://example.com/etf.pdf",
            "source": "exa",
        },
    )

    assert result.is_relevant is True
    assert result.score >= 0.70
    assert result.relevance_type == "direct_etf"


def test_etf_relevance_evaluator_rejects_unmapped_stock_research_without_llm():
    from knowledge_base.expert_agent import ETFRelevanceEvaluator

    evaluator = ETFRelevanceEvaluator(llm_client=None)
    result = evaluator.evaluate(
        query="个股基本面 LightGBM",
        tool="web_search",
        item={
            "title": "使用 LightGBM 组合 ROE PB 预测个股收益",
            "content": "个股基本面、财务报表和新闻情绪。",
            "url": "https://example.com/stock",
            "source": "web",
        },
    )

    assert result.is_relevant is False
    assert result.score <= 0.30
    assert "LightGBM" in result.contamination_terms


def test_expert_agent_loop_rewrites_search_into_schema_candidates():
    from knowledge_base.expert_agent import ExpertAgentLoop

    class DummyTool:
        def search(self, query):
            return [
                {
                    "type": "web",
                    "title": "基于动量与风险优化双重视角的ETF行业轮动策略研究",
                    "content": "ETF 行业轮动可使用动量和波动率控制回撤。",
                    "url": "https://example.com/etf",
                    "source": "test",
                }
            ]

    loop = ExpertAgentLoop(
        llm_client=None,
        tools={"web_search": DummyTool()},
        config={
            "react_enabled": False,
            "max_search_rounds": 1,
            "max_queries_per_round": 1,
            "min_accepted_evidence": 1,
            "max_entries_per_run": 1,
        },
    )
    result = loop.run(
        {
            "best_score": 0.3,
            "stagnation_level": "moderate",
            "stagnation_rounds": 20,
            "dominant_category": "composite",
            "factor_diversity": 0.2,
            "kb_active_entries": 100,
            "needs_exploration": True,
        },
        {"best_program_code": "def compute_factor(features): return 0.0"},
    )

    assert len(result["accepted_evidence"]) == 1
    assert len(result["entries"]) == 1
    assert "features.get" in result["entries"][0]["code_example"]


def test_expert_agent_loop_react_actions_drive_tools():
    from knowledge_base.expert_agent import ExpertAgentLoop

    class DummyTool:
        def search(self, query):
            return [
                {
                    "type": "web",
                    "title": "基于动量与风险优化双重视角的ETF行业轮动策略研究",
                    "content": "ETF 行业轮动可使用动量和波动率控制回撤。",
                    "url": "https://example.com/etf",
                    "source": "test",
                }
            ]

    loop = ExpertAgentLoop(
        llm_client=None,
        tools={"web_search": DummyTool()},
        config={
            "react_enabled": True,
            "max_steps": 4,
            "max_search_actions": 2,
            "max_queries_per_round": 1,
            "min_accepted_evidence": 1,
            "max_entries_per_run": 1,
        },
    )
    result = loop.run(
        {
            "best_score": 0.3,
            "stagnation_level": "moderate",
            "stagnation_rounds": 20,
            "dominant_category": "composite",
            "factor_diversity": 0.2,
            "kb_active_entries": 100,
            "needs_exploration": True,
        },
        {"best_program_code": "def compute_factor(features): return 0.0"},
    )

    assert [step["action"] for step in result["react_trace"]][:3] == [
        "search",
        "evaluate_evidence",
        "synthesize_knowledge",
    ]
    assert len(result["accepted_evidence"]) == 1
    assert len(result["entries"]) == 1


def test_expert_agent_loop_react_writes_trace_events():
    from knowledge_base.expert_agent import ExpertAgentLoop

    class DummyTool:
        def search(self, query):
            return [
                {
                    "type": "web",
                    "title": "基于动量与风险优化双重视角的ETF行业轮动策略研究",
                    "content": "ETF 行业轮动可使用动量和波动率控制回撤。",
                    "url": "https://example.com/etf",
                    "source": "test",
                }
            ]

    events = []
    loop = ExpertAgentLoop(
        llm_client=None,
        tools={"web_search": DummyTool()},
        config={
            "react_enabled": True,
            "max_steps": 4,
            "max_search_actions": 2,
            "max_queries_per_round": 1,
            "min_accepted_evidence": 1,
            "max_entries_per_run": 1,
        },
        trace_callback=lambda event, **payload: events.append({"event": event, **payload}),
    )
    result = loop.run(
        {
            "best_score": 0.3,
            "stagnation_level": "moderate",
            "stagnation_rounds": 20,
            "dominant_category": "composite",
            "factor_diversity": 0.2,
            "kb_active_entries": 100,
            "needs_exploration": True,
        },
        {"best_program_code": "def compute_factor(features): return 0.0"},
    )

    assert len(result["entries"]) == 1
    event_names = [item["event"] for item in events]
    assert "agent_search_complete" in event_names
    assert event_names.count("react_step_complete") >= 3
    assert "react_complete" in event_names


def test_expert_advisor_agent_loop_branch_writes_entries(monkeypatch):
    from knowledge_base.kb_expert import ExpertAdvisor

    advisor = ExpertAdvisor.__new__(ExpertAdvisor)
    advisor.config = {"agent_loop": {"enabled": True}}
    advisor.max_entries_per_run = 5
    advisor.llm_client = None
    advisor.tools = {}
    advisor._last_run_time = None
    advisor._total_entries_injected = 0
    advisor._current_run_id = None

    def fake_run_agent_loop(state_analysis, context):
        return {
            "entries": [
                {
                    "context_before": "ETF 趋势有效但高波动拖累 Calmar",
                    "improvement_action": "用 momentum_60d 扣减 volatility_20d",
                    "improvement_result": "预期改善回撤",
                    "factor_category": "risk_adjusted_momentum",
                    "problem_codes": ["CALMAR_LOW"],
                    "tags": ["momentum_60d", "volatility_20d"],
                    "code_example": "mom60 = features.get(\"momentum_60d\", 0.0)",
                }
            ],
            "accepted_evidence": [{}],
            "rejected_evidence": [],
        }

    monkeypatch.setattr(advisor, "_run_agent_loop", fake_run_agent_loop)
    monkeypatch.setattr(advisor, "_write_to_kb", lambda entries: len(entries))

    result = advisor.run({"best_score": 0.1})

    assert len(result) == 1
    assert advisor._total_entries_injected == 1


def test_seed_knowledge_is_factor_only():
    seed_path = PROJECT_ROOT / "knowledge_base" / "seed_knowledge.json"
    entries = json.loads(seed_path.read_text(encoding="utf-8"))

    assert 30 <= len(entries) <= 55

    for entry in entries:
        combined = json.dumps(entry, ensure_ascii=False)
        assert entry["status"] == "active"
        assert entry["factor_category"] in ALLOWED_CATEGORIES
        assert not any(term in combined for term in FORBIDDEN_PROTOCOL_TERMS), entry["id"]
        assert not any(term in combined for term in FORBIDDEN_YEAR_LABELS), entry["id"]

        code = entry.get("code_example", "")
        if code.strip():
            assert "raw_features.get" in code, entry["id"]
            for feature_like in [part.split("\"", 1)[0] for part in code.split("raw_features.get(\"")[1:]]:
                assert feature_like in ALLOWED_FEATURES, (entry["id"], feature_like)


def test_prompts_focus_targets_and_avoid_repeated_hard_constraints():
    system_text = (PROJECT_ROOT / "prompts" / "system_message.txt").read_text(encoding="utf-8")
    user_texts = [
        (PROJECT_ROOT / "prompts" / "full_rewrite_user.txt").read_text(encoding="utf-8"),
        (PROJECT_ROOT / "prompts" / "exploration_user.txt").read_text(encoding="utf-8"),
    ]

    assert "平均年化收益 | {{ avg_return }} | >25%" not in "\n".join(user_texts)
    assert "最差年收益 | {{ worst_year }} | >0%" not in "\n".join(user_texts)
    assert "盈利年份数 | {{ profitable_folds }}/6 | 6/6" not in "\n".join(user_texts)
    assert "超过这个阈值不是目的本身" in "\n".join(user_texts)
    assert "选择一个主干逻辑，再配 1 个辅助确认" in "\n".join(user_texts)
    assert "当前特征工程代码（用于对比问题，不要当模板续写）" in "\n".join(user_texts)
    assert "典型范围是粗略量级参考" in system_text
    assert "raw_features.get" in system_text

    combined = "\n".join([system_text, *user_texts])
    assert combined.count("代码块前后不得有任何文字") <= 1
    assert combined.count("函数体 10–30 行") <= 2
    assert combined.count("禁止 import") <= 2


class StaticKnowledgeRetriever:
    def __init__(self, entries):
        self._entries = entries

    def retrieve(self, program_metrics, program_code=""):
        return self._entries


def test_knowledge_retriever_formats_references_as_scenarios_not_star_ratings():
    from knowledge_base.kb_retriever import KnowledgeRetriever

    entry = {
        "id": "seed_elite_multi_period_risk_mom_core",
        "source": "seed",
        "factor_category": "risk_adjusted_momentum",
        "tags": ["elite_multi_period_risk_momentum", "momentum_60d", "volatility_60d"],
        "context_before": "单一动量窗口容易追到短期噪声。",
        "improvement_action": "用多周期动量并扣减双波动和振幅。",
        "improvement_result": "改善 Calmar 和回撤控制。",
        "code_example": "mom60 = features.get(\"momentum_60d\", 0.0)\nscore = mom60",
    }
    retriever = KnowledgeRetriever.__new__(KnowledgeRetriever)
    retriever.retrieve = StaticKnowledgeRetriever([entry]).retrieve

    text = retriever.retrieve_and_format({"combined_score": 0.2}, "")

    assert "相关度: ★★★★★" not in text
    assert "### 场景 1：单一动量窗口容易追到短期噪声" in text
    assert "### 场景 1：risk_adjusted_momentum" not in text
    assert "**适用问题**" in text
    assert "**建议改法**" in text
    assert "**预期改善**" in text
    assert "**字段/标签**" in text
    assert "基准结构参考" in text


def test_prompts_do_not_hardcode_bear_market_year_labels():
    files = [
        PROJECT_ROOT / "config.yaml",
        PROJECT_ROOT / "prompts" / "system_message.txt",
        PROJECT_ROOT / "prompts" / "full_rewrite_user.txt",
        PROJECT_ROOT / "prompts" / "exploration_user.txt",
        PROJECT_ROOT / "evaluator.py",
    ]

    for path in files:
        text = path.read_text(encoding="utf-8")
        for phrase in FORBIDDEN_YEAR_LABELS:
            assert phrase not in text, f"{phrase} found in {path}"


def test_expert_advisor_rewrites_duplicate_search_intent(tmp_path):
    from knowledge_base.kb_expert import ExpertAdvisor
    from knowledge_base.kb_manager import KnowledgeBase

    class DummyEmbedder:
        def embed_text(self, text):
            if "nav_premium" in text:
                return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
            return np.ones(4, dtype=np.float32)

    kb = KnowledgeBase(str(tmp_path / "kb.db"), embedding_dim=4)
    kb._embedding_cache_path = str(tmp_path / "kb_embeddings.npy")
    kb._embedding_id_map_path = str(tmp_path / "kb_embedding_ids.json")
    kb._embedding_lock_path = str(tmp_path / "kb_embeddings.lock")
    kb._embeddings = None
    kb._embedding_ids = []
    existing_id = kb.add_entry(
        {
            "problem_codes": ["CALMAR_LOW"],
            "factor_category": "risk_adjusted_momentum",
            "tags": ["momentum_60d", "volatility_20d", "expert_advisor"],
            "market_condition": "all",
            "context_before": "高波动动量 ETF 回撤较大",
            "improvement_action": "检索 momentum_60d 和 volatility_20d 风险调整",
            "improvement_result": "预期降低回撤",
            "code_example": "score = features.get(\"momentum_60d\", 0.0) - features.get(\"volatility_20d\", 0.0)",
            "search_text": "momentum_60d volatility_20d risk adjusted ETF",
            "success_rating": 0.5,
            "source": "expert_advisor",
            "source_url": "old_source",
            "status": "active",
        }
    )
    kb.update_embeddings(existing_id, np.ones(4, dtype=np.float32))

    advisor = ExpertAdvisor.__new__(ExpertAdvisor)
    advisor.kb = kb
    advisor.embedder = DummyEmbedder()
    advisor._dedup_config = {
        "intent_duplicate_similarity": 0.95,
        "max_query_rewrites": 2,
    }

    plan = [
        {"tool": "web_search", "query": "A股 ETF momentum_60d volatility_20d risk adjusted"}
    ]
    rewritten = advisor._rewrite_duplicate_search_intents(plan)

    assert rewritten[0]["query"] != plan[0]["query"]
    assert "nav_premium" in rewritten[0]["query"] or "amplitude" in rewritten[0]["query"]
    assert rewritten[0]["rewrite_count"] == 1


def test_expert_advisor_keeps_novel_search_intent(tmp_path):
    from knowledge_base.kb_expert import ExpertAdvisor
    from knowledge_base.kb_manager import KnowledgeBase

    class DummyEmbedder:
        def embed_text(self, text):
            if "nav_premium" in text:
                return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
            return np.ones(4, dtype=np.float32)

    kb = KnowledgeBase(str(tmp_path / "kb.db"), embedding_dim=4)
    kb._embedding_cache_path = str(tmp_path / "kb_embeddings.npy")
    kb._embedding_id_map_path = str(tmp_path / "kb_embedding_ids.json")
    kb._embedding_lock_path = str(tmp_path / "kb_embeddings.lock")
    kb._embeddings = None
    kb._embedding_ids = []
    existing_id = kb.add_entry(
        {
            "problem_codes": ["CALMAR_LOW"],
            "factor_category": "risk_adjusted_momentum",
            "tags": ["momentum_60d", "volatility_20d", "expert_advisor"],
            "market_condition": "all",
            "context_before": "高波动动量 ETF 回撤较大",
            "improvement_action": "检索 momentum_60d 和 volatility_20d 风险调整",
            "improvement_result": "预期降低回撤",
            "code_example": "score = features.get(\"momentum_60d\", 0.0)",
            "search_text": "momentum_60d volatility_20d risk adjusted ETF",
            "success_rating": 0.5,
            "source": "expert_advisor",
            "source_url": "old_source",
            "status": "active",
        }
    )
    kb.update_embeddings(existing_id, np.ones(4, dtype=np.float32))

    advisor = ExpertAdvisor.__new__(ExpertAdvisor)
    advisor.kb = kb
    advisor.embedder = DummyEmbedder()
    advisor._dedup_config = {
        "intent_duplicate_similarity": 0.95,
        "max_query_rewrites": 2,
    }

    plan = [
        {"tool": "web_search", "query": "A股 ETF nav_premium amplitude crowding reversal"}
    ]
    rewritten = advisor._rewrite_duplicate_search_intents(plan)

    assert rewritten[0]["query"] == plan[0]["query"]
    assert "rewrite_count" not in rewritten[0]


def test_expert_advisor_dedup_config_defaults_are_loaded():
    import yaml

    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    dedup = config["expert_advisor"]["dedup"]
    assert dedup["enabled"] is True
    assert dedup["intent_novelty_enabled"] is True
    assert dedup["duplicate_similarity"] == 0.95
    assert dedup["merge_similarity"] == 0.82
    assert dedup["intent_duplicate_similarity"] == 0.92
    assert dedup["min_tag_overlap"] == 0.6
    assert dedup["max_query_rewrites"] == 2
