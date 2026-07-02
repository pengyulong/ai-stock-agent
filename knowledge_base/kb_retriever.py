"""
混合检索器

实现规则过滤 + 向量相似度排序的两阶段检索策略。
"""

import logging
from typing import Dict, List, Optional, Any

import numpy as np

from .kb_manager import KnowledgeBase
from .kb_embedder import KBEmbedder

logger = logging.getLogger(__name__)


class KnowledgeRetriever:
    """
    混合检索器

    检索流程：
    1. 规则过滤：根据 evaluator 诊断码和因子类别缩小候选集
    2. 向量相似度：用 embedding 对候选集排序
    3. 返回 Top-K 结果
    """

    def __init__(
        self,
        kb: KnowledgeBase,
        embedder: KBEmbedder,
        top_k: int = 5,
        rule_filter_min_candidates: int = 10,
    ):
        """
        Args:
            kb: 知识库实例
            embedder: 嵌入向量生成器
            top_k: 返回的知识条目数量
            rule_filter_min_candidates: 规则过滤阶段的最小候选数
        """
        self.kb = kb
        self.embedder = embedder
        self.top_k = top_k
        self.rule_filter_min_candidates = rule_filter_min_candidates

        # 记录最近一次检索召回的条目ID，用于后续反馈
        self._last_retrieved_ids: List[str] = []

    def retrieve(
        self,
        program_metrics: Dict[str, Any],
        program_code: str = "",
    ) -> List[Dict[str, Any]]:
        """
        执行混合检索

        Args:
            program_metrics: 因子评估指标字典（包含 _diagnostics_raw 等）
            program_code: 当前因子代码（用于辅助判断因子类别）

        Returns:
            检索到的知识条目列表（按相似度排序）
        """
        # Step 0: 从 metrics 提取诊断信息
        problem_codes = self._extract_problem_codes(program_metrics)
        factor_category = self._detect_factor_category(program_code)
        tags = self._extract_tags(program_metrics, program_code)

        # Step 1: 规则过滤
        candidates = self.kb.search_by_tags(
            problem_codes=problem_codes,
            factor_category=factor_category,
            tags=tags,
            limit=50,
        )

        # 如果规则过滤结果太少，放宽条件
        if len(candidates) < self.rule_filter_min_candidates:
            candidates = self.kb.search_by_tags(
                problem_codes=problem_codes,
                limit=50,
            )

        # 如果还是太少，取所有活跃条目
        if len(candidates) < self.top_k:
            candidates = self.kb.get_all_active_entries()

        logger.debug(
            f"Rule filter: {len(candidates)} candidates "
            f"(problem_codes={problem_codes}, category={factor_category})"
        )

        if not candidates:
            return []

        # Step 2: 构建检索查询文本
        query_text = self._build_query_text(program_metrics, problem_codes, factor_category)

        # Step 3: 向量相似度排序
        candidate_ids = [c["id"] for c in candidates]

        # 获取候选条目的嵌入向量
        candidate_embeddings, valid_ids = self.kb.get_embeddings_by_ids(candidate_ids)

        if len(candidate_embeddings) == 0:
            # 没有嵌入向量缓存，只用规则过滤结果
            logger.debug("No embeddings available, returning rule-filtered results")
            results = candidates[: self.top_k]
            self._last_retrieved_ids = [r["id"] for r in results]
            self.kb.record_retrieval(self._last_retrieved_ids)
            for entry_id in self._last_retrieved_ids:
                self.kb.update_usage(entry_id)
            return results

        # 生成查询嵌入
        query_embedding = self.embedder.embed_text(query_text)

        # 计算余弦相似度
        similarities = self._cosine_similarity(query_embedding, candidate_embeddings)

        # 获取 quality_score 用于加权排序
        quality_scores = self.kb.get_quality_scores(valid_ids)
        quality_array = np.array([quality_scores.get(eid, 0.5) for eid in valid_ids])

        # 综合排序：similarity * 0.7 + quality_score * 0.3
        final_scores = similarities * 0.7 + quality_array * 0.3

        # 按综合分排序
        ranked_indices = np.argsort(final_scores)[::-1]
        top_indices = ranked_indices[: self.top_k]

        # 获取结果
        top_ids = [valid_ids[i] for i in top_indices]
        results = self.kb.get_entries_by_ids(top_ids)

        # 更新使用计数
        for entry_id in top_ids:
            self.kb.update_usage(entry_id)

        # 记录检索召回（用于知识修剪追踪）
        self._last_retrieved_ids = top_ids
        self.kb.record_retrieval(top_ids)

        logger.info(
            f"Retrieved {len(results)} knowledge entries "
            f"(similarities: {[f'{similarities[i]:.3f}' for i in top_indices]})"
        )

        return results

    def retrieve_and_format(
        self,
        program_metrics: Dict[str, Any],
        program_code: str = "",
    ) -> str:
        """
        检索并格式化为可直接注入 prompt 的文本

        Args:
            program_metrics: 因子评估指标
            program_code: 当前因子代码

        Returns:
            格式化的知识库参考文本
        """
        results = self.retrieve(program_metrics, program_code)

        if not results:
            return "（暂无匹配的历史改进经验）"

        lines = []
        lines.append(f"以下是 {len(results)} 条可用于本轮因子改进的场景化知识：\n")

        for i, entry in enumerate(results):
            category = entry.get("factor_category", "factor")
            tags = entry.get("tags", [])[:6]
            tags_str = ", ".join(tags)
            title = self._format_scenario_title(entry, category)
            lines.append(f"### 场景 {i + 1}：{title}")
            lines.append(f"**适用问题**：{entry['context_before']}")
            lines.append(f"**建议改法**：{entry['improvement_action']}")
            lines.append(f"**预期改善**：{entry['improvement_result']}")
            if tags_str:
                lines.append(f"**字段/标签**：{tags_str}")

            code_example = entry.get("code_example")
            if code_example and i == 0:
                lines.append("")
                lines.append("**基准结构参考**：")
                lines.append("```python")
                lines.append(code_example)
                lines.append("```")

            lines.append("")

        lines.append("使用方式：每轮只选择 1–2 条场景知识做结构性改写，不要机械拼接所有案例。")
        return "\n".join(lines)

    def _format_scenario_title(self, entry: Dict[str, Any], category: str) -> str:
        """生成差异化场景标题，避免同类知识在 prompt 中无差别展示。"""
        context = str(entry.get("context_before", "")).strip()
        action = str(entry.get("improvement_action", "")).strip()
        source = context or action or category
        title = source.replace("\n", " ").strip("。.")
        if len(title) > 28:
            title = title[:28].rstrip() + "…"
        return title or category

    def feedback(self, improved: bool, improvement_ratio: float = 0.0):
        """
        对最近一次检索召回的知识条目提供改进反馈

        在演化迭代完成后调用此方法，告知知识库哪些知识条目
        实际带来了改进（或没有）。用于知识修剪追踪。

        Args:
            improved: 子代因子是否有改进
            improvement_ratio: 改进幅度（combined_score相对提升比例）
        """
        if self._last_retrieved_ids:
            self.kb.record_feedback(self._last_retrieved_ids, improved, improvement_ratio)

    def get_last_retrieved_ids(self) -> List[str]:
        """返回最近一次检索召回的条目ID列表"""
        return self._last_retrieved_ids

    def _extract_problem_codes(self, metrics: Dict[str, Any]) -> List[str]:
        """从评估指标中提取问题类型码"""
        codes = []

        # 从 _diagnostics_raw 提取
        diagnostics = metrics.get("_diagnostics_raw", {})
        if isinstance(diagnostics, dict):
            for issue in diagnostics.get("priority_issues", []):
                code = issue.get("code", "")
                if code and code != "ALL_GOOD":
                    codes.append(code)

        # 如果没有结构化诊断，根据当前 ETF 年度 CV 指标生成
        if not codes:
            score = metrics.get("combined_score", 0)
            avg_return = metrics.get("avg_return", 0)
            avg_calmar = metrics.get("avg_calmar", 0)
            worst_return = metrics.get("worst_year_return", 0)
            worst_drawdown = metrics.get("worst_drawdown", 0)
            profitable_folds = metrics.get("profitable_folds", 0)
            avg_trades = metrics.get("avg_trades_per_year", metrics.get("avg_trades", 0))
            consistency = metrics.get("consistency", 0)

            if score < 0.3:
                codes.append("LOW_SCORE")
            if avg_return < 0.10:
                codes.append("RETURN_LOW")
            if avg_calmar < 1.0:
                codes.append("CALMAR_LOW")
            if worst_drawdown < -0.20:
                codes.append("DRAWDOWN_HIGH")
            if worst_return < 0:
                codes.append("WORST_PERIOD_LOSS")
            if profitable_folds < 5:
                codes.append("PROFIT_FOLDS_LOW")
            if avg_trades < 3:
                codes.append("TRADE_TOO_LOW")
            elif avg_trades > 30:
                codes.append("TRADE_TOO_HIGH")
            if consistency < 0.4:
                codes.append("CONSISTENCY_LOW")

        return codes

    def _detect_factor_category(self, program_code: str) -> str:
        """从因子代码中检测 ETF 因子类别"""
        code_lower = program_code.lower()

        categories = {
            "risk_adjusted_momentum": ["momentum", "returns", "volatility", "amplitude"],
            "flow_confirmation": ["share_chg_pct", "north_money", "south_money", "flow"],
            "volatility_defensive": ["volatility", "amplitude", "vol_ratio"],
            "mean_reversion": ["ma5_bias", "ma10_bias", "ma20_bias", "ma60_bias", "bias"],
            "premium_sentiment": ["nav_premium", "premium"],
            "multi_timeframe_momentum": ["momentum_5d", "momentum_20d", "momentum_60d", "returns_60d"],
            "regime_proxy": ["ma20_bias", "ma60_bias", "volatility_60d", "returns_60d"],
            "composite": ["score", "+", "-", "*"],
        }

        scores = {}
        for category, keywords in categories.items():
            score = sum(1 for kw in keywords if kw in code_lower)
            if score > 0:
                scores[category] = score

        if scores:
            return max(scores, key=scores.get)

        return "unknown"

    def _extract_tags(
        self, metrics: Dict[str, Any], program_code: str
    ) -> List[str]:
        """从指标和代码中提取检索标签"""
        tags = []
        code_lower = program_code.lower()

        feature_tags = [
            "returns_5d", "returns_10d", "returns_20d", "returns_60d",
            "momentum_5d", "momentum_20d", "momentum_60d",
            "volatility_20d", "volatility_60d",
            "ma5_bias", "ma10_bias", "ma20_bias", "ma60_bias",
            "vol_ratio", "amplitude", "amplitude_ma5",
            "share_chg_pct", "nav_premium", "north_money", "south_money",
        ]
        for feature in feature_tags:
            if feature in code_lower:
                tags.append(feature)

        if "+" in code_lower or "-" in code_lower or "*" in code_lower:
            tags.append("multi_factor")
        if "max(" in code_lower or "min(" in code_lower:
            tags.append("soft_gate")

        if metrics.get("worst_drawdown", 0) < -0.20:
            tags.append("drawdown_control")
        if metrics.get("avg_calmar", 0) < 1.0:
            tags.append("calmar_improvement")
        if metrics.get("worst_year_return", 0) < 0:
            tags.append("worst_period_resilience")
        if metrics.get("profitable_folds", 0) < 5:
            tags.append("profitable_folds")
        avg_trades = metrics.get("avg_trades_per_year", metrics.get("avg_trades", 0))
        if avg_trades < 3 or avg_trades > 30:
            tags.append("turnover_control")

        return list(dict.fromkeys(tags))[:8]

    def _build_query_text(
        self,
        metrics: Dict[str, Any],
        problem_codes: List[str],
        factor_category: str,
    ) -> str:
        """构建用于向量检索的查询文本"""
        parts = []

        parts.append(f"因子问题: {'、'.join(problem_codes) if problem_codes else '无明显问题'}")
        parts.append(
            "当前指标: "
            f"combined_score={metrics.get('combined_score', 0):.4f}, "
            f"avg_return={metrics.get('avg_return', 0):.4f}, "
            f"avg_calmar={metrics.get('avg_calmar', 0):.4f}, "
            f"worst_year_return={metrics.get('worst_year_return', 0):.4f}, "
            f"worst_drawdown={metrics.get('worst_drawdown', 0):.4f}, "
            f"profitable_folds={metrics.get('profitable_folds', 0)}, "
            f"avg_trades_per_year={metrics.get('avg_trades_per_year', metrics.get('avg_trades', 0)):.2f}, "
            f"consistency={metrics.get('consistency', 0):.4f}"
        )

        if factor_category != "unknown":
            parts.append(f"因子类型: {factor_category}")

        diagnostics = metrics.get("_diagnostics_raw", {})
        if isinstance(diagnostics, dict):
            for issue in diagnostics.get("priority_issues", [])[:3]:
                parts.append(issue.get("issue", ""))

        return " ".join(parts)

    @staticmethod
    def _cosine_similarity(query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        """计算余弦相似度"""
        query_norm = query / (np.linalg.norm(query) + 1e-8)
        candidates_norm = candidates / (np.linalg.norm(candidates, axis=1, keepdims=True) + 1e-8)
        return np.dot(candidates_norm, query_norm)
