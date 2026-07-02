"""
知识回写器

在演化过程中检测显著改进，用轻量 LLM 总结改进经验，并写入知识库。
"""

import json
import logging
import math
import re
from datetime import datetime
from typing import Dict, Optional, Any

import numpy as np

from .kb_manager import KnowledgeBase
from .kb_embedder import KBEmbedder

logger = logging.getLogger(__name__)

FEATURE_TAGS = {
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
}


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        result = float(value)
        if math.isnan(result) or math.isinf(result):
            return default
        return result
    except (TypeError, ValueError):
        return default


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _saturating_gain(value: float, scale: float) -> float:
    if value <= 0:
        return 0.0
    return _clamp(math.log1p(value / scale) / math.log1p(1.0 / scale))


def compute_writeback_success_rating(
    parent_metrics: Dict[str, Any],
    child_metrics: Dict[str, Any],
    factor_category: str = "unknown",
    tags: Optional[list] = None,
) -> float:
    """Score whether a writeback is useful future knowledge, not just a relative jump.

    Low-score children are capped even if they improve a weak parent by a large
    percentage. High absolute-score, robust children remain valuable even when
    the relative improvement is modest.
    """
    tags = tags or []
    parent_score = _safe_float(parent_metrics.get("combined_score"))
    child_score = _safe_float(child_metrics.get("combined_score"))
    abs_improvement = child_score - parent_score

    absolute_quality = _clamp((child_score - 0.20) / 0.55)

    if abs_improvement <= 0:
        progress = 0.0
    else:
        relative = abs_improvement / max(parent_score, 0.20)
        progress = _clamp(
            0.65 * _saturating_gain(abs_improvement, 0.12)
            + 0.35 * _saturating_gain(relative, 0.50)
        )

    child_calmar = _safe_float(child_metrics.get("avg_calmar"))
    child_drawdown = _safe_float(child_metrics.get("worst_drawdown"))
    child_folds = _safe_float(child_metrics.get("profitable_folds"))
    child_consistency = _safe_float(child_metrics.get("consistency"))
    robustness = _clamp(
        0.35 * _clamp(child_calmar / 2.0)
        + 0.30 * _clamp((child_drawdown + 0.30) / 0.20)
        + 0.20 * _clamp(child_folds / 6.0)
        + 0.15 * _clamp(child_consistency)
    )
    if child_calmar > _safe_float(parent_metrics.get("avg_calmar")):
        robustness += 0.04
    if child_drawdown > _safe_float(parent_metrics.get("worst_drawdown")):
        robustness += 0.04
    if child_folds > _safe_float(parent_metrics.get("profitable_folds")):
        robustness += 0.04
    robustness = _clamp(robustness)

    feature_count = len([tag for tag in tags if tag in FEATURE_TAGS])
    has_gate = any(tag in tags for tag in ("soft_gate", "multi_factor"))
    category_bonus = 0.10 if factor_category not in {"composite", "flow_confirmation"} else 0.0
    novelty = _clamp(
        0.20
        + 0.08 * min(feature_count, 6)
        + (0.12 if has_gate else 0.0)
        + category_bonus
    )

    if child_score < 0.25:
        weights = {"absolute_quality": 0.35, "progress": 0.35, "robustness": 0.20, "novelty": 0.10}
    elif child_score < 0.45:
        weights = {"absolute_quality": 0.40, "progress": 0.25, "robustness": 0.25, "novelty": 0.10}
    elif child_score < 0.60:
        weights = {"absolute_quality": 0.45, "progress": 0.15, "robustness": 0.30, "novelty": 0.10}
    else:
        weights = {"absolute_quality": 0.45, "progress": 0.10, "robustness": 0.35, "novelty": 0.10}

    final_rating = (
        weights["absolute_quality"] * absolute_quality
        + weights["progress"] * progress
        + weights["robustness"] * robustness
        + weights["novelty"] * novelty
    )

    if child_score < 0.30:
        final_rating = min(final_rating, 0.50)
    elif child_score < 0.45:
        final_rating = min(final_rating, 0.65)
    elif child_score < 0.55:
        final_rating = min(final_rating, 0.75)
    elif child_score < 0.65:
        final_rating = min(final_rating, 0.85)

    return round(_clamp(final_rating), 4)


class KnowledgeWriter:
    """
    知识回写器

    触发条件：子代 combined_score 比父代提升超过阈值（相对或绝对）
    处理流程：
    1. 提取父代问题、子代改进内容
    2. 用轻量 LLM 总结改进经验
    3. 生成结构化知识条目并写入 KB
    4. 生成嵌入向量
    """

    def __init__(
        self,
        kb: KnowledgeBase,
        embedder: KBEmbedder,
        writeback_threshold: float = 0.05,
        writeback_abs_threshold: float = 0.03,
        use_llm_summary: bool = True,
        llm_client: Optional[Any] = None,
    ):
        """
        Args:
            kb: 知识库实例
            embedder: 嵌入向量生成器
            writeback_threshold: 相对提升阈值
            writeback_abs_threshold: 绝对提升阈值
            use_llm_summary: 是否使用 LLM 总结改进经验
            llm_client: LLM 客户端（OpenAI 兼容接口）
        """
        self.kb = kb
        self.embedder = embedder
        self.writeback_threshold = writeback_threshold
        self.writeback_abs_threshold = writeback_abs_threshold
        self.use_llm_summary = use_llm_summary
        self.llm_client = llm_client

    def should_writeback(
        self,
        parent_metrics: Dict[str, float],
        child_metrics: Dict[str, float],
    ) -> bool:
        """
        判断是否应该触发知识回写

        触发条件（满足任一即可）：
        1. 相对提升超过 writeback_threshold
        2. 绝对提升超过 writeback_abs_threshold（适用于高分区）
        """
        parent_score = parent_metrics.get("combined_score", 0)
        child_score = child_metrics.get("combined_score", 0)

        if parent_score <= 0 or child_score <= parent_score:
            return False

        relative_improvement = (child_score - parent_score) / parent_score
        absolute_improvement = child_score - parent_score

        return (
            relative_improvement > self.writeback_threshold
            or absolute_improvement > self.writeback_abs_threshold
        )

    def extract_knowledge(
        self,
        parent_code: str,
        child_code: str,
        parent_metrics: Dict[str, float],
        child_metrics: Dict[str, float],
        problem_codes: list,
    ) -> Optional[Dict[str, Any]]:
        """
        从父代-子代对比中提取改进知识

        Args:
            parent_code: 父代因子代码
            child_code: 子代因子代码
            parent_metrics: 父代评估指标
            child_metrics: 子代评估指标
            problem_codes: 父代的问题码列表

        Returns:
            结构化的知识条目，或 None（如果不满足提取条件）
        """
        # 计算改进幅度
        parent_score = parent_metrics.get("combined_score", 0)
        child_score = child_metrics.get("combined_score", 0)

        improvement_ratio = (
            (child_score - parent_score) / parent_score if parent_score > 0 else 0
        )

        # 如果使用 LLM 总结
        if self.use_llm_summary and self.llm_client is not None:
            return self._llm_extract_knowledge(
                parent_code, child_code, parent_metrics, child_metrics,
                problem_codes, improvement_ratio
            )
        else:
            return self._template_extract_knowledge(
                parent_code, child_code, parent_metrics, child_metrics,
                problem_codes, improvement_ratio
            )

    def _template_extract_knowledge(
        self,
        parent_code: str,
        child_code: str,
        parent_metrics: Dict[str, float],
        child_metrics: Dict[str, float],
        problem_codes: list,
        improvement_ratio: float,
    ) -> Dict[str, Any]:
        """用模板方式提取知识（不需要 LLM），支持分级回写"""
        factor_category = self._detect_category(child_code)
        abs_improvement = child_metrics.get("combined_score", 0) - parent_metrics.get("combined_score", 0)

        # 分级回写：大幅提升写完整案例，小幅提升写简要 tips
        is_major = improvement_ratio >= 0.10 or abs_improvement >= 0.05

        context_before = (
            f"因子 combined_score={parent_metrics.get('combined_score', 0):.3f}, "
            f"avg_return={parent_metrics.get('avg_return', 0):.3f}, "
            f"avg_calmar={parent_metrics.get('avg_calmar', 0):.3f}, "
            f"worst_drawdown={parent_metrics.get('worst_drawdown', 0):.3f}"
        )

        if is_major:
            child_diff = self._extract_significant_lines(parent_code, child_code)
            improvement_action = f"修改 compute_features(raw_features) 特征工程结构，新增/调整以下自定义因子列：\n{child_diff}"
            code_example = self._extract_evolve_block(child_code)
        else:
            improvement_action = (
                f"微调 compute_features(raw_features) 特征工程结构，"
                f"combined_score {parent_metrics.get('combined_score', 0):.3f}→{child_metrics.get('combined_score', 0):.3f}, "
                f"avg_calmar {parent_metrics.get('avg_calmar', 0):.3f}→{child_metrics.get('avg_calmar', 0):.3f}"
            )
            code_example = ""

        improvement_result = (
            f"combined_score {parent_metrics.get('combined_score', 0):.3f} → "
            f"{child_metrics.get('combined_score', 0):.3f} "
            f"(+{improvement_ratio:.0%})。"
            f"avg_return {parent_metrics.get('avg_return', 0):.3f} → {child_metrics.get('avg_return', 0):.3f}, "
            f"avg_calmar {parent_metrics.get('avg_calmar', 0):.3f} → {child_metrics.get('avg_calmar', 0):.3f}, "
            f"worst_drawdown {parent_metrics.get('worst_drawdown', 0):.3f} → {child_metrics.get('worst_drawdown', 0):.3f}, "
            f"profitable_folds {parent_metrics.get('profitable_folds', 0)} → {child_metrics.get('profitable_folds', 0)}"
        )

        tags = list(set(self._extract_tags(child_code) + problem_codes))
        success_rating = compute_writeback_success_rating(
            parent_metrics,
            child_metrics,
            factor_category=factor_category,
            tags=tags,
        )

        search_text = (
            f"{' '.join(problem_codes)} {factor_category} {context_before} "
            f"{improvement_action} {improvement_result} {' '.join(tags)}"
        )

        return {
            "problem_codes": problem_codes,
            "factor_category": factor_category,
            "tags": tags,
            "context_before": context_before,
            "improvement_action": improvement_action,
            "improvement_result": improvement_result,
            "code_example": code_example,
            "search_text": search_text[:2000],
            "success_rating": success_rating,
            "source": "evolution",
            "status": "active",
        }

    def _llm_extract_knowledge(
        self,
        parent_code: str,
        child_code: str,
        parent_metrics: Dict[str, float],
        child_metrics: Dict[str, float],
        problem_codes: list,
        improvement_ratio: float,
    ) -> Optional[Dict[str, Any]]:
        """
        用轻量 LLM 总结改进经验

        用结构化 prompt 让 LLM 提取：
        1. 父代因子存在什么问题？
        2. 子代做了哪些关键改进？
        3. 改进效果如何量化？
        """
        prompt = f"""你是一个量化因子知识提取助手。请分析以下因子演化中的改进，提取结构化知识。

## 父代因子代码（改进前）
```python
{parent_code[:1500]}
```

## 子代因子代码（改进后）
```python
{child_code[:1500]}
```

## 父代评估指标
- combined_score: {parent_metrics.get('combined_score', 0):.4f}
- avg_return: {parent_metrics.get('avg_return', 0):.4f}
- avg_calmar: {parent_metrics.get('avg_calmar', 0):.4f}
- worst_year_return: {parent_metrics.get('worst_year_return', 0):.4f}
- worst_drawdown: {parent_metrics.get('worst_drawdown', 0):.4f}
- profitable_folds: {parent_metrics.get('profitable_folds', 0)}
- avg_trades_per_year: {parent_metrics.get('avg_trades_per_year', 0):.2f}
- consistency: {parent_metrics.get('consistency', 0):.4f}
- 问题码: {', '.join(problem_codes) if problem_codes else '无'}

## 子代评估指标
- combined_score: {child_metrics.get('combined_score', 0):.4f}
- avg_return: {child_metrics.get('avg_return', 0):.4f}
- avg_calmar: {child_metrics.get('avg_calmar', 0):.4f}
- worst_year_return: {child_metrics.get('worst_year_return', 0):.4f}
- worst_drawdown: {child_metrics.get('worst_drawdown', 0):.4f}
- profitable_folds: {child_metrics.get('profitable_folds', 0)}
- avg_trades_per_year: {child_metrics.get('avg_trades_per_year', 0):.2f}
- consistency: {child_metrics.get('consistency', 0):.4f}
- 改进幅度: +{improvement_ratio:.1%}

只总结 compute_features(raw_features) 的 raw_features 字段输入、自定义因子列构造、风险惩罚和攻防状态代理。不要建议 Top-K、仓位、止损、现金、调仓或 ETF code 分支；不要把固定年份当作牛熊规避规则。

请输出 JSON 格式的结构化知识（不要输出其他内容）：

```json
{{
  "context_before": "简短描述改进前的问题和当前 ETF 指标（1-2句话）",
  "improvement_action": "描述核心因子表达改进思路和方法（2-3句话）",
  "improvement_result": "描述改进效果，包含当前 ETF 指标变化（1-2句话）",
  "factor_category": "momentum/risk_adjusted_momentum/volatility_defensive/mean_reversion/flow_confirmation/premium_sentiment/multi_timeframe_momentum/regime_proxy/composite 中的一个",
  "tags": ["标签1", "标签2", "标签3", "标签4"],
  "code_example_max3lines": "最关键的3行 raw_features.get(...) 特征列构造代码"
}}
```"""

        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_client.model,
                messages=[
                    {"role": "system", "content": "你是一个精准的量化因子知识提取助手。只输出JSON，不要其他内容。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=800,
            )

            content = response.choices[0].message.content.strip()

            # 提取 JSON
            json_match = re.search(r'\{[\s\S]*\}', content)
            if json_match:
                extracted = json.loads(json_match.group())
                factor_category = extracted.get("factor_category", "unknown")
                tags = extracted.get("tags", [])
                success_rating = compute_writeback_success_rating(
                    parent_metrics,
                    child_metrics,
                    factor_category=factor_category,
                    tags=tags,
                )

                return {
                    "problem_codes": problem_codes,
                    "factor_category": factor_category,
                    "tags": tags,
                    "context_before": extracted.get("context_before", ""),
                    "improvement_action": extracted.get("improvement_action", ""),
                    "improvement_result": extracted.get("improvement_result", ""),
                    "code_example": extracted.get("code_example_max3lines", ""),
                    "search_text": f"{' '.join(problem_codes)} {extracted.get('context_before', '')} {extracted.get('improvement_action', '')}",
                    "success_rating": success_rating,
                    "source": "evolution",
                    "status": "active",
                }

        except Exception as e:
            logger.warning(f"LLM knowledge extraction failed: {e}, falling back to template")

        return self._template_extract_knowledge(
            parent_code, child_code, parent_metrics, child_metrics,
            problem_codes, improvement_ratio
        )

    def writeback(
        self,
        parent_code: str,
        child_code: str,
        parent_metrics: Dict[str, float],
        child_metrics: Dict[str, float],
        problem_codes: Optional[list] = None,
    ) -> Optional[str]:
        """
        执行完整的知识回写流程

        Args:
            parent_code: 父代代码
            child_code: 子代代码
            parent_metrics: 父代指标
            child_metrics: 子代指标
            problem_codes: 问题码

        Returns:
            新知识的 ID，或 None（如果未触发回写）
        """
        if not self.should_writeback(parent_metrics, child_metrics):
            return None

        parent_score = parent_metrics.get("combined_score", 0)
        child_score = child_metrics.get("combined_score", 0)
        improvement_ratio = (child_score - parent_score) / parent_score if parent_score > 0 else 0

        if problem_codes is None:
            problem_codes = []

        # 先加入回写队列
        queue_id = self.kb.add_to_writeback_queue({
            "parent_code": parent_code,
            "child_code": child_code,
            "parent_metrics": parent_metrics,
            "child_metrics": child_metrics,
            "problem_codes": problem_codes,
            "improvement_ratio": improvement_ratio,
        })

        # 提取知识
        knowledge = self.extract_knowledge(
            parent_code, child_code, parent_metrics, child_metrics, problem_codes
        )

        if knowledge is None:
            self.kb.update_writeback_status(queue_id, "skipped")
            return None

        # 写入知识库
        entry_id = self.kb.add_entry(knowledge)

        # 生成嵌入向量并缓存
        try:
            embedding = self.embedder.embed_text(knowledge.get("search_text", ""))
            self.kb.update_embeddings(entry_id, embedding)
            self.kb._save_embedding_cache()
        except Exception as e:
            logger.warning(f"Failed to generate embedding for {entry_id}: {e}")

        # 更新队列状态
        self.kb.update_writeback_status(
            queue_id, "stored",
            knowledge_json=json.dumps(knowledge, ensure_ascii=False)
        )

        logger.info(
            f"Knowledge writeback: {entry_id} "
            f"(improvement: +{improvement_ratio:.1%}, "
            f"score: {parent_score:.3f} → {child_score:.3f})"
        )

        return entry_id

    # ── 辅助方法 ──

    def _detect_category(self, code: str) -> str:
        """从代码中检测 ETF 因子类别"""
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

    def _extract_significant_lines(self, parent_code: str, child_code: str) -> str:
        """提取父代到子代的关键变化行"""
        parent_lines = parent_code.strip().split("\n")
        child_lines = child_code.strip().split("\n")

        # 简单 diff：找新增/变化行
        parent_set = set(line.strip() for line in parent_lines if line.strip())
        child_set = set(line.strip() for line in child_lines if line.strip())

        new_lines = child_set - parent_set

        # 过滤：只保留有意义的代码行
        significant = [
            line for line in new_lines
            if not line.startswith("#") and len(line) > 10
        ]

        return "\n".join(significant[:10])

    def _extract_evolve_block(self, code: str) -> str:
        """从代码中提取 EVOLVE-BLOCK 部分"""
        in_block = False
        block_lines = []

        for line in code.split("\n"):
            if "EVOLVE-BLOCK-END" in line:
                break
            if in_block:
                block_lines.append(line)
            if "EVOLVE-BLOCK-START" in line:
                in_block = True

        if block_lines:
            return "\n".join(block_lines[:15])
        return ""

    def _extract_tags(self, code: str) -> list:
        """从代码中提取标签"""
        tags = []
        code_lower = code.lower()

        tag_map = {
            "returns_5d": "returns_5d",
            "returns_10d": "returns_10d",
            "returns_20d": "returns_20d",
            "returns_60d": "returns_60d",
            "momentum_5d": "momentum_5d",
            "momentum_20d": "momentum_20d",
            "momentum_60d": "momentum_60d",
            "volatility_20d": "volatility_20d",
            "volatility_60d": "volatility_60d",
            "ma5_bias": "ma5_bias",
            "ma10_bias": "ma10_bias",
            "ma20_bias": "ma20_bias",
            "ma60_bias": "ma60_bias",
            "vol_ratio": "vol_ratio",
            "amplitude": "amplitude",
            "amplitude_ma5": "amplitude_ma5",
            "share_chg_pct": "share_chg_pct",
            "nav_premium": "nav_premium",
            "north_money": "north_money",
            "south_money": "south_money",
        }

        for kw, tag in tag_map.items():
            if kw in code_lower:
                tags.append(tag)
        if "+" in code_lower or "-" in code_lower or "*" in code_lower:
            tags.append("multi_factor")
        if "max(" in code_lower or "min(" in code_lower:
            tags.append("soft_gate")

        return list(dict.fromkeys(tags))[:6]
