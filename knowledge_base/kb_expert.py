"""
Expert Advisor — 专家 LLM 知识注入模块

通过"专家 LLM"角色调用搜索工具获取外部知识（学术论文、市场动态、新因子思路），
将策略建议转化为知识库条目，打破演化的局部最优。

支持两种触发模式：
1. 独立运行（run_expert_advisor.py）：手动触发知识注入
2. 嵌入演化流程：在知识修剪后或演化停滞时自动触发
"""

import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .kb_manager import KnowledgeBase
from .kb_embedder import KBEmbedder
from .expert_tools import (
    AcademicPaperTool,
    ExpertToolCache,
    MarketRegimeTool,
    TushareFactorTool,
    WebSearchTool,
)

logger = logging.getLogger(__name__)

ETF_FEATURE_FIELDS = {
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

ETF_FACTOR_CATEGORIES = {
    "risk_adjusted_momentum",
    "flow_confirmation",
    "volatility_defensive",
    "mean_reversion",
    "premium_sentiment",
    "multi_timeframe_momentum",
    "regime_proxy",
    "composite",
    "optional_global_flow",
    "unknown",
}

ETF_PROBLEM_CODES = {
    "LOW_SCORE",
    "RETURN_LOW",
    "CALMAR_LOW",
    "DRAWDOWN_HIGH",
    "WORST_PERIOD_LOSS",
    "PROFIT_FOLDS_LOW",
    "TRADE_TOO_LOW",
    "TRADE_TOO_HIGH",
    "CONSISTENCY_LOW",
}

RAW_STOCK_RESEARCH_TERMS = {
    "LightGBM",
    "XGBoost",
    "BERT",
    "ROE",
    "PB",
    "PE",
    "基本面",
    "财务",
    "个股",
    "L2",
    "逐笔",
    "订单",
    "替代数据",
    "新闻情绪",
    "社交媒体",
}

ETF_RESEARCH_QUERIES = {
    "risk_adjusted_momentum": "ETF rotation risk adjusted momentum volatility trend following",
    "flow_confirmation": "ETF fund flow share outstanding momentum confirmation rotation",
    "volatility_defensive": "ETF rotation low volatility drawdown control volatility timing",
    "mean_reversion": "ETF moving average bias mean reversion trend pullback rotation",
    "premium_sentiment": "ETF premium discount NAV premium sentiment rotation",
    "multi_timeframe_momentum": "ETF rotation multi timeframe momentum 20 day 60 day",
    "regime_proxy": "ETF rotation market regime trend volatility moving average proxy",
    "composite": "ETF rotation momentum volatility fund flow premium discount composite factor",
}


class ExpertAdvisor:
    """
    专家 LLM 知识注入器

    主流程：
    1. 分析当前演化状态（best_score, 停滞轮数, 因子类型分布）
    2. Expert LLM 决定搜索策略（市场环境变了？需要新因子类型？瓶颈是什么？）
    3. 调用工具获取外部信息
    4. Expert LLM 将搜索结果转化为结构化知识条目
    5. 写入知识库
    """

    def __init__(
        self,
        config: Dict[str, Any],
        kb: KnowledgeBase,
        embedder: KBEmbedder,
    ):
        """
        Args:
            config: expert_advisor 配置段
            kb: 知识库实例
            embedder: 嵌入向量生成器
        """
        self.config = config
        self.kb = kb
        self.embedder = embedder
        self.max_entries_per_run = config.get("max_entries_per_run", 5)
        self.trace_enabled = bool(config.get("trace_enabled", True))
        self._trace_path = (
            config.get("trace_path")
            or config.get("agent_loop", {}).get("trace_path")
            or "./knowledge_base_etf/expert_advisor_traces.jsonl"
        )

        # 初始化 LLM 客户端
        self.llm_client = self._init_llm_client(config.get("llm", {}))

        # 初始化缓存
        cache_config = config.get("cache", {})
        cache_db_path = cache_config.get("db_path", "./knowledge_base/expert_cache.db")
        cache_ttl = cache_config.get("ttl_seconds", 604800)
        self.cache = ExpertToolCache(db_path=cache_db_path, default_ttl=cache_ttl)

        # 初始化搜索工具
        self.tools = self._init_tools(config.get("tools", {}))

        # 运行统计
        self._last_run_time: Optional[str] = None
        self._total_entries_injected = 0
        self._current_run_id: Optional[str] = None

    def _trace_event(self, event: str, **payload: Any) -> None:
        """Append an Expert Advisor audit event without relying on logging handlers."""
        if not getattr(self, "trace_enabled", False):
            return
        trace_path = getattr(self, "_trace_path", None)
        if not trace_path:
            return

        record = {
            "created_at": datetime.now().isoformat(),
            "run_id": getattr(self, "_current_run_id", None),
            "event": event,
        }
        record.update(self._sanitize_trace_payload(payload))

        try:
            path = Path(trace_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except Exception as exc:
            logger.warning(f"Expert Advisor trace write failed: {exc}")

    def _sanitize_trace_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        safe: Dict[str, Any] = {}
        for key, value in payload.items():
            safe[key] = self._sanitize_trace_value(value)
        return safe

    def _sanitize_trace_value(self, value: Any) -> Any:
        if isinstance(value, str):
            return value[:2000]
        if isinstance(value, (int, float, bool)) or value is None:
            return value
        if isinstance(value, list):
            return [self._sanitize_trace_value(item) for item in value[:20]]
        if isinstance(value, dict):
            return {
                str(key): self._sanitize_trace_value(item)
                for key, item in list(value.items())[:40]
                if "api_key" not in str(key).lower() and "authorization" not in str(key).lower()
            }
        return str(value)[:1000]

    def _init_llm_client(self, llm_config: Dict) -> Optional[Any]:
        try:
            from openai import OpenAI

            api_key = llm_config.get("api_key", "")
            api_base = llm_config.get("api_base", "")
            model = llm_config.get("model", "")

            if not api_key or not api_base:
                logger.warning("Expert LLM not configured (missing api_key or api_base)")
                return None

            client = OpenAI(api_key=api_key, base_url=api_base)
            client.model = model
            return client

        except ImportError:
            logger.warning("openai package not installed")
            return None

    def _init_tools(self, tools_config: Dict) -> Dict[str, Any]:
        tools = {}

        if tools_config.get("market_regime", {}).get("enabled", True):
            tools["market_regime"] = MarketRegimeTool(cache=self.cache)

        if tools_config.get("academic_paper", {}).get("enabled", True):
            max_results = tools_config.get("academic_paper", {}).get("max_results", 5)
            tools["academic_paper"] = AcademicPaperTool(cache=self.cache, max_results=max_results)

        if tools_config.get("web_search", {}).get("enabled", True):
            web_config = tools_config.get("web_search", {})
            max_results = web_config.get("max_results", 3)
            tools["web_search"] = WebSearchTool(
                cache=self.cache,
                max_results=max_results,
                config=web_config,
            )

        if tools_config.get("tushare_factor", {}).get("enabled", True):
            tools["tushare_factor"] = TushareFactorTool(cache=self.cache)

        logger.info(f"Expert Advisor initialized with tools: {list(tools.keys())}")
        return tools

    def run(self, context: Dict[str, Any]) -> List[Dict]:
        """
        执行专家知识注入

        Args:
            context: 演化上下文，包含：
                - best_score: 当前最优分数
                - stagnation_rounds: 连续无改进轮数
                - current_iteration: 当前迭代数
                - best_program_code: 当前最优因子代码
                - factor_categories: 种群中因子类别分布
                - kb_stats: 知识库统计信息
                - topic: (可选) 指定搜索主题

        Returns:
            新注入的知识条目列表
        """
        logger.info("Expert Advisor: starting knowledge injection run")
        start_time = time.time()
        self._current_run_id = f"expert_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        try:
            # Step 1: 分析演化状态
            state_analysis = self._analyze_evolution_state(context)
            logger.info(
                "Expert Advisor event=run_start "
                f"run_id={self._current_run_id} "
                f"context={json.dumps(state_analysis, ensure_ascii=False)[:500]}"
            )
            self._trace_event("run_start", state=state_analysis)

            # Step 2: 制定搜索策略
            if self.config.get("agent_loop", {}).get("enabled", False):
                agent_result = self._run_agent_loop(state_analysis, context)
                entries = agent_result.get("entries", [])
                logger.info(
                    "Expert Advisor event=agent_loop_complete "
                    f"run_id={self._current_run_id} "
                    f"accepted={len(agent_result.get('accepted_evidence', []))} "
                    f"rejected={len(agent_result.get('rejected_evidence', []))} "
                    f"entries={len(entries)}"
                )
                self._trace_event(
                    "agent_loop_complete",
                    accepted=len(agent_result.get("accepted_evidence", [])),
                    rejected=len(agent_result.get("rejected_evidence", [])),
                    entries=len(entries),
                    react_steps=len(agent_result.get("react_trace", [])),
                )
                written_count = self._write_to_kb(entries)

                elapsed = time.time() - start_time
                self._last_run_time = datetime.now().isoformat()
                self._total_entries_injected += written_count
                logger.info(
                    "Expert Advisor event=run_complete "
                    f"run_id={self._current_run_id} "
                    f"written={written_count} "
                    f"elapsed_sec={elapsed:.1f} "
                    f"total_injected={self._total_entries_injected}"
                )
                self._trace_event(
                    "run_complete",
                    written=written_count,
                    elapsed_sec=round(elapsed, 3),
                    total_injected=self._total_entries_injected,
                )
                return entries[:written_count]

            search_plan = self._plan_search_strategy(state_analysis, context)
            logger.info(
                "Expert Advisor event=search_plan "
                f"run_id={self._current_run_id} "
                f"count={len(search_plan)} "
                f"plan={json.dumps(search_plan, ensure_ascii=False)[:800]}"
            )
            self._trace_event("search_plan", count=len(search_plan), plan=search_plan)

            search_plan = self._rewrite_duplicate_search_intents(search_plan)
            search_plan = [item for item in search_plan if not item.get("skip_reason")]

            if not search_plan:
                logger.info(f"Expert Advisor event=no_searches run_id={self._current_run_id}")
                self._trace_event("no_searches")
                return []

            # Step 3: 执行搜索
            search_results = self._execute_searches(search_plan)
            logger.info(
                "Expert Advisor event=search_results "
                f"run_id={self._current_run_id} "
                f"items={sum(len(r['results']) for r in search_results)}"
            )
            self._trace_event(
                "search_results",
                searches=len(search_results),
                items=sum(len(r["results"]) for r in search_results),
            )

            if not search_results or all(len(r["results"]) == 0 for r in search_results):
                logger.info(f"Expert Advisor event=no_search_results run_id={self._current_run_id}")
                self._trace_event("no_search_results", search_count=len(search_results or []))
                return []

            # Step 4: 合成知识条目
            entries = self._synthesize_knowledge(search_results, state_analysis)
            logger.info(
                "Expert Advisor event=synthesized "
                f"run_id={self._current_run_id} "
                f"count={len(entries)}"
            )
            self._trace_event("synthesized", count=len(entries))

            # Step 5: 写入知识库
            written_count = self._write_to_kb(entries)

            elapsed = time.time() - start_time
            self._last_run_time = datetime.now().isoformat()
            self._total_entries_injected += written_count

            logger.info(
                "Expert Advisor event=run_complete "
                f"run_id={self._current_run_id} "
                f"written={written_count} "
                f"elapsed_sec={elapsed:.1f} "
                f"total_injected={self._total_entries_injected}"
            )
            self._trace_event(
                "run_complete",
                written=written_count,
                elapsed_sec=round(elapsed, 3),
                total_injected=self._total_entries_injected,
            )

            return entries[:written_count]
        except Exception as e:
            elapsed = time.time() - start_time
            logger.exception(
                "Expert Advisor event=run_failed "
                f"run_id={self._current_run_id} "
                f"elapsed_sec={elapsed:.1f} "
                f"error={e}"
            )
            self._trace_event("run_failed", elapsed_sec=round(elapsed, 3), error=str(e))
            return []

    def _run_agent_loop(
        self,
        state_analysis: Dict[str, Any],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        from .expert_agent import ExpertAgentLoop

        agent_config = dict(self.config.get("agent_loop", {}))
        agent_config.setdefault("max_entries_per_run", self.max_entries_per_run)
        agent_config.setdefault("dedup", self._get_dedup_config())
        loop = ExpertAgentLoop(
            llm_client=self.llm_client,
            tools=self.tools,
            config=agent_config,
            trace_callback=self._trace_event,
        )
        return loop.run(state_analysis, context)

    def _analyze_evolution_state(self, context: Dict[str, Any]) -> Dict[str, Any]:
        best_score = context.get("best_score", 0)
        stagnation_rounds = context.get("stagnation_rounds", 0)
        current_iteration = context.get("current_iteration", 0)
        factor_categories = context.get("factor_categories", {})
        kb_stats = context.get("kb_stats", {})

        # 判断停滞程度
        if stagnation_rounds >= 50:
            stagnation_level = "severe"
        elif stagnation_rounds >= 20:
            stagnation_level = "moderate"
        elif stagnation_rounds >= 10:
            stagnation_level = "mild"
        else:
            stagnation_level = "none"

        # 判断因子多样性
        total_factors = sum(factor_categories.values()) if factor_categories else 0
        dominant_category = max(factor_categories, key=factor_categories.get) if factor_categories else "unknown"
        diversity_ratio = len(factor_categories) / max(total_factors, 1) if factor_categories else 0

        # 判断知识库健康度
        kb_active = kb_stats.get("total_entries", 0)
        kb_deprecated = kb_stats.get("deprecated_entries", 0)

        return {
            "best_score": best_score,
            "stagnation_level": stagnation_level,
            "stagnation_rounds": stagnation_rounds,
            "current_iteration": current_iteration,
            "dominant_category": dominant_category,
            "factor_diversity": round(diversity_ratio, 3),
            "factor_categories": factor_categories,
            "kb_active_entries": kb_active,
            "kb_deprecated_entries": kb_deprecated,
            "needs_exploration": stagnation_level in ("moderate", "severe"),
            "needs_diversity": diversity_ratio < 0.3,
        }

    def _plan_search_strategy(
        self, state_analysis: Dict[str, Any], context: Dict[str, Any]
    ) -> List[Dict[str, str]]:
        # 如果用户指定了主题，直接构造搜索计划
        topic = context.get("topic")
        if topic:
            return self._plan_from_topic(topic)

        # 使用 Expert LLM 制定搜索策略
        if self.llm_client:
            return self._llm_plan_search(state_analysis, context)

        # Fallback: 基于规则的搜索策略
        return self._rule_based_plan(state_analysis)

    def _plan_from_topic(self, topic: str) -> List[Dict[str, str]]:
        plans = []
        plans.append({"tool": "academic_paper", "query": f"ETF rotation {topic} momentum volatility fund flow premium discount"})
        plans.append({"tool": "web_search", "query": f"A股 ETF 轮动 {topic} 动量 波动 份额 折溢价"})
        plans.append({"tool": "market_regime", "query": "current"})
        return plans

    def _llm_plan_search(
        self, state_analysis: Dict[str, Any], context: Dict[str, Any]
    ) -> List[Dict[str, str]]:
        best_code_snippet = (context.get("best_program_code") or "")[:800]

        prompt = f"""你是一个 A 股 ETF 轮动因子研究专家。基于当前演化系统的状态，制定搜索策略以注入新知识。

当前任务不是个股选股，也不是完整交易策略。系统只演化特征工程函数：
def compute_features(raw_features): ...

可用 ETF 字段只有：
{', '.join(sorted(ETF_FEATURE_FIELDS))}

搜索计划必须围绕 ETF 轮动、行业/宽基 ETF、风险调整动量、波动防守、均线状态代理、份额变化、折溢价、资金流确认、多周期趋势。
不要搜索或建议个股基本面、ROE/PB/PE、L2订单、新闻情绪、BERT、LightGBM/XGBoost、替代数据，除非明确计划把它转译为上述 ETF 字段。

## 当前演化状态
- 最优分数: {state_analysis['best_score']:.3f}
- 停滞程度: {state_analysis['stagnation_level']}（连续{state_analysis['stagnation_rounds']}轮无改进）
- 主导因子类别: {state_analysis['dominant_category']}
- 因子多样性: {state_analysis['factor_diversity']:.2f}
- 知识库活跃条目: {state_analysis['kb_active_entries']}

## 当前最优因子代码片段
```python
{best_code_snippet}
```

## 可用搜索工具
1. academic_paper: 学术论文检索（Semantic Scholar / arXiv）
2. web_search: 网页搜索（量化策略文章、研报）
3. tushare_factor: Tushare 数据接口探索
4. market_regime: 市场环境检测

## 任务
根据当前状态，制定 3-5 个搜索计划。目标是找到能转译为当前 ETF features 的因子结构，打破局部最优。

请输出 JSON 数组格式（不要其他内容）：
```json
[
  {{"tool": "工具名", "query": "搜索词", "reason": "搜索理由"}},
  ...
]
```"""

        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_client.model,
                messages=[
                    {"role": "system", "content": "你是 A 股 ETF 轮动因子研究专家。只输出JSON，不要其他内容。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
                max_tokens=1000,
            )

            content = response.choices[0].message.content.strip()
            json_match = re.search(r'\[[\s\S]*\]', content)
            if json_match:
                plans = json.loads(json_match.group())
                valid_tools = set(self.tools.keys())
                return [
                    {"tool": p["tool"], "query": p["query"]}
                    for p in plans
                    if p.get("tool") in valid_tools and p.get("query")
                ][:5]

        except Exception as e:
            logger.warning(
                "Expert Advisor event=llm_plan_failed "
                f"run_id={self._current_run_id} "
                f"error={e}"
            )

        return self._rule_based_plan(state_analysis)

    def _rule_based_plan(self, state_analysis: Dict[str, Any]) -> List[Dict[str, str]]:
        plans = []

        # 总是检测市场环境
        plans.append({"tool": "market_regime", "query": "current"})

        # 根据停滞程度决定搜索方向
        if state_analysis["needs_exploration"]:
            dominant = state_analysis["dominant_category"]
            alt_query = ETF_RESEARCH_QUERIES.get(
                dominant,
                "ETF rotation momentum volatility fund flow premium discount",
            )
            plans.append({"tool": "academic_paper", "query": alt_query})
            plans.append({"tool": "web_search", "query": f"A股 ETF 轮动 {alt_query} 动量 波动 折溢价 份额"})

        if state_analysis["needs_diversity"]:
            plans.append({"tool": "tushare_factor", "query": "ETF 行情 份额 折溢价 波动率"})
            plans.append({"tool": "web_search", "query": "ETF 轮动 多周期动量 低波动 资金流 确认"})

        # 默认搜索
        if len(plans) <= 1:
            plans.append({"tool": "academic_paper", "query": "ETF rotation risk adjusted momentum low volatility"})
            plans.append({"tool": "web_search", "query": "A股 ETF 轮动 动量 低波动 折溢价"})

        return plans[:5]

    def _execute_searches(self, search_plan: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        results = []

        for plan in search_plan:
            tool_name = plan["tool"]
            query = plan["query"]

            if tool_name not in self.tools:
                logger.warning(f"Tool not available: {tool_name}")
                continue

            try:
                logger.info(
                    "Expert Advisor event=search_start "
                    f"run_id={self._current_run_id} "
                    f"tool={tool_name} "
                    f"query={query[:160]}"
                )
                tool = self.tools[tool_name]
                search_results = tool.search(query)
                results.append({
                    "tool": tool_name,
                    "query": query,
                    "results": search_results,
                })
                if search_results:
                    logger.info(
                        "Expert Advisor event=search_success "
                        f"run_id={self._current_run_id} "
                        f"tool={tool_name} "
                        f"query={query[:160]} "
                        f"count={len(search_results)}"
                    )
                else:
                    logger.info(
                        "Expert Advisor event=search_empty "
                        f"run_id={self._current_run_id} "
                        f"tool={tool_name} "
                        f"query={query[:160]}"
                    )
                self._trace_event(
                    "search_complete",
                    tool=tool_name,
                    query=query,
                    results=len(search_results),
                    sources=[
                        str(item.get("source", ""))[:80]
                        for item in search_results[:5]
                        if isinstance(item, dict)
                    ],
                )
            except Exception as e:
                logger.warning(
                    "Expert Advisor event=search_failed "
                    f"run_id={self._current_run_id} "
                    f"tool={tool_name} "
                    f"query={query[:160]} "
                    f"error={e}"
                )
                self._trace_event(
                    "search_failed",
                    tool=tool_name,
                    query=query,
                    error=str(e),
                )
                results.append({"tool": tool_name, "query": query, "results": []})

            time.sleep(0.5)

        return results

    def _synthesize_knowledge(
        self, search_results: List[Dict[str, Any]], state_analysis: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        total_items = sum(len(group.get("results", [])) for group in search_results)
        logger.info(
            "Expert Advisor event=synthesis_start "
            f"run_id={self._current_run_id} "
            f"groups={len(search_results)} "
            f"items={total_items} "
            f"llm={bool(self.llm_client)}"
        )
        if self.llm_client:
            entries = self._llm_synthesize(search_results, state_analysis)
        else:
            entries = self._template_synthesize(search_results, state_analysis)
        logger.info(
            "Expert Advisor event=synthesis_complete "
            f"run_id={self._current_run_id} "
            f"count={len(entries)}"
        )
        return entries

    def _llm_synthesize(
        self, search_results: List[Dict[str, Any]], state_analysis: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        # 格式化搜索结果
        results_text = self._format_search_results(search_results)

        prompt = f"""你是一个 A 股 ETF 轮动因子研究专家。基于以下搜索结果，提取可操作的因子改进知识。

当前系统只演化 `compute_features(raw_features)` 特征工程函数，不是个股选股，也不是完整交易策略。
可用字段只有：
{', '.join(sorted(ETF_FEATURE_FIELDS))}

你可以借鉴论文、网页或市场状态，但必须转译为上述 ETF features 的公式形态、风险惩罚或状态代理。
禁止把原始个股基本面、ROE/PB/PE、L2订单、BERT/新闻情绪、LightGBM/XGBoost、替代数据、仓位/止损/调仓建议直接写入知识库。

## 当前演化状态
- 主导因子类别: {state_analysis['dominant_category']}
- 停滞程度: {state_analysis['stagnation_level']}
- 需要探索新方向: {state_analysis['needs_exploration']}

## 搜索结果
{results_text}

## 任务
将搜索结果转化为 {self.max_entries_per_run} 条结构化知识条目。每条知识必须包含：
1. 明确的 ETF 因子改进思路
2. 外部知识到当前 ETF features 的映射
3. 可执行的 `raw_features.get(...)` 特征列构造方向
4. 适用的 ETF 状态代理

请输出 JSON 数组（不要其他内容）：
```json
[
  {{
    "context_before": "问题场景描述：什么情况下应用这条知识",
    "improvement_action": "改进方法：具体的因子构造/修改思路",
    "improvement_result": "预期效果：基于文献或实践的预期改进",
    "feature_mapping": "外部研究概念如何映射到 momentum_60d/volatility_20d/share_chg_pct/nav_premium 等字段",
    "factor_category": "risk_adjusted_momentum/flow_confirmation/volatility_defensive/mean_reversion/premium_sentiment/multi_timeframe_momentum/regime_proxy/composite 中的一个",
    "problem_codes": ["LOW_SCORE", "CALMAR_LOW", "DRAWDOWN_HIGH"],
    "tags": ["momentum_60d", "volatility_20d", "multi_factor"],
    "code_example": "mom60 = raw_features.get(\\"momentum_60d\\", 0.0)\\nvol20 = raw_features.get(\\"volatility_20d\\", 0.0)\\nrisk_adj_mom = mom60 / (1.0 + 3.0 * vol20)"
  }}
]
```

重要：
- 每条知识必须能直接指导 compute_features(raw_features) 修改
- code_example 至少包含一个 raw_features.get("允许字段")
- 避免和现有知识重复（当前主导类别是 {state_analysis['dominant_category']}，尽量提供不同方向）
- 适用于 A 股行业 ETF/宽基 ETF 轮动"""

        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_client.model,
                messages=[
                    {"role": "system", "content": "你是 A 股 ETF 轮动因子研究专家。只输出JSON数组，不要其他内容。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.5,
                max_tokens=3000,
            )

            content = response.choices[0].message.content.strip()
            json_match = re.search(r'\[[\s\S]*\]', content)
            if json_match:
                entries = json.loads(json_match.group())
                return self._validate_entries(entries)

        except Exception as e:
            logger.warning(
                "Expert Advisor event=llm_synthesis_failed "
                f"run_id={self._current_run_id} "
                f"error={e}"
            )

        return self._template_synthesize(search_results, state_analysis)

    def _template_synthesize(
        self, search_results: List[Dict[str, Any]], state_analysis: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """模板方式合成知识（无 LLM fallback）"""
        entries = []

        for result_group in search_results:
            tool = result_group["tool"]
            query = result_group["query"]

            for item in result_group["results"][:2]:
                if item.get("type") == "paper":
                    category = self._guess_category_from_query(query)
                    entries.append({
                        "context_before": f"ETF 轮动研究参考（来源: {item.get('source', 'unknown')}）",
                        "improvement_action": (
                            f"将研究主题 [{item.get('title', '')}] 转译为当前 ETF 字段："
                            "用多周期动量表达趋势，用 volatility/amplitude 表达风险拥挤。"
                        ),
                        "improvement_result": f"预期改善 Calmar 和回撤控制；引用数: {item.get('citations', 0)}, 年份: {item.get('year', '')}",
                        "feature_mapping": "trend -> momentum_60d/momentum_20d; risk -> volatility_20d/amplitude",
                        "factor_category": category,
                        "problem_codes": ["CALMAR_LOW"] if state_analysis["needs_exploration"] else [],
                        "tags": ["momentum_60d", "momentum_20d", "volatility_20d", "amplitude"],
                        "code_example": "mom60 = raw_features.get(\"momentum_60d\", 0.0)\nvol20 = raw_features.get(\"volatility_20d\", 0.0)\nrisk_adj_mom = mom60 / (1.0 + 3.0 * vol20)",
                        "source_url": item.get("url", ""),
                    })
                elif item.get("type") == "tushare_api":
                    if any(feature in str(item.get("content", "")) for feature in ETF_FEATURE_FIELDS):
                        entries.append({
                            "context_before": f"ETF 可用数据源: {item.get('title', '')}",
                            "improvement_action": f"仅使用已进入 features 的 ETF 字段做因子表达，不直接引入新个股数据列。",
                            "improvement_result": "保持因子可执行性，避免不可落地字段污染。",
                            "feature_mapping": "use existing ETF feature fields only",
                            "factor_category": self._guess_category_from_query(query),
                            "problem_codes": [],
                            "tags": ["tushare", "momentum_20d", "volatility_20d"],
                            "code_example": "mom20 = raw_features.get(\"momentum_20d\", 0.0)\nvol20 = raw_features.get(\"volatility_20d\", 0.0)\nrisk_adj_mom = mom20 / (1.0 + 2.0 * vol20)",
                        })
                elif item.get("type") == "market_style":
                    entries.append({
                        "context_before": f"ETF 市场状态代理: {item.get('title', '')}",
                        "improvement_action": (
                            f"将市场状态 `{item.get('content', '')}` 转译为 ma20_bias、volatility_20d、"
                            "amplitude 的软门控，而不是固定年份规则或交易层控制。"
                        ),
                        "improvement_result": "提高弱趋势和高波动状态下的回撤控制。",
                        "feature_mapping": "market regime -> ma20_bias + volatility_20d + amplitude",
                        "factor_category": "regime_proxy",
                        "problem_codes": ["DRAWDOWN_HIGH"],
                        "tags": ["ma20_bias", "volatility_20d", "amplitude", "soft_gate"],
                        "code_example": "bias20 = raw_features.get(\"ma20_bias\", 0.0)\nvol20 = raw_features.get(\"volatility_20d\", 0.0)\nregime_bias = bias20 / (1.0 + 2.0 * vol20)",
                    })

        return self._validate_entries(entries)

    def _validate_entries(self, entries: List[Dict]) -> List[Dict[str, Any]]:
        valid = []

        for entry in entries:
            valid_entry, reason = self._validate_entry(entry)
            if not valid_entry:
                logger.info(
                    "Expert Advisor event=entry_rejected "
                    f"run_id={getattr(self, '_current_run_id', None)} "
                    f"reason={reason} "
                    f"category={entry.get('factor_category', '')} "
                    f"action={str(entry.get('improvement_action', ''))[:160]}"
                )
                self._trace_event(
                    "entry_rejected",
                    reason=reason,
                    category=entry.get("factor_category", ""),
                    action=str(entry.get("improvement_action", ""))[:240],
                )
                continue
            if entry.get("factor_category") not in ETF_FACTOR_CATEGORIES:
                entry["factor_category"] = "unknown"
            if not isinstance(entry.get("problem_codes"), list):
                entry["problem_codes"] = []
            entry["problem_codes"] = [
                code for code in entry["problem_codes"] if code in ETF_PROBLEM_CODES
            ]
            if not isinstance(entry.get("tags"), list):
                entry["tags"] = []
            feature_tags = [tag for tag in entry["tags"] if tag in ETF_FEATURE_FIELDS]
            entry["tags"] = list(dict.fromkeys(feature_tags + [tag for tag in entry["tags"] if tag not in RAW_STOCK_RESEARCH_TERMS]))[:8]
            valid.append(entry)

        return valid[:getattr(self, "max_entries_per_run", 5)]

    def _validate_entry(self, entry: Dict[str, Any]) -> tuple[bool, str]:
        if not entry.get("improvement_action"):
            return False, "missing improvement_action"

        combined = json.dumps(entry, ensure_ascii=False)
        has_allowed_feature = any(feature in combined for feature in ETF_FEATURE_FIELDS)
        if not has_allowed_feature:
            return False, "no allowed ETF feature mapping"

        raw_terms = [term for term in RAW_STOCK_RESEARCH_TERMS if term in combined]
        if raw_terms:
            code_example = str(entry.get("code_example", ""))
            feature_mapping = str(entry.get("feature_mapping", ""))
            translated = "features.get" in code_example and any(
                feature in code_example or feature in feature_mapping
                for feature in ETF_FEATURE_FIELDS
            )
            if not translated:
                return False, f"raw stock research terms without ETF translation: {raw_terms}"

        code_example = str(entry.get("code_example", ""))
        if code_example and "features.get" not in code_example:
            return False, "code_example missing features.get"

        forbidden_strategy_terms = ("compute_strategy", "target_weights", "current_holdings", "entry_prices", "STOP_LOSS", "仓位", "止损", "现金", "调仓")
        if any(term in combined for term in forbidden_strategy_terms):
            return False, "contains full strategy or trading-control terms"

        return True, ""

    def _get_dedup_config(self) -> Dict[str, Any]:
        config = getattr(self, "_dedup_config", None)
        if config is not None:
            return config
        return self.config.get("dedup", {}) if hasattr(self, "config") else {}

    def _expert_entry_text(self, entry: Dict[str, Any]) -> str:
        return " ".join(
            str(entry.get(field, ""))
            for field in (
                "factor_category",
                "context_before",
                "improvement_action",
                "improvement_result",
                "code_example",
            )
        ) + " " + " ".join(str(tag) for tag in entry.get("tags", []))

    def _entry_feature_tags(self, entry: Dict[str, Any]) -> set[str]:
        tags = set(entry.get("tags", []) or [])
        text = self._expert_entry_text(entry)
        return {feature for feature in ETF_FEATURE_FIELDS if feature in tags or feature in text}

    def _tag_overlap_ratio(self, left: Dict[str, Any], right: Dict[str, Any]) -> float:
        left_tags = self._entry_feature_tags(left)
        right_tags = self._entry_feature_tags(right)
        if not left_tags or not right_tags:
            return 0.0
        return len(left_tags & right_tags) / max(len(left_tags | right_tags), 1)

    def _cosine_score(self, query_embedding: Any, candidate_embedding: Any) -> float:
        query = np.asarray(query_embedding, dtype=np.float32)
        candidate = np.asarray(candidate_embedding, dtype=np.float32)
        denom = float(np.linalg.norm(query) * np.linalg.norm(candidate))
        if denom == 0.0:
            return 0.0
        return float(np.dot(query, candidate) / denom)

    def _active_expert_entries(self) -> List[Dict[str, Any]]:
        entries = self.kb.get_all_active_entries()
        return [
            entry
            for entry in entries
            if entry.get("source") == "expert_advisor"
            or "expert_advisor_success" in (entry.get("tags", []) or [])
        ]

    def _classify_expert_entry_novelty(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        config = self._get_dedup_config()
        duplicate_similarity = float(config.get("duplicate_similarity", 0.95))
        merge_similarity = float(config.get("merge_similarity", 0.82))
        min_tag_overlap = float(config.get("min_tag_overlap", 0.6))

        candidates = self._active_expert_entries()
        if not candidates:
            return {"action": "write", "matched_entry_id": None, "similarity": 0.0, "tag_overlap": 0.0}

        query_text = self._expert_entry_text(entry)
        query_embedding = self.embedder.embed_text(query_text[:1000])
        candidate_embeddings, valid_ids = self.kb.get_embeddings_by_ids([candidate["id"] for candidate in candidates])
        valid_entries = {candidate["id"]: candidate for candidate in candidates}

        best_seen = {"entry": None, "similarity": 0.0, "tag_overlap": 0.0}
        best_reject = {"entry": None, "similarity": 0.0, "tag_overlap": 0.0}
        best_merge = {"entry": None, "similarity": 0.0, "tag_overlap": 0.0}
        for candidate_id, candidate_embedding in zip(valid_ids, candidate_embeddings):
            candidate = valid_entries[candidate_id]
            similarity = self._cosine_score(query_embedding, candidate_embedding)
            tag_overlap = self._tag_overlap_ratio(entry, candidate)
            if similarity > best_seen["similarity"]:
                best_seen = {"entry": candidate, "similarity": similarity, "tag_overlap": tag_overlap}
            if tag_overlap < min_tag_overlap:
                continue
            if similarity >= duplicate_similarity and similarity > best_reject["similarity"]:
                best_reject = {"entry": candidate, "similarity": similarity, "tag_overlap": tag_overlap}
            elif similarity >= merge_similarity and similarity > best_merge["similarity"]:
                best_merge = {"entry": candidate, "similarity": similarity, "tag_overlap": tag_overlap}

        if best_reject["entry"] is not None:
            return {
                "action": "reject",
                "matched_entry_id": best_reject["entry"]["id"],
                "similarity": best_reject["similarity"],
                "tag_overlap": best_reject["tag_overlap"],
            }
        if best_merge["entry"] is not None:
            return {
                "action": "merge",
                "matched_entry_id": best_merge["entry"]["id"],
                "similarity": best_merge["similarity"],
                "tag_overlap": best_merge["tag_overlap"],
            }
        if best_seen["entry"] is None:
            return {"action": "write", "matched_entry_id": None, "similarity": 0.0, "tag_overlap": 0.0}
        return {
            "action": "write",
            "matched_entry_id": None,
            "similarity": best_seen["similarity"],
            "tag_overlap": best_seen["tag_overlap"],
        }

    def _search_intent_is_covered(self, query: str) -> Dict[str, Any]:
        config = self._get_dedup_config()
        threshold = float(config.get("intent_duplicate_similarity", 0.92))
        candidates = self._active_expert_entries()
        if not candidates:
            return {"covered": False, "matched_entry_id": None, "similarity": 0.0}

        query_embedding = self.embedder.embed_text(query[:1000])
        candidate_embeddings, valid_ids = self.kb.get_embeddings_by_ids([c["id"] for c in candidates])
        if len(candidate_embeddings) == 0:
            return {"covered": False, "matched_entry_id": None, "similarity": 0.0}

        best_id, best_similarity = None, 0.0
        for candidate_id, candidate_embedding in zip(valid_ids, candidate_embeddings):
            similarity = self._cosine_score(query_embedding, candidate_embedding)
            if similarity > best_similarity:
                best_id, best_similarity = candidate_id, similarity

        return {
            "covered": best_similarity >= threshold,
            "matched_entry_id": best_id,
            "similarity": best_similarity,
        }

    def _rewrite_search_query(self, query: str, rewrite_count: int) -> str:
        alternatives = [
            "nav_premium amplitude crowding reversal ETF",
            "amplitude_ma5 ma60_bias repair drawdown ETF",
            "vol_ratio premium sentiment overheating ETF",
            "returns_20d nav_premium volatility_20d stress ETF",
        ]
        return f"{query.strip()} alternative angle {alternatives[rewrite_count % len(alternatives)]}"

    def _rewrite_duplicate_search_intents(self, search_plan: List[Dict[str, str]]) -> List[Dict[str, str]]:
        config = self._get_dedup_config()
        if not config.get("intent_novelty_enabled", True):
            return search_plan

        max_rewrites = int(config.get("max_query_rewrites", 2))
        rewritten_plan = []
        for item in search_plan:
            updated = dict(item)
            query = str(updated.get("query", ""))
            for rewrite_count in range(max_rewrites + 1):
                coverage = self._search_intent_is_covered(query)
                if not coverage["covered"]:
                    if rewrite_count > 0:
                        updated["query"] = query
                        updated["rewrite_count"] = rewrite_count
                    break
                self._trace_event(
                    "search_intent_duplicate",
                    query=query,
                    matched_entry_id=coverage["matched_entry_id"],
                    similarity=round(coverage["similarity"], 3),
                    rewrite_count=rewrite_count,
                )
                if rewrite_count >= max_rewrites:
                    updated["query"] = query
                    updated["skip_reason"] = "covered_by_existing_expert_knowledge"
                    break
                query = self._rewrite_search_query(query, rewrite_count)
                self._trace_event(
                    "search_intent_rewritten",
                    query=query,
                    rewrite_count=rewrite_count + 1,
                )
            rewritten_plan.append(updated)
        return rewritten_plan

    def _write_to_kb(self, entries: List[Dict[str, Any]]) -> int:
        written = 0

        for entry_index, entry in enumerate(entries):
            try:
                # 构建搜索文本
                search_text = (
                    f"{' '.join(entry.get('problem_codes', []))} "
                    f"{entry.get('factor_category', '')} "
                    f"{entry.get('context_before', '')} "
                    f"{entry.get('improvement_action', '')} "
                    f"{' '.join(entry.get('tags', []))}"
                )

                tags = list(dict.fromkeys(
                    list(entry.get("tags", []))
                    + ["expert_advisor", "expert_advisor_success", f"expert_run:{self._current_run_id or 'unknown'}"]
                ))
                source_url = entry.get("source_url", "")
                marker = f"expert_advisor_success:{self._current_run_id or 'unknown'}"
                source_url = f"{source_url} {marker}".strip()

                kb_entry = {
                    "problem_codes": entry.get("problem_codes", []),
                    "factor_category": entry.get("factor_category", "unknown"),
                    "tags": tags,
                    "market_condition": "all",
                    "context_before": entry.get("context_before", ""),
                    "improvement_action": entry.get("improvement_action", ""),
                    "improvement_result": entry.get("improvement_result", ""),
                    "code_example": entry.get("code_example", ""),
                    "search_text": search_text[:2000],
                    "success_rating": 0.5,
                    "source": "expert_advisor",
                    "source_url": source_url,
                    "status": "active",
                }

                dedup_config = self._get_dedup_config()
                if dedup_config.get("enabled", True):
                    decision = self._classify_expert_entry_novelty(kb_entry)
                    if decision["action"] == "reject":
                        logger.info(
                            "Expert Advisor event=entry_duplicate_rejected "
                            f"run_id={self._current_run_id} "
                            f"matched_entry_id={decision['matched_entry_id']} "
                            f"similarity={decision['similarity']:.3f} "
                            f"tag_overlap={decision['tag_overlap']:.3f}"
                        )
                        self._trace_event(
                            "entry_duplicate_rejected",
                            matched_entry_id=decision["matched_entry_id"],
                            similarity=round(decision["similarity"], 3),
                            tag_overlap=round(decision["tag_overlap"], 3),
                            category=kb_entry["factor_category"],
                        )
                        continue
                    if decision["action"] == "merge":
                        merged = self.kb.merge_expert_evidence(decision["matched_entry_id"], kb_entry)
                        logger.info(
                            "Expert Advisor event=entry_duplicate_merged "
                            f"run_id={self._current_run_id} "
                            f"matched_entry_id={decision['matched_entry_id']} "
                            f"merged={merged} "
                            f"similarity={decision['similarity']:.3f} "
                            f"tag_overlap={decision['tag_overlap']:.3f}"
                        )
                        self._trace_event(
                            "entry_duplicate_merged",
                            matched_entry_id=decision["matched_entry_id"],
                            merged=merged,
                            similarity=round(decision["similarity"], 3),
                            tag_overlap=round(decision["tag_overlap"], 3),
                            category=kb_entry["factor_category"],
                        )
                        continue

                self._trace_event(
                    "entry_novelty_accepted",
                    category=kb_entry["factor_category"],
                    tags=tags[:8],
                )

                entry_id = self.kb.add_entry(kb_entry)
                logger.info(
                    "Expert Advisor event=entry_write_success "
                    f"run_id={self._current_run_id} "
                    f"entry_id={entry_id} "
                    f"index={entry_index} "
                    f"category={kb_entry['factor_category']} "
                    f"tags={json.dumps(tags[:8], ensure_ascii=False)}"
                )
                self._trace_event(
                    "entry_write_success",
                    entry_id=entry_id,
                    index=entry_index,
                    category=kb_entry["factor_category"],
                    tags=tags[:8],
                )

                # 生成嵌入向量
                try:
                    embedding = self.embedder.embed_text(search_text[:1000])
                    self.kb.update_embeddings(entry_id, embedding)
                except Exception as e:
                    logger.warning(
                        "Expert Advisor event=entry_embedding_failed "
                        f"run_id={self._current_run_id} "
                        f"entry_id={entry_id} "
                        f"error={e}"
                    )
                    self._trace_event(
                        "entry_embedding_failed",
                        entry_id=entry_id,
                        error=str(e),
                    )

                written += 1

            except Exception as e:
                logger.exception(
                    "Expert Advisor event=entry_write_failed "
                    f"run_id={self._current_run_id} "
                    f"index={entry_index} "
                    f"error={e} "
                    f"entry={json.dumps(entry, ensure_ascii=False)[:500]}"
                )
                self._trace_event(
                    "entry_write_failed",
                    index=entry_index,
                    error=str(e),
                    category=entry.get("factor_category", ""),
                )

        # 保存嵌入缓存
        if written > 0:
            self.kb._save_embedding_cache()

        return written

    def _format_search_results(self, search_results: List[Dict[str, Any]]) -> str:
        lines = []
        for group in search_results:
            lines.append(f"\n### 工具: {group['tool']} | 查询: {group['query']}")
            for i, item in enumerate(group["results"][:5]):
                lines.append(f"  {i+1}. [{item.get('type', '')}] {item.get('title', '')}")
                content = item.get("content", "")
                if content:
                    lines.append(f"     {content[:150]}")
        return "\n".join(lines)

    @staticmethod
    def _guess_category_from_query(query: str) -> str:
        query_lower = query.lower()
        if any(kw in query_lower for kw in ["premium", "discount", "折溢价", "溢价"]):
            return "premium_sentiment"
        if any(kw in query_lower for kw in ["flow", "fund flow", "份额", "资金流"]):
            return "flow_confirmation"
        if any(kw in query_lower for kw in ["volatility", "low volatility", "波动", "drawdown"]):
            return "volatility_defensive"
        if any(kw in query_lower for kw in ["regime", "状态", "均线", "moving average"]):
            return "regime_proxy"
        if any(kw in query_lower for kw in ["multi timeframe", "20 day", "60 day", "多周期"]):
            return "multi_timeframe_momentum"
        if any(kw in query_lower for kw in ["momentum", "动量", "trend"]):
            return "risk_adjusted_momentum"
        return "composite"

    def get_stats(self) -> Dict[str, Any]:
        return {
            "last_run_time": self._last_run_time,
            "total_entries_injected": self._total_entries_injected,
            "tools_available": list(self.tools.keys()),
            "llm_configured": self.llm_client is not None,
        }
