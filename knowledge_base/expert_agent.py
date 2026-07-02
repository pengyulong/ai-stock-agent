"""Agentic search loop for Expert Advisor.

This module keeps prompt templates, workflow configuration, and KB write
validation separate. It only produces candidate knowledge entries; the caller
must still run the existing ExpertAdvisor validators before writing to KB.
"""

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from dotenv import find_dotenv, load_dotenv

from .kb_expert import ETF_FACTOR_CATEGORIES, ETF_FEATURE_FIELDS, ETF_PROBLEM_CODES

load_dotenv(find_dotenv(usecwd=True))

logger = logging.getLogger(__name__)


DIRECT_ETF_TERMS = (
    "ETF",
    "etf",
    "ETF轮动",
    "ETF 轮动",
    "行业ETF",
    "行业 ETF",
    "宽基ETF",
    "宽基 ETF",
    "主题ETF",
    "主题 ETF",
    "基金份额",
    "折溢价",
    "申赎",
)

TRANSLATABLE_TERMS = (
    "momentum",
    "动量",
    "trend",
    "趋势",
    "volatility",
    "波动",
    "drawdown",
    "回撤",
    "moving average",
    "均线",
    "fund flow",
    "资金流",
    "premium",
    "discount",
    "折价",
    "溢价",
    "risk adjusted",
    "风险调整",
)

FORBIDDEN_EVIDENCE_TERMS = (
    "ROE",
    "PB",
    "PE",
    "基本面",
    "财务",
    "个股",
    "L2",
    "逐笔",
    "订单",
    "BERT",
    "LightGBM",
    "XGBoost",
    "新闻情绪",
    "社交媒体",
    "仓位",
    "止损",
    "调仓",
    "现金",
)


@dataclass
class EvidenceEvaluation:
    is_relevant: bool
    score: float
    relevance_type: str
    mapped_features: List[str] = field(default_factory=list)
    problem_codes: List[str] = field(default_factory=list)
    evidence_summary: str = ""
    reject_reason: str = ""
    suggested_query: str = ""
    contamination_terms: List[str] = field(default_factory=list)


class ExpertTemplateRenderer:
    def __init__(self, template_dir: Optional[str] = None):
        try:
            from jinja2 import Environment, FileSystemLoader, StrictUndefined
        except ImportError as exc:
            raise ImportError("jinja2 is required for Expert Advisor agent templates") from exc

        default_dir = Path(__file__).resolve().parent / "expert_templates"
        self.template_dir = Path(template_dir or default_dir)
        self.env = Environment(
            loader=FileSystemLoader(str(self.template_dir)),
            undefined=StrictUndefined,
            autoescape=False,
            trim_blocks=True,
            lstrip_blocks=True,
        )

    def render(self, template_name: str, **context: Any) -> str:
        return self.env.get_template(template_name).render(**context)


class ETFRelevanceEvaluator:
    def __init__(
        self,
        llm_client: Optional[Any] = None,
        renderer: Optional[ExpertTemplateRenderer] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.llm_client = llm_client
        self.renderer = renderer or ExpertTemplateRenderer()
        self.config = config or {}
        self.accept_threshold = float(self.config.get("accept_threshold", 0.70))
        self.marginal_threshold = float(self.config.get("marginal_threshold", 0.45))
        self.content_max_chars = int(self.config.get("content_max_chars", 1800))

    def evaluate(self, query: str, tool: str, item: Dict[str, Any]) -> EvidenceEvaluation:
        heuristic = self._heuristic_evaluate(query, item)
        if not self.llm_client:
            return heuristic

        try:
            prompt = self.renderer.render(
                "evidence_evaluation.j2",
                query=query,
                tool=tool,
                item={
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "source": item.get("source", ""),
                    "content": str(item.get("content", ""))[: self.content_max_chars],
                },
                allowed_features=sorted(ETF_FEATURE_FIELDS),
                allowed_problem_codes=sorted(ETF_PROBLEM_CODES),
            )
            response = self.llm_client.chat.completions.create(
                model=self.llm_client.model,
                messages=[
                    {"role": "system", "content": "你是严格的 A 股 ETF 研究证据评估器。只输出 JSON。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=float(self.config.get("temperature", 0.1)),
                max_tokens=int(self.config.get("max_tokens", 1200)),
            )
            parsed = _extract_json_object(response.choices[0].message.content or "")
            llm_eval = self._normalize_evaluation(parsed)
            return self._apply_heuristic_caps(llm_eval, heuristic)
        except Exception as exc:
            logger.warning(f"Expert evidence LLM evaluation failed: {exc}")
            return heuristic

    def _heuristic_evaluate(self, query: str, item: Dict[str, Any]) -> EvidenceEvaluation:
        combined = " ".join(
            [
                query,
                str(item.get("title", "")),
                str(item.get("content", "")),
                str(item.get("url", "")),
            ]
        )
        direct = [term for term in DIRECT_ETF_TERMS if term in combined]
        translatable = [term for term in TRANSLATABLE_TERMS if term.lower() in combined.lower()]
        mapped_features = [feature for feature in ETF_FEATURE_FIELDS if feature in combined]
        contamination_terms = [term for term in FORBIDDEN_EVIDENCE_TERMS if term in combined]
        has_content = bool(str(item.get("content", "")).strip())

        if direct:
            score = 0.72 if has_content else 0.55
            relevance_type = "direct_etf"
        elif translatable or mapped_features:
            score = 0.58 if has_content else 0.45
            relevance_type = "translatable_factor"
        else:
            score = 0.20
            relevance_type = "reject"

        if contamination_terms and not mapped_features and not direct:
            score = min(score, 0.30)
            relevance_type = "reject"

        is_relevant = score >= self.accept_threshold
        suggested_query = ""
        if not is_relevant:
            suggested_query = "A股 行业ETF 轮动策略 动量 风险优化 研报"

        return EvidenceEvaluation(
            is_relevant=is_relevant,
            score=score,
            relevance_type=relevance_type if is_relevant else "reject",
            mapped_features=mapped_features,
            problem_codes=["CALMAR_LOW"] if score >= self.marginal_threshold else [],
            evidence_summary=str(item.get("content") or item.get("title") or "")[:300],
            reject_reason="" if is_relevant else "not enough ETF feature relevance",
            suggested_query=suggested_query,
            contamination_terms=contamination_terms,
        )

    def _normalize_evaluation(self, data: Dict[str, Any]) -> EvidenceEvaluation:
        score = _clamp_float(data.get("score"), 0.0, 1.0)
        mapped_features = [
            feature for feature in data.get("mapped_features", [])
            if feature in ETF_FEATURE_FIELDS
        ] if isinstance(data.get("mapped_features"), list) else []
        problem_codes = [
            code for code in data.get("problem_codes", [])
            if code in ETF_PROBLEM_CODES
        ] if isinstance(data.get("problem_codes"), list) else []
        contamination_terms = data.get("contamination_terms", [])
        if not isinstance(contamination_terms, list):
            contamination_terms = []

        relevance_type = str(data.get("relevance_type", "reject"))
        if relevance_type not in {"direct_etf", "translatable_factor", "market_regime", "reject"}:
            relevance_type = "reject"

        is_relevant = bool(data.get("is_relevant")) and score >= self.accept_threshold
        if not is_relevant:
            relevance_type = "reject"

        return EvidenceEvaluation(
            is_relevant=is_relevant,
            score=score,
            relevance_type=relevance_type,
            mapped_features=mapped_features,
            problem_codes=problem_codes,
            evidence_summary=str(data.get("evidence_summary", ""))[:600],
            reject_reason=str(data.get("reject_reason", ""))[:400],
            suggested_query=str(data.get("suggested_query", ""))[:240],
            contamination_terms=[str(term) for term in contamination_terms[:10]],
        )

    def _apply_heuristic_caps(
        self,
        llm_eval: EvidenceEvaluation,
        heuristic: EvidenceEvaluation,
    ) -> EvidenceEvaluation:
        if heuristic.contamination_terms and not llm_eval.mapped_features and llm_eval.relevance_type != "direct_etf":
            llm_eval.score = min(llm_eval.score, 0.30)
        if heuristic.score <= 0.30 and llm_eval.relevance_type != "direct_etf":
            llm_eval.score = min(llm_eval.score, 0.55)
        if not llm_eval.mapped_features and llm_eval.relevance_type == "translatable_factor":
            llm_eval.score = min(llm_eval.score, 0.65)

        llm_eval.contamination_terms = list(dict.fromkeys(
            heuristic.contamination_terms + llm_eval.contamination_terms
        ))
        llm_eval.is_relevant = llm_eval.score >= self.accept_threshold and llm_eval.relevance_type != "reject"
        if not llm_eval.is_relevant and not llm_eval.reject_reason:
            llm_eval.reject_reason = heuristic.reject_reason or "below relevance threshold"
        return llm_eval


class ExpertAgentLoop:
    def __init__(
        self,
        llm_client: Optional[Any],
        tools: Dict[str, Any],
        config: Optional[Dict[str, Any]] = None,
        trace_callback: Optional[Callable[..., None]] = None,
    ):
        self.llm_client = llm_client
        self.tools = tools
        self.config = config or {}
        self.trace_callback = trace_callback
        template_dir = self.config.get("template_dir")
        self.renderer = ExpertTemplateRenderer(template_dir=template_dir)
        self.evaluator = ETFRelevanceEvaluator(
            llm_client=llm_client,
            renderer=self.renderer,
            config=self.config.get("evaluator", {}),
        )
        self.max_rounds = int(self.config.get("max_search_rounds", 2))
        self.max_queries_per_round = int(self.config.get("max_queries_per_round", 3))
        self.min_accepted_evidence = int(self.config.get("min_accepted_evidence", 2))
        self.max_results_per_query = int(self.config.get("max_results_per_query", 3))
        self.max_entries_per_run = int(self.config.get("max_entries_per_run", 5))
        self.max_steps = int(self.config.get("max_steps", 8))
        self.max_search_actions = int(self.config.get("max_search_actions", 4))
        self.react_temperature = float(self.config.get("react_temperature", 0.2))
        self.react_max_tokens = int(self.config.get("react_max_tokens", 1400))

    def _trace(self, event: str, **payload: Any) -> None:
        if not self.trace_callback:
            return
        try:
            self.trace_callback(event, **payload)
        except Exception as exc:
            logger.warning(f"Expert agent trace callback failed: {exc}")

    @staticmethod
    def _summarize_observation(observation: Dict[str, Any]) -> Dict[str, Any]:
        summary: Dict[str, Any] = {
            "status": observation.get("status"),
        }
        if observation.get("reason"):
            summary["reason"] = str(observation.get("reason", ""))[:300]
        if "evidence_ids" in observation:
            summary["evidence_ids"] = observation.get("evidence_ids", [])[:20]
        if "results" in observation:
            summary["results"] = [
                {
                    "id": item.get("id", ""),
                    "title": str(item.get("title", ""))[:180],
                    "source": item.get("source", ""),
                }
                for item in observation.get("results", [])[:10]
                if isinstance(item, dict)
            ]
        if "evaluations" in observation:
            summary["evaluations"] = [
                {
                    "id": item.get("id", ""),
                    "status": item.get("status", ""),
                    "score": item.get("score"),
                    "relevance_type": item.get("relevance_type", ""),
                    "mapped_features": item.get("mapped_features", [])[:10],
                    "reject_reason": str(item.get("reject_reason", ""))[:240],
                }
                for item in observation.get("evaluations", [])[:20]
                if isinstance(item, dict)
            ]
        if "entry_count" in observation:
            summary["entry_count"] = observation.get("entry_count")
        return summary

    def run(
        self,
        state_analysis: Dict[str, Any],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        if self.config.get("react_enabled", True):
            return self._run_react(state_analysis, context)
        return self._run_staged(state_analysis, context)

    def _run_staged(
        self,
        state_analysis: Dict[str, Any],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        accepted: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []
        plans: List[Dict[str, Any]] = []
        seen_queries = set()

        for round_index in range(self.max_rounds):
            plan = self._plan_search(state_analysis, context, rejected)
            plans.append(plan)
            queries = self._extract_queries(plan)
            if not queries:
                queries = self._fallback_queries(state_analysis)

            for query_plan in queries:
                query_key = (query_plan["tool"], query_plan["query"])
                if query_key in seen_queries:
                    continue
                seen_queries.add(query_key)
                for item in self._search(query_plan):
                    evaluation = self.evaluator.evaluate(
                        query=query_plan["query"],
                        tool=query_plan["tool"],
                        item=item,
                    )
                    evidence = {
                        "query": query_plan["query"],
                        "tool": query_plan["tool"],
                        "title": item.get("title", ""),
                        "url": item.get("url", ""),
                        "source": item.get("source", ""),
                        "content": str(item.get("content", ""))[: self.evaluator.content_max_chars],
                        "raw_item": item,
                        "evaluation": evaluation.__dict__,
                    }
                    if evaluation.is_relevant:
                        accepted.append(evidence)
                    else:
                        rejected.append({
                            "query": query_plan["query"],
                            "title": item.get("title", ""),
                            "reject_reason": evaluation.reject_reason,
                            "suggested_query": evaluation.suggested_query,
                            "score": evaluation.score,
                        })

            logger.info(
                "Expert Advisor event=agent_round_complete "
                f"round={round_index + 1} accepted={len(accepted)} rejected={len(rejected)}"
            )
            self._trace(
                "agent_round_complete",
                round=round_index + 1,
                accepted=len(accepted),
                rejected=len(rejected),
                planned_queries=queries,
            )
            if len(accepted) >= self.min_accepted_evidence:
                break

        entries = self._synthesize_knowledge(state_analysis, accepted)
        return {
            "entries": entries,
            "accepted_evidence": accepted,
            "rejected_evidence": rejected,
            "search_plans": plans,
        }

    def _run_react(
        self,
        state_analysis: Dict[str, Any],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        accepted: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []
        entries: List[Dict[str, Any]] = []
        evidence_store: Dict[str, Dict[str, Any]] = {}
        scratchpad: List[Dict[str, Any]] = []
        search_count = 0
        self._react_state_analysis = state_analysis

        for step_index in range(self.max_steps):
            action = self._next_react_action(
                state_analysis=state_analysis,
                context=context,
                scratchpad=scratchpad,
                counters={
                    "search_count": search_count,
                    "accepted_count": len(accepted),
                    "rejected_count": len(rejected),
                    "entry_count": len(entries),
                },
            )
            action_name = action.get("action", "")
            action_input = action.get("action_input", {})
            if not isinstance(action_input, dict):
                action_input = {}

            observation: Dict[str, Any]
            if action_name == "search":
                if search_count >= self.max_search_actions:
                    observation = {
                        "status": "rejected",
                        "reason": "max_search_actions reached; evaluate existing evidence or finish",
                    }
                else:
                    observation = self._react_search(action_input, evidence_store)
                    search_count += 1
            elif action_name == "evaluate_evidence":
                observation = self._react_evaluate(action_input, evidence_store, accepted, rejected)
            elif action_name == "synthesize_knowledge":
                observation = self._react_synthesize(action_input, evidence_store, accepted)
                entries = observation.get("entries", entries)
            elif action_name == "finish":
                observation = {"status": "finished", "reason": action_input.get("reason", "")}
                scratchpad.append({
                    "thought": action.get("thought", ""),
                    "action": action_name,
                    "action_input": action_input,
                    "observation": observation,
                })
                self._trace(
                    "react_step_complete",
                    step=step_index + 1,
                    action=action_name,
                    action_input=action_input,
                    accepted=len(accepted),
                    rejected=len(rejected),
                    entries=len(entries),
                    observation=self._summarize_observation(observation),
                )
                break
            else:
                observation = {
                    "status": "rejected",
                    "reason": f"unknown action: {action_name}",
                    "allowed_actions": ["search", "evaluate_evidence", "synthesize_knowledge", "finish"],
                }

            scratchpad.append({
                "thought": action.get("thought", ""),
                "action": action_name,
                "action_input": action_input,
                "observation": observation,
            })

            logger.info(
                "Expert Advisor event=react_step_complete "
                f"step={step_index + 1} action={action_name} "
                f"accepted={len(accepted)} rejected={len(rejected)} entries={len(entries)}"
            )
            self._trace(
                "react_step_complete",
                step=step_index + 1,
                action=action_name,
                action_input=action_input,
                accepted=len(accepted),
                rejected=len(rejected),
                entries=len(entries),
                observation=self._summarize_observation(observation),
            )
            if entries:
                break

        if not entries and accepted:
            entries = self._synthesize_knowledge(state_analysis, accepted)
            self._trace(
                "react_fallback_synthesize",
                accepted=len(accepted),
                entries=len(entries),
            )

        self._trace(
            "react_complete",
            accepted=len(accepted),
            rejected=len(rejected),
            entries=len(entries),
            steps=len(scratchpad),
        )

        return {
            "entries": entries,
            "accepted_evidence": accepted,
            "rejected_evidence": rejected,
            "search_plans": [],
            "react_trace": scratchpad,
        }

    def _next_react_action(
        self,
        state_analysis: Dict[str, Any],
        context: Dict[str, Any],
        scratchpad: List[Dict[str, Any]],
        counters: Dict[str, int],
    ) -> Dict[str, Any]:
        if not self.llm_client:
            return self._fallback_react_action(scratchpad, counters, state_analysis)

        prompt = self.renderer.render(
            "react_agent.j2",
            state=state_analysis,
            best_program_code=(context.get("best_program_code") or "")[:1200],
            scratchpad=scratchpad[-6:],
            counters=counters,
            limits={"max_search_actions": self.max_search_actions},
            allowed_features=sorted(ETF_FEATURE_FIELDS),
            allowed_problem_codes=sorted(ETF_PROBLEM_CODES),
            allowed_categories=sorted(ETF_FACTOR_CATEGORIES),
        )
        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_client.model,
                messages=[
                    {"role": "system", "content": "你是 A 股 ETF ReAct agent。每次只输出一个 JSON object。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.react_temperature,
                max_tokens=self.react_max_tokens,
            )
            parsed = _extract_json_object(response.choices[0].message.content or "")
            if parsed.get("action"):
                return parsed
        except Exception as exc:
            logger.warning(f"Expert ReAct action generation failed: {exc}")
        return self._fallback_react_action(scratchpad, counters, state_analysis)

    def _fallback_react_action(
        self,
        scratchpad: List[Dict[str, Any]],
        counters: Dict[str, int],
        state_analysis: Dict[str, Any],
    ) -> Dict[str, Any]:
        if counters.get("accepted_count", 0) >= self.min_accepted_evidence:
            return {
                "thought": "已有足够合格证据，可以生成知识候选。",
                "action": "synthesize_knowledge",
                "action_input": {"evidence_ids": ["accepted"]},
            }
        if counters.get("search_count", 0) >= self.max_search_actions:
            return {
                "thought": "搜索次数已达上限，结束本轮。",
                "action": "finish",
                "action_input": {"reason": "max search actions reached"},
            }
        last_search = next((step for step in reversed(scratchpad) if step.get("action") == "search"), None)
        if last_search and counters.get("accepted_count", 0) == 0:
            return {
                "thought": "已有搜索结果，先评估证据质量。",
                "action": "evaluate_evidence",
                "action_input": {"evidence_ids": "all"},
            }
        fallback_queries = self._fallback_queries(state_analysis)
        fallback_query = fallback_queries[0] if fallback_queries else {
            "tool": "web_search",
            "query": "A股 行业ETF 轮动策略 动量 风险优化 研报",
        }
        return {
            "thought": "需要先检索 A股 ETF 轮动相关证据。",
            "action": "search",
            "action_input": fallback_query,
        }

    def _react_search(
        self,
        action_input: Dict[str, Any],
        evidence_store: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        query_plan = {
            "tool": str(action_input.get("tool", "web_search")),
            "query": str(action_input.get("query", "")),
        }
        if query_plan["tool"] not in self.tools or not query_plan["query"]:
            return {"status": "rejected", "reason": "invalid search action_input", "input": action_input}

        results = self._search(query_plan)
        ids = []
        for item in results:
            evidence_id = f"e{len(evidence_store) + 1}"
            evidence_store[evidence_id] = {
                "id": evidence_id,
                "query": query_plan["query"],
                "tool": query_plan["tool"],
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "source": item.get("source", ""),
                "content": str(item.get("content", ""))[: self.evaluator.content_max_chars],
                "raw_item": item,
            }
            ids.append(evidence_id)
        return {
            "status": "ok",
            "evidence_ids": ids,
            "results": [
                {
                    "id": evidence_id,
                    "title": evidence_store[evidence_id]["title"][:160],
                    "source": evidence_store[evidence_id]["source"],
                    "content_preview": evidence_store[evidence_id]["content"][:240],
                }
                for evidence_id in ids
            ],
        }

    def _react_evaluate(
        self,
        action_input: Dict[str, Any],
        evidence_store: Dict[str, Dict[str, Any]],
        accepted: List[Dict[str, Any]],
        rejected: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        evidence_ids = action_input.get("evidence_ids", [])
        if evidence_ids == "all":
            evidence_ids = list(evidence_store.keys())
        if not isinstance(evidence_ids, list):
            evidence_ids = []

        accepted_ids = {item.get("id") for item in accepted}
        rejected_ids = {item.get("id") for item in rejected}
        observations = []
        for evidence_id in evidence_ids:
            item = evidence_store.get(str(evidence_id))
            if not item or evidence_id in accepted_ids or evidence_id in rejected_ids:
                continue
            evaluation = self.evaluator.evaluate(
                query=item["query"],
                tool=item["tool"],
                item=item["raw_item"],
            )
            item["evaluation"] = evaluation.__dict__
            if evaluation.is_relevant:
                accepted.append(item)
                status = "accepted"
            else:
                rejected.append({
                    **item,
                    "reject_reason": evaluation.reject_reason,
                    "suggested_query": evaluation.suggested_query,
                    "score": evaluation.score,
                })
                status = "rejected"
            observations.append({
                "id": evidence_id,
                "status": status,
                "score": evaluation.score,
                "relevance_type": evaluation.relevance_type,
                "mapped_features": evaluation.mapped_features,
                "reject_reason": evaluation.reject_reason,
                "suggested_query": evaluation.suggested_query,
            })
        return {"status": "ok", "evaluations": observations}

    def _react_synthesize(
        self,
        action_input: Dict[str, Any],
        evidence_store: Dict[str, Dict[str, Any]],
        accepted: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        evidence_ids = action_input.get("evidence_ids", [])
        if evidence_ids == "accepted":
            selected = accepted
        elif isinstance(evidence_ids, list):
            selected = [
                item for item in accepted
                if item.get("id") in {str(evidence_id) for evidence_id in evidence_ids}
            ]
        else:
            selected = accepted
        entries = self._synthesize_knowledge(
            getattr(self, "_react_state_analysis", {}),
            selected or accepted,
        )
        return {"status": "ok", "entries": entries, "entry_count": len(entries)}

    def _plan_search(
        self,
        state_analysis: Dict[str, Any],
        context: Dict[str, Any],
        rejected: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not self.llm_client:
            return {"diagnosis": "rule fallback", "intents": [{"queries": self._fallback_queries(state_analysis)}]}

        prompt = self.renderer.render(
            "search_intent.j2",
            state=state_analysis,
            best_program_code=(context.get("best_program_code") or "")[:1200],
            rejection_feedback=rejected[-6:],
            max_queries=self.max_queries_per_round,
            allowed_features=sorted(ETF_FEATURE_FIELDS),
            allowed_categories=sorted(ETF_FACTOR_CATEGORIES),
        )
        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_client.model,
                messages=[
                    {"role": "system", "content": "你是 A 股 ETF AgenticSearch 搜索规划器。只输出 JSON。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=float(self.config.get("planner_temperature", 0.4)),
                max_tokens=int(self.config.get("planner_max_tokens", 1600)),
            )
            return _extract_json_object(response.choices[0].message.content or "")
        except Exception as exc:
            logger.warning(f"Expert agent search planning failed: {exc}")
            return {"diagnosis": "planner failed", "intents": [{"queries": self._fallback_queries(state_analysis)}]}

    def _extract_queries(self, plan: Dict[str, Any]) -> List[Dict[str, str]]:
        queries: List[Dict[str, str]] = []
        valid_tools = set(self.tools.keys())
        for intent in plan.get("intents", []):
            for item in intent.get("queries", []):
                tool = item.get("tool")
                query = item.get("query")
                if tool in valid_tools and query:
                    queries.append({"tool": tool, "query": str(query), "reason": str(item.get("reason", ""))})
                if len(queries) >= self.max_queries_per_round:
                    return queries
        return queries

    def _fallback_queries(self, state_analysis: Dict[str, Any]) -> List[Dict[str, str]]:
        dominant = state_analysis.get("dominant_category", "composite")
        if dominant == "flow_confirmation":
            query = "A股 ETF 轮动 基金份额 资金流 动量 确认 研报"
        elif dominant == "premium_sentiment":
            query = "A股 ETF 折溢价 轮动 动量 风险控制 研报"
        else:
            query = "A股 行业ETF 轮动策略 动量 风险优化 研报"
        tools = [tool for tool in ["web_search", "academic_paper", "market_regime"] if tool in self.tools]
        return [{"tool": tool, "query": "current" if tool == "market_regime" else query} for tool in tools][: self.max_queries_per_round]

    def _search(self, query_plan: Dict[str, str]) -> List[Dict[str, Any]]:
        tool_name = query_plan["tool"]
        tool = self.tools.get(tool_name)
        if not tool:
            return []
        try:
            results = tool.search(query_plan["query"])
            self._trace(
                "agent_search_complete",
                tool=tool_name,
                query=query_plan["query"],
                results=len(results),
                sources=[
                    str(item.get("source", ""))[:80]
                    for item in results[: self.max_results_per_query]
                    if isinstance(item, dict)
                ],
            )
            return results[: self.max_results_per_query]
        except Exception as exc:
            logger.warning(
                "Expert Advisor event=agent_search_failed "
                f"tool={tool_name} query={query_plan['query'][:160]} error={exc}"
            )
            self._trace(
                "agent_search_failed",
                tool=tool_name,
                query=query_plan["query"],
                error=str(exc),
            )
            return []

    def _synthesize_knowledge(
        self,
        state_analysis: Dict[str, Any],
        accepted_evidence: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not accepted_evidence:
            return []
        if not self.llm_client:
            return _template_entries_from_evidence(accepted_evidence, self.max_entries_per_run)

        prompt = self.renderer.render(
            "knowledge_synthesis.j2",
            state=state_analysis,
            accepted_evidence=accepted_evidence[: int(self.config.get("max_evidence_for_synthesis", 6))],
            allowed_features=sorted(ETF_FEATURE_FIELDS),
            allowed_categories=sorted(ETF_FACTOR_CATEGORIES),
            allowed_problem_codes=sorted(ETF_PROBLEM_CODES),
            max_entries=self.max_entries_per_run,
        )
        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_client.model,
                messages=[
                    {"role": "system", "content": "你是 A 股 ETF 知识库条目生成器。只输出 JSON 数组。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=float(self.config.get("synthesis_temperature", 0.3)),
                max_tokens=int(self.config.get("synthesis_max_tokens", 3000)),
            )
            parsed = _extract_json_array(response.choices[0].message.content or "")
            return parsed[: self.max_entries_per_run]
        except Exception as exc:
            logger.warning(f"Expert agent knowledge synthesis failed: {exc}")
            return _template_entries_from_evidence(accepted_evidence, self.max_entries_per_run)


def _extract_json_object(text: str) -> Dict[str, Any]:
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return {}
    parsed = json.loads(match.group())
    return parsed if isinstance(parsed, dict) else {}


def _extract_json_array(text: str) -> List[Dict[str, Any]]:
    match = re.search(r"\[[\s\S]*\]", text)
    if not match:
        return []
    parsed = json.loads(match.group())
    return parsed if isinstance(parsed, list) else []


def _clamp_float(value: Any, lower: float, upper: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return lower
    return min(max(number, lower), upper)


def _template_entries_from_evidence(evidence: List[Dict[str, Any]], max_entries: int) -> List[Dict[str, Any]]:
    entries = []
    for item in evidence[:max_entries]:
        evaluation = item.get("evaluation", {})
        features = evaluation.get("mapped_features") or ["momentum_60d", "volatility_20d"]
        primary = features[0] if features else "momentum_60d"
        secondary = features[1] if len(features) > 1 else "volatility_20d"
        entries.append({
            "context_before": f"ETF 轮动搜索证据: {item.get('title', '')}",
            "improvement_action": f"将证据转译为 {primary} 与 {secondary} 的风险调整因子表达。",
            "improvement_result": evaluation.get("evidence_summary", "预期改善 Calmar 和回撤控制。"),
            "feature_mapping": f"evidence -> {primary}, {secondary}",
            "factor_category": "risk_adjusted_momentum",
            "problem_codes": evaluation.get("problem_codes") or ["CALMAR_LOW"],
            "tags": list(dict.fromkeys(features)),
            "code_example": (
                f"main = features.get(\"{primary}\", 0.0)\n"
                f"risk = features.get(\"{secondary}\", 0.0)\n"
                "score = main - 0.8 * risk"
            ),
            "source_url": item.get("url", ""),
        })
    return entries
