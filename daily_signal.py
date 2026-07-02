#!/usr/bin/env python3
"""
Daily live signal for the evolved A-share ETF factor.

Workflow:
1. Load Tushare ETF data through the existing project data loader.
2. Score the fixed ETF candidate pool with openevolve_etf_output/best/best_program.py.
3. Produce deterministic top-k target weights and rebalance actions.
4. Ask an LLM to explain the signal without changing the deterministic plan.
5. Optionally send the report to a Feishu custom bot.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import importlib.util
import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd
import requests
from dotenv import find_dotenv, load_dotenv
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from data_loader import ETFDataLoader
from evaluator import TRADEABLE_ETFS
from factor_strategy_adapter import FactorStrategyAdapter, FEATURE_FIELDS


DEFAULT_BEST_PATH = "openevolve_etf_output/best/best_program.py"
DEFAULT_TEMPLATE_PATH = "prompts/daily_signal_advice.j2"
DEFAULT_STATE_FILE = "daily_signal_state.json"
DEFAULT_REPORT_DIR = "daily_signal_reports"
DEFAULT_START_DATE = "20180101"
DEFAULT_TOP_K = 5
DEFAULT_MAX_TOTAL_WEIGHT = 0.85
DEFAULT_REBALANCE_INTERVAL_DAYS = 20


logger = logging.getLogger("daily_signal")

FALLBACK_ETF_NAMES = {
    "510300.SH": "沪深300ETF",
    "510500.SH": "中证500ETF",
    "510050.SH": "上证50ETF",
    "159919.SZ": "沪深300ETF",
    "159915.SZ": "创业板ETF",
    "588000.SH": "科创50ETF",
    "512100.SH": "中证1000ETF",
    "515080.SH": "中证红利ETF",
    "510880.SH": "红利ETF",
    "512890.SH": "红利低波ETF",
    "512800.SH": "银行ETF",
    "512880.SH": "证券ETF",
    "159928.SZ": "消费ETF",
    "512690.SH": "酒ETF",
    "512010.SH": "医药ETF",
    "512480.SH": "半导体ETF",
    "515030.SH": "新能源车ETF",
    "516160.SH": "新能源ETF",
    "515790.SH": "光伏ETF",
    "512660.SH": "军工ETF",
    "515220.SH": "煤炭ETF",
    "512400.SH": "有色金属ETF",
    "512200.SH": "房地产ETF",
}


@dataclass
class RankedETF:
    code: str
    name: str
    score: float
    close: float
    data_date: str
    momentum_20d: float
    momentum_60d: float
    volatility_20d: float
    amplitude: float
    ma20_bias: float


@dataclass
class WeightItem:
    code: str
    name: str
    weight: float


@dataclass
class ActionItem:
    action: str
    code: str
    name: str
    current_weight: float
    target_weight: float
    delta: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate daily ETF factor live signal.")
    parser.add_argument("--best-path", default=DEFAULT_BEST_PATH)
    parser.add_argument("--template", default=DEFAULT_TEMPLATE_PATH)
    parser.add_argument("--state-file", default=DEFAULT_STATE_FILE)
    parser.add_argument("--report-dir", default=DEFAULT_REPORT_DIR)
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", default=datetime.now().strftime("%Y%m%d"))
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--max-total-weight", type=float, default=DEFAULT_MAX_TOTAL_WEIGHT)
    parser.add_argument("--rebalance-interval-days", type=int, default=DEFAULT_REBALANCE_INTERVAL_DAYS)
    parser.add_argument("--force-rebalance", action="store_true")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--no-feishu", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Do not update state or send Feishu message.")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to read state file %s: %s", path, exc)
        return {}


def save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def get_tushare_token() -> str:
    token = os.environ.get("TUSHARE_TOKEN") or os.environ.get("TUSHARE_PRO_TOKEN")
    if not token:
        raise RuntimeError("Missing TUSHARE_TOKEN or TUSHARE_PRO_TOKEN in environment.")
    return token


def load_best_factor(best_path: str):
    """Load best program, returns (func, mode) where mode is 'factor' or 'features'."""
    spec = importlib.util.spec_from_file_location("daily_best_program", best_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load best factor from {best_path}")
    module = importlib.util.module_from_spec(spec)
    module.math = math
    spec.loader.exec_module(module)
    if hasattr(module, "compute_features"):
        return module.compute_features, "features"
    if hasattr(module, "compute_factor"):
        return module.compute_factor, "factor"
    raise RuntimeError(f"{best_path} defines neither compute_features nor compute_factor")


def load_etf_data(start_date: str, end_date: str) -> tuple[Dict[str, pd.DataFrame], Dict[str, str]]:
    loader = ETFDataLoader(token=get_tushare_token())
    etf_data: Dict[str, pd.DataFrame] = {}
    etf_names = dict(FALLBACK_ETF_NAMES)
    try:
        etf_list = loader.get_etf_list(status="L")
        if etf_list is not None and not etf_list.empty:
            for _, row in etf_list.iterrows():
                code = str(row.get("ts_code", ""))
                name = str(row.get("name", "")).strip()
                if code in TRADEABLE_ETFS and name:
                    etf_names[code] = name
    except Exception as exc:
        logger.warning("Failed to load ETF names from Tushare; using fallback names: %s", exc)

    for code in TRADEABLE_ETFS:
        try:
            df = loader.load_etf_data(code, start_date, end_date)
        except Exception as exc:
            logger.warning("Failed to load %s: %s", code, exc)
            continue
        if df is None or df.empty:
            logger.warning("No data for %s", code)
            continue
        etf_data[code] = df
    if not etf_data:
        raise RuntimeError("No ETF data loaded.")
    return etf_data, etf_names


def choose_signal_date(etf_data: Dict[str, pd.DataFrame]) -> pd.Timestamp:
    latest_dates = [df.index.max() for df in etf_data.values() if df is not None and not df.empty]
    if not latest_dates:
        raise RuntimeError("No valid ETF data dates.")
    counts = pd.Series(latest_dates).value_counts().sort_index(ascending=False)
    for date, count in counts.items():
        if count >= max(1, len(TRADEABLE_ETFS) // 2):
            return pd.Timestamp(date)
    return pd.Timestamp(max(latest_dates))


def finite_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except Exception:
        return default
    if not math.isfinite(result):
        return default
    return result


def rank_etfs(
    factor_func,
    etf_data: Dict[str, pd.DataFrame],
    etf_names: Dict[str, str],
    signal_date: pd.Timestamp,
    top_k: int,
    max_total_weight: float,
    rebalance_interval_days: int,
) -> List[RankedETF]:
    adapter = FactorStrategyAdapter(
        factor_func,
        top_k=top_k,
        max_total_weight=max_total_weight,
        rebalance_interval_days=rebalance_interval_days,
    )
    ranked: List[RankedETF] = []
    for code, df in etf_data.items():
        hist = df[df.index <= signal_date]
        if len(hist) < adapter.min_history:
            continue
        features = adapter._extract_features(hist.iloc[-300:])
        score = finite_float(factor_func(features))
        latest = hist.iloc[-1]
        ranked.append(
            RankedETF(
                code=code,
                name=etf_names.get(code, code),
                score=score,
                close=finite_float(latest.get("close", 0.0)),
                data_date=hist.index.max().strftime("%Y-%m-%d"),
                momentum_20d=features.get("momentum_20d", 0.0),
                momentum_60d=features.get("momentum_60d", 0.0),
                volatility_20d=features.get("volatility_20d", 0.0),
                amplitude=features.get("amplitude", 0.0),
                ma20_bias=features.get("ma20_bias", 0.0),
            )
        )
    ranked.sort(key=lambda item: item.score, reverse=True)
    return ranked


def rank_etfs_ml(
    feature_func,
    etf_data: Dict[str, pd.DataFrame],
    etf_names: Dict[str, str],
    signal_date: pd.Timestamp,
    top_k: int,
    max_total_weight: float,
) -> List[RankedETF]:
    """使用 LGBMRanker 截面排序选股"""
    from ml_strategy_adapter import MLStrategyAdapter, MIN_HISTORY

    adapter = MLStrategyAdapter(feature_func)
    # 用 signal_date 之前的所有数据训练模型
    train_df = adapter._build_dataset(etf_data, end_date=signal_date)
    if train_df is None or len(train_df) < 200:
        logger.warning("ML training data insufficient (%d rows), falling back to empty.",
                       0 if train_df is None else len(train_df))
        return []
    adapter._train_ranker(train_df)

    # 对当日截面预测得分
    import numpy as np
    ranked: List[RankedETF] = []
    candidates = []
    for code in sorted(etf_data.keys()):
        df = etf_data.get(code)
        if df is None or signal_date not in df.index:
            continue
        loc = df.index.get_loc(signal_date)
        if loc < MIN_HISTORY:
            continue
        raw_features = adapter._extract_raw_features(df.iloc[:loc + 1])
        try:
            custom_features = feature_func(raw_features)
        except Exception:
            continue
        if not isinstance(custom_features, dict) or not custom_features:
            continue
        feat_vec = [custom_features.get(f, 0.0) for f in adapter._feature_names]
        latest = df.iloc[loc]
        candidates.append((code, feat_vec, raw_features, latest))

    if not candidates:
        return []

    X = pd.DataFrame([c[1] for c in candidates], columns=adapter._feature_names)
    scores = adapter._model.predict(X)

    for i, (code, _, raw_features, latest) in enumerate(candidates):
        ranked.append(RankedETF(
            code=code,
            name=etf_names.get(code, code),
            score=float(scores[i]),
            close=finite_float(latest.get("close", 0.0)),
            data_date=signal_date.strftime("%Y-%m-%d"),
            momentum_20d=raw_features.get("momentum_20d", 0.0),
            momentum_60d=raw_features.get("momentum_60d", 0.0),
            volatility_20d=raw_features.get("volatility_20d", 0.0),
            amplitude=raw_features.get("amplitude", 0.0),
            ma20_bias=raw_features.get("ma20_bias", 0.0),
        ))
    ranked.sort(key=lambda item: item.score, reverse=True)
    return ranked


def parse_weight_map(raw: Any) -> Dict[str, float]:
    if not isinstance(raw, dict):
        return {}
    result = {}
    for code, value in raw.items():
        weight = finite_float(value, default=0.0)
        if weight > 0:
            result[str(code)] = weight
    return result


def should_rebalance(
    state: Dict[str, Any],
    signal_date: pd.Timestamp,
    interval_days: int,
    force: bool,
) -> tuple[bool, str]:
    if force:
        return True, "force_rebalance"
    current_weights = parse_weight_map(state.get("target_weights"))
    if not current_weights:
        return True, "no_previous_target"
    last_date_raw = state.get("last_rebalance_date")
    if not last_date_raw:
        return True, "missing_last_rebalance_date"
    last_date = pd.Timestamp(last_date_raw)
    elapsed_days = (signal_date - last_date).days
    if elapsed_days >= interval_days:
        return True, f"interval_elapsed_{elapsed_days}d"
    return False, f"hold_interval_{elapsed_days}d"


def build_target_weights(
    ranked: List[RankedETF],
    previous_weights: Dict[str, float],
    should_trade: bool,
    top_k: int,
    max_total_weight: float,
) -> Dict[str, float]:
    if not should_trade:
        return dict(previous_weights)
    selected = ranked[:top_k]
    if not selected:
        return {}
    each = max_total_weight / len(selected)
    return {item.code: each for item in selected}


def build_actions(
    current: Dict[str, float],
    target: Dict[str, float],
    etf_names: Dict[str, str],
    threshold: float = 0.0001,
) -> List[ActionItem]:
    actions: List[ActionItem] = []
    for code in sorted(set(current) | set(target)):
        current_weight = current.get(code, 0.0)
        target_weight = target.get(code, 0.0)
        delta = target_weight - current_weight
        if abs(delta) < threshold:
            action = "持有"
        elif delta > 0:
            action = "买入/增持"
        else:
            action = "卖出/减持"
        if action != "持有" or target_weight > 0:
            actions.append(ActionItem(action, code, etf_names.get(code, code), current_weight, target_weight, delta))
    actions.sort(key=lambda item: (item.action == "持有", item.code))
    return actions


def render_template(template_path: str, context: Dict[str, Any]) -> str:
    path = Path(template_path)
    env = Environment(
        loader=FileSystemLoader(str(path.parent or Path("."))),
        undefined=StrictUndefined,
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return env.get_template(path.name).render(**context)


def call_llm(prompt: str) -> Optional[str]:
    api_key = os.environ.get("DAILY_SIGNAL_LLM_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        logger.warning("LLM skipped: missing DAILY_SIGNAL_LLM_API_KEY or DEEPSEEK_API_KEY.")
        return None
    api_base = os.environ.get("DAILY_SIGNAL_LLM_API_BASE", "https://api.deepseek.com/v1")
    model = (
        os.environ.get("DAILY_SIGNAL_LLM_MODEL")
        or os.environ.get("DEEPSEEK_FAST_MODEL_NAME")
        or os.environ.get("DEEPSEEK_MODEL_NAME")
        or "deepseek-chat"
    )
    try:
        from openai import OpenAI
    except Exception as exc:
        logger.warning("LLM skipped: openai package unavailable: %s", exc)
        return None

    client = OpenAI(api_key=api_key, base_url=api_base)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "你是谨慎、可复核的 ETF 轮动交易助理。"},
            {"role": "user", "content": prompt},
        ],
        temperature=float(os.environ.get("DAILY_SIGNAL_LLM_TEMPERATURE", "0.2")),
        max_tokens=int(os.environ.get("DAILY_SIGNAL_LLM_MAX_TOKENS", "1200")),
        timeout=float(os.environ.get("DAILY_SIGNAL_LLM_TIMEOUT", "120")),
    )
    content = response.choices[0].message.content
    return content.strip() if content else None


def format_fallback_advice(context: Dict[str, Any]) -> str:
    top5 = context["top5"]
    actions = context["actions"]
    lines = [
        f"1. 今日结论：信号日 {context['signal_date']}，"
        f"{'触发调仓' if context['should_rebalance'] else '未触发调仓'}；"
        f"top5 {'全部为负，属于相对最优' if context['all_top5_negative'] else '存在正分标的'}。",
        "2. 执行动作：",
    ]
    if actions:
        for item in actions:
            lines.append(
                f"- {item['action']} {item['code']}："
                f"{item.get('name', item['code'])} "
                f"{item['current_weight']:.2%} -> {item['target_weight']:.2%}"
            )
    else:
        lines.append("- 无需交易，维持当前组合。")
    lines.append("3. 风险提示：")
    if context["all_top5_negative"]:
        lines.append("- top5 分数全部为负，说明当前更偏防御选择，不是强趋势进攻信号。")
    if top5:
        max_vol = max(row["volatility_20d"] for row in top5)
        lines.append(f"- top5 中最高 20 日年化波动率约 {max_vol:.2%}，执行时注意回撤。")
    lines.append("- 本报告只使用收盘后数据，交易应放在下一交易日，避免前视偏差。")
    return "\n".join(lines)


def feishu_signature(timestamp: str, secret: str) -> str:
    string_to_sign = f"{timestamp}\n{secret}".encode("utf-8")
    digest = hmac.new(string_to_sign, b"", digestmod=hashlib.sha256).digest()
    return base64.b64encode(digest).decode("utf-8")


def send_feishu(text: str) -> bool:
    webhook = os.environ.get("FEISHU_WEBHOOK_URL") or os.environ.get("FEISHU_BOT_WEBHOOK")
    if not webhook:
        logger.warning("Feishu skipped: missing FEISHU_WEBHOOK_URL or FEISHU_BOT_WEBHOOK.")
        return False
    if not webhook.startswith(("http://", "https://")):
        logger.warning("Feishu skipped: invalid webhook URL format.")
        return False

    payload: Dict[str, Any] = {
        "msg_type": "text",
        "content": {"text": text},
    }
    secret = os.environ.get("FEISHU_SECRET") or os.environ.get("FEISHU_BOT_SECRET")
    if secret:
        timestamp = str(int(time.time()))
        payload["timestamp"] = timestamp
        payload["sign"] = feishu_signature(timestamp, secret)

    try:
        response = requests.post(webhook, json=payload, timeout=30)
    except Exception as exc:
        logger.warning("Feishu failed: %s", exc)
        return False
    if response.status_code >= 400:
        logger.warning("Feishu failed: status=%s body=%s", response.status_code, response.text[:500])
        return False
    try:
        data = response.json()
    except Exception:
        data = {}
    if data and data.get("code") not in (None, 0):
        logger.warning("Feishu returned non-zero code: %s", data)
        return False
    return True


def as_plain_dicts(items: Iterable[Any]) -> List[Dict[str, Any]]:
    return [asdict(item) for item in items]


def build_report_text(context: Dict[str, Any], advice: str) -> str:
    top_lines = []
    for row in context["top5"]:
        top_lines.append(
            f"{row['code']} {row['name']} score={row['score']:.6f} "
            f"mom20={row['momentum_20d']:.2%} vol20={row['volatility_20d']:.2%}"
        )
    target_lines = [
        f"{item['code']} {item['name']} {item['weight']:.2%}" for item in context["target_weights"]
    ] or ["空仓"]
    return (
        f"ETF 每日实盘信号\n"
        f"信号日期：{context['signal_date']}\n"
        f"调仓状态：{'触发' if context['should_rebalance'] else '不触发'}（{context['rebalance_reason']}）\n"
        f"Top5：\n- " + "\n- ".join(top_lines) + "\n"
        f"目标权重：\n- " + "\n- ".join(target_lines) + "\n\n"
        f"LLM 建议：\n{advice}"
    )


def main() -> int:
    args = parse_args()
    setup_logging(args.log_level)
    load_dotenv(find_dotenv(usecwd=True))

    func, mode = load_best_factor(args.best_path)
    etf_data, etf_names = load_etf_data(args.start_date, args.end_date)
    signal_date = choose_signal_date(etf_data)

    if mode == "features":
        logger.info("Using ML (LGBMRanker) mode with compute_features")
        ranked = rank_etfs_ml(
            func, etf_data, etf_names, signal_date,
            args.top_k, args.max_total_weight,
        )
    else:
        logger.info("Using legacy factor mode with compute_factor")
        ranked = rank_etfs(
            func, etf_data, etf_names, signal_date,
            args.top_k, args.max_total_weight, args.rebalance_interval_days,
        )
    if not ranked:
        raise RuntimeError("No ETF candidates ranked.")

    state_path = Path(args.state_file)
    state = load_json(state_path)
    current_weights = parse_weight_map(state.get("target_weights"))
    do_rebalance, rebalance_reason = should_rebalance(
        state,
        signal_date,
        args.rebalance_interval_days,
        args.force_rebalance,
    )
    target_weights_map = build_target_weights(
        ranked,
        current_weights,
        do_rebalance,
        args.top_k,
        args.max_total_weight,
    )
    actions = build_actions(current_weights, target_weights_map, etf_names)

    top5 = ranked[: args.top_k]
    target_items = [
        WeightItem(code=code, name=etf_names.get(code, code), weight=target_weights_map[code])
        for code in sorted(target_weights_map, key=lambda c: target_weights_map[c], reverse=True)
    ]
    context = {
        "signal_date": signal_date.strftime("%Y-%m-%d"),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "candidate_count": len(TRADEABLE_ETFS),
        "loaded_count": len(etf_data),
        "top_k": args.top_k,
        "max_total_weight": args.max_total_weight,
        "rebalance_interval_days": args.rebalance_interval_days,
        "should_rebalance": do_rebalance,
        "rebalance_reason": rebalance_reason,
        "positive_score_count": sum(1 for item in ranked if item.score > 0),
        "all_top5_negative": all(item.score < 0 for item in top5),
        "best_score": ranked[0].score,
        "worst_score": ranked[-1].score,
        "top5": as_plain_dicts(top5),
        "ranking": as_plain_dicts(ranked),
        "target_weights": as_plain_dicts(target_items),
        "actions": as_plain_dicts(actions),
        "best_path": args.best_path,
    }

    prompt = render_template(args.template, context)
    advice = None if args.no_llm else call_llm(prompt)
    if not advice:
        advice = format_fallback_advice(context)
    context["llm_advice"] = advice
    report_text = build_report_text(context, advice)

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"daily_signal_{signal_date.strftime('%Y%m%d')}.json"
    text_path = report_dir / f"daily_signal_{signal_date.strftime('%Y%m%d')}.txt"
    save_json(report_path, context)
    text_path.write_text(report_text, encoding="utf-8")
    logger.info("Wrote report: %s", report_path)
    print(report_text)

    feishu_sent = False
    if not args.no_feishu and not args.dry_run:
        feishu_sent = send_feishu(report_text)
        logger.info("Feishu sent: %s", feishu_sent)

    if not args.dry_run and do_rebalance:
        new_state = {
            "last_signal_date": signal_date.strftime("%Y-%m-%d"),
            "last_rebalance_date": signal_date.strftime("%Y-%m-%d"),
            "target_weights": target_weights_map,
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "last_report": str(report_path),
            "feishu_sent": feishu_sent,
        }
        save_json(state_path, new_state)
        logger.info("Updated state: %s", state_path)
    elif not args.dry_run:
        state["last_signal_date"] = signal_date.strftime("%Y-%m-%d")
        state["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        state["last_report"] = str(report_path)
        state["feishu_sent"] = feishu_sent
        save_json(state_path, state)
        logger.info("Updated state signal date: %s", state_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
