"""
ML 策略适配器：LGBMRanker 截面排序

LLM 演化 compute_features(raw_features) -> dict 提供自定义因子列，
本模块负责：
1. 构建训练数据（日期×ETF×因子列 + 未来收益排名标签）
2. 时序分割训练 LGBMRanker
3. 回测期用模型预测 → Top-K 等权持有
"""

import logging
import math
from typing import Callable, Dict, List, Any, Optional

import numpy as np
import pandas as pd
import lightgbm as lgb

from factor_strategy_adapter import FEATURE_FIELDS

logger = logging.getLogger(__name__)

# ── 配置 ──
FORWARD_DAYS = 20       # 未来收益计算天数
RANK_BINS = 5           # 排名分档数 (0~4)
TOP_K = 5               # 选股数量
MAX_WEIGHT = 0.85       # 最大总仓位
REBALANCE_DAYS = 20     # 调仓间隔
MIN_HISTORY = 60        # ETF最少历史天数
COST_RATE = 0.001       # 单边交易成本（0.1%，ETF费率）


class MLStrategyAdapter:
    """将 compute_features 函数 + LGBMRanker 包装为可回测的策略函数"""

    def __init__(self, feature_func: Callable[[Dict[str, float]], Dict[str, float]]):
        self.feature_func = feature_func
        self._last_rebalance_date = None
        self._model: Optional[lgb.LGBMRanker] = None
        self._feature_names: List[str] = []

    def train_and_backtest(
        self,
        etf_data: Dict[str, pd.DataFrame],
        test_start: str,
        test_end: str,
        min_train_days: int = 252,
    ) -> Dict[str, Any]:
        """
        训练模型并在测试期回测。

        训练集：test_start 之前所有数据（至少 min_train_days）
        测试集：test_start ~ test_end 逐日回测
        """
        test_start_ts = pd.Timestamp(test_start)
        test_end_ts = pd.Timestamp(test_end)

        # 1. 构建全量特征矩阵 + 标签
        train_df = self._build_dataset(etf_data, end_date=test_start_ts)
        if train_df is None or len(train_df) < 200:
            return {"returns": pd.Series(dtype=float), "metrics": {}, "trades": 0}

        # 2. 训练模型
        self._train_ranker(train_df)

        # 3. 测试期回测
        return self._run_backtest(etf_data, test_start_ts, test_end_ts)

    def _build_dataset(
        self, etf_data: Dict[str, pd.DataFrame], end_date: pd.Timestamp
    ) -> Optional[pd.DataFrame]:
        """构建 (日期, ETF, 因子列, 排名标签) 数据集"""
        rows = []
        etf_codes = sorted(etf_data.keys())

        # 收集所有训练期交易日
        all_dates = set()
        for df in etf_data.values():
            valid_dates = df[df.index < end_date].index
            all_dates.update(valid_dates)
        all_dates = sorted(all_dates)

        if len(all_dates) < MIN_HISTORY + FORWARD_DAYS:
            return None

        # 截掉最后 FORWARD_DAYS 天（无法计算未来收益）
        usable_dates = all_dates[MIN_HISTORY: -FORWARD_DAYS]

        for date in usable_dates:
            cross_section = []
            for code in etf_codes:
                df = etf_data.get(code)
                if df is None or date not in df.index:
                    continue
                loc = df.index.get_loc(date)
                if loc < MIN_HISTORY:
                    continue

                # 提取原始特征
                raw_features = self._extract_raw_features(df.iloc[:loc + 1])

                # 调用 LLM 演化的特征函数
                try:
                    custom_features = self.feature_func(raw_features)
                except Exception:
                    continue

                if not isinstance(custom_features, dict) or not custom_features:
                    continue

                # 计算未来20日平均收益（比终点收益更稳定）
                future_end = min(loc + FORWARD_DAYS, len(df) - 1)
                if future_end - loc < 5:
                    continue
                future_closes = df["close"].iloc[loc + 1: future_end + 1]
                fwd_ret = future_closes.mean() / df["close"].iloc[loc] - 1

                row = {"_date": date, "_code": code, "_fwd_ret": fwd_ret}
                row.update(custom_features)
                cross_section.append(row)

            # 截面排名分档
            if len(cross_section) >= 5:
                rets = [r["_fwd_ret"] for r in cross_section]
                ranks = pd.Series(rets).rank(method="first")
                bins = pd.cut(ranks, bins=RANK_BINS, labels=False)
                for i, row in enumerate(cross_section):
                    row["_label"] = int(bins.iloc[i])
                rows.extend(cross_section)

        if not rows:
            return None

        result = pd.DataFrame(rows)
        # 确定特征列名
        self._feature_names = [
            c for c in result.columns if not c.startswith("_")
        ]
        return result

    def _train_ranker(self, train_df: pd.DataFrame):
        """训练 LGBMRanker（带 mild 正则化防过拟合）"""
        X = train_df[self._feature_names].values
        y = train_df["_label"].values
        groups = train_df.groupby("_date").size().values

        self._model = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.05,
            reg_lambda=0.5,
            random_state=42,
            verbose=-1,
        )
        self._model.fit(X, y, group=groups)

    def _run_backtest(
        self,
        etf_data: Dict[str, pd.DataFrame],
        start: pd.Timestamp,
        end: pd.Timestamp,
    ) -> Dict[str, Any]:
        """测试期回测：每 REBALANCE_DAYS 天调仓"""
        # 构建交易日历
        all_dates = set()
        for df in etf_data.values():
            all_dates.update(df[(df.index >= start) & (df.index <= end)].index)
        trading_dates = sorted(all_dates)

        if len(trading_dates) < 20:
            return {"returns": pd.Series(dtype=float), "metrics": {}, "trades": 0}

        etf_codes = sorted(etf_data.keys())
        holdings = {}  # code -> weight
        daily_returns = []
        n_trades = 0
        days_since_rebalance = REBALANCE_DAYS  # 首日触发调仓

        for i, date in enumerate(trading_dates):
            days_since_rebalance += 1
            port_ret = 0.0  # 当日收益（含交易成本扣除）

            # 调仓逻辑
            if days_since_rebalance >= REBALANCE_DAYS or not holdings:
                new_holdings = self._select_topk(etf_data, etf_codes, date)
                if new_holdings:
                    if new_holdings != holdings:
                        n_trades += 1
                        # 扣除换手交易成本
                        all_codes = set(holdings.keys()) | set(new_holdings.keys())
                        turnover = sum(
                            abs(new_holdings.get(c, 0) - holdings.get(c, 0))
                            for c in all_codes
                        )
                        port_ret -= turnover * COST_RATE / 2
                    holdings = new_holdings
                    days_since_rebalance = 0

            # 计算当日持仓收益
            if i < len(trading_dates) - 1:
                next_date = trading_dates[i + 1]
                for code, weight in holdings.items():
                    df = etf_data.get(code)
                    if df is None or date not in df.index or next_date not in df.index:
                        continue
                    today_close = df.loc[date, "close"]
                    next_close = df.loc[next_date, "close"]
                    if today_close > 0:
                        port_ret += (next_close / today_close - 1) * weight

            daily_returns.append(port_ret)

        ret_series = pd.Series(daily_returns, index=trading_dates)
        metrics = self._calc_metrics(ret_series)
        return {"returns": ret_series, "metrics": metrics, "trades": n_trades}

    def _select_topk(
        self,
        etf_data: Dict[str, pd.DataFrame],
        etf_codes: List[str],
        date: pd.Timestamp,
    ) -> Dict[str, float]:
        """对当日截面预测排序，选 Top-K 等权"""
        candidates = []
        for code in etf_codes:
            df = etf_data.get(code)
            if df is None or date not in df.index:
                continue
            loc = df.index.get_loc(date)
            if loc < MIN_HISTORY:
                continue

            raw_features = self._extract_raw_features(df.iloc[:loc + 1])
            try:
                custom_features = self.feature_func(raw_features)
            except Exception:
                continue
            if not isinstance(custom_features, dict) or not custom_features:
                continue

            feat_vec = [custom_features.get(f, 0.0) for f in self._feature_names]
            candidates.append((code, feat_vec))

        if len(candidates) < TOP_K:
            return {}

        X = pd.DataFrame([f for _, f in candidates], columns=self._feature_names)
        scores = self._model.predict(X)

        # Top-K
        top_indices = np.argsort(scores)[-TOP_K:]
        weight = MAX_WEIGHT / TOP_K
        return {candidates[idx][0]: weight for idx in top_indices}

    @staticmethod
    def _extract_raw_features(df: pd.DataFrame) -> Dict[str, float]:
        """从 DataFrame 提取最新一行的原始特征"""
        latest = df.iloc[-1]
        features = {}
        for field in FEATURE_FIELDS:
            val = latest[field] if field in latest.index else 0.0
            if isinstance(val, np.generic):
                val = val.item()
            if not isinstance(val, (int, float)) or not math.isfinite(val):
                val = 0.0
            features[field] = val
        return features

    @staticmethod
    def _calc_metrics(ret_series: pd.Series) -> Dict[str, float]:
        """计算回测指标"""
        if len(ret_series) < 10:
            return {"calmar": 0, "annual_return": 0, "max_drawdown": -1, "sharpe": 0}

        cum_ret = (1 + ret_series).cumprod()
        total_ret = cum_ret.iloc[-1] - 1
        n_days = len(ret_series)
        ann_ret = (1 + total_ret) ** (252 / max(n_days, 1)) - 1

        running_max = cum_ret.cummax()
        drawdown = (cum_ret - running_max) / running_max
        max_dd = drawdown.min()

        ann_vol = ret_series.std() * np.sqrt(252)
        sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
        calmar = ann_ret / abs(max_dd) if max_dd < 0 else ann_ret * 10

        return {
            "calmar": calmar,
            "annual_return": ann_ret,
            "max_drawdown": max_dd,
            "sharpe": sharpe,
            "total_return": total_ret,
            "trading_days": n_days,
        }

