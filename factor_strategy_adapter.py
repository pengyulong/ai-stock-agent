import logging
import math
from typing import Callable, Dict, Any


logger = logging.getLogger(__name__)

import numpy as np


FEATURE_FIELDS = (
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
)


class FactorStrategyAdapter:
    def __init__(
        self,
        factor_func: Callable[[Dict[str, float]], Any],
        top_k: int = 5,
        max_total_weight: float = 0.85,
        min_history: int = 60,
        weight_mode: str = "equal",
        rebalance_interval_days: int = 20,
    ):
        self.factor_func = factor_func
        self.top_k = top_k
        self.max_total_weight = max_total_weight
        self.min_history = min_history
        self.weight_mode = weight_mode
        self.rebalance_interval_days = rebalance_interval_days
        self._last_rebalance_date = None

    def compute_strategy(self, etf_data, current_date, current_holdings, entry_prices):
        if not self._should_rebalance(current_date, current_holdings):
            return dict(current_holdings)

        candidates = []
        factor_errors = []
        eligible_count = 0
        # Per-call adapter overrides (from dict return)
        call_top_k = self.top_k
        call_weight_mode = self.weight_mode
        config_set = False

        for code, df in etf_data.items():
            if df is None or len(df) < self.min_history:
                continue

            eligible_count += 1
            features = self._extract_features(df)
            try:
                result = self.factor_func(features)
            except Exception as exc:
                factor_errors.append((code, exc))
                if len(factor_errors) <= 3:
                    logger.warning("compute_factor failed for %s: %s", code, exc)
                continue

            score, config = self._parse_factor_result(result)
            if score is None:
                continue
            if config and not config_set:
                call_top_k = config.get("top_k", self.top_k)
                call_weight_mode = config.get("weight_mode", self.weight_mode)
                rebalance = config.get("rebalance_days", self.rebalance_interval_days)
                self.rebalance_interval_days = rebalance
                config_set = True
            candidates.append((code, score, features))

        if not candidates:
            if eligible_count > 0 and len(factor_errors) == eligible_count:
                first_code, first_error = factor_errors[0]
                raise RuntimeError(
                    "compute_factor failed for all candidates; "
                    f"first_error={first_code}: {first_error}"
                )
            return {}

        selected = sorted(candidates, key=lambda item: item[1], reverse=True)[: call_top_k]
        self._last_rebalance_date = current_date
        if call_weight_mode == "score":
            return self._score_weights(selected)
        if call_weight_mode == "inverse_volatility":
            return self._inverse_volatility_weights(selected)
        return self._equal_weights(selected)

    def _parse_factor_result(self, result):
        """解析因子返回值：支持 float 或 dict{"score":..., ...}"""
        if isinstance(result, dict):
            score = self._clean_number(result.get("score"))
            config = {k: v for k, v in result.items() if k != "score"}
            return score, config
        return self._clean_number(result), None

    def _should_rebalance(self, current_date, current_holdings) -> bool:
        if not current_holdings:
            return True
        if self._last_rebalance_date is None:
            return True
        elapsed_days = (current_date - self._last_rebalance_date).days
        return elapsed_days >= self.rebalance_interval_days

    def _extract_features(self, df) -> Dict[str, float]:
        latest = df.iloc[-1]
        features = {}
        for field in FEATURE_FIELDS:
            features[field] = self._clean_number(latest[field] if field in latest else 0.0) or 0.0
        return features

    @staticmethod
    def _clean_number(value):
        if isinstance(value, np.generic):
            value = value.item()
        if not isinstance(value, (int, float)):
            return None
        value = float(value)
        if not math.isfinite(value):
            return None
        return value

    def _equal_weights(self, selected):
        weight = self.max_total_weight / len(selected)
        return {code: weight for code, _, _ in selected}

    def _score_weights(self, selected):
        """按因子得分加权分配"""
        min_score = min(s for _, s, _ in selected)
        shifted = [(code, s - min_score + 1e-6, f) for code, s, f in selected]
        total = sum(s for _, s, _ in shifted)
        if total <= 0:
            return self._equal_weights(selected)
        return {code: (s / total) * self.max_total_weight for code, s, _ in shifted}

    def _inverse_volatility_weights(self, selected):
        raw_weights = []
        for code, _, features in selected:
            volatility = features.get("volatility_20d", 0.0)
            if volatility <= 0:
                volatility = 0.2
            raw_weights.append((code, 1.0 / volatility))

        total = sum(weight for _, weight in raw_weights)
        if total <= 0:
            return self._equal_weights(selected)
        return {code: raw / total * self.max_total_weight for code, raw in raw_weights}
