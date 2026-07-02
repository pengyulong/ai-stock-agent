import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from factor_strategy_adapter import FactorStrategyAdapter


def _df(**latest_values):
    index = pd.date_range("2024-01-01", periods=60)
    data = {
        "close": np.linspace(1.0, 2.0, 60),
        "momentum_20d": np.zeros(60),
        "volatility_20d": np.full(60, 0.2),
    }
    for key, value in latest_values.items():
        data.setdefault(key, np.zeros(60))
        data[key][-1] = value
    return pd.DataFrame(data, index=index)


def test_adapter_returns_empty_when_no_candidates():
    adapter = FactorStrategyAdapter(lambda features: features["momentum_20d"])

    assert adapter.compute_strategy({}, pd.Timestamp("2024-03-01"), {}, {}) == {}
    assert adapter.compute_strategy({"510300.SH": _df().iloc[:20]}, pd.Timestamp("2024-03-01"), {}, {}) == {}


def test_adapter_filters_invalid_factor_scores():
    def factor(features):
        return np.nan if features["momentum_20d"] > 0 else 1.0

    adapter = FactorStrategyAdapter(factor, top_k=2, max_total_weight=0.8)
    result = adapter.compute_strategy(
        {
            "bad.SH": _df(momentum_20d=1.0),
            "good.SH": _df(momentum_20d=-1.0),
        },
        pd.Timestamp("2024-03-01"),
        {},
        {},
    )

    assert result == {"good.SH": 0.8}


def test_adapter_raises_when_all_factor_calls_fail():
    def broken_factor(features):
        raise NameError("math is not defined")

    adapter = FactorStrategyAdapter(broken_factor)

    try:
        adapter.compute_strategy(
            {
                "a.SH": _df(momentum_20d=0.1),
                "b.SH": _df(momentum_20d=0.2),
            },
            pd.Timestamp("2024-03-01"),
            {},
            {},
        )
    except RuntimeError as exc:
        message = str(exc)
    else:
        raise AssertionError("Expected RuntimeError when all factor calls fail")

    assert "compute_factor failed for all candidates" in message
    assert "a.SH" in message
    assert "math is not defined" in message


def test_adapter_selects_top_k_by_factor_score():
    adapter = FactorStrategyAdapter(lambda features: features["momentum_20d"], top_k=2, max_total_weight=1.0)

    result = adapter.compute_strategy(
        {
            "low.SH": _df(momentum_20d=0.1),
            "mid.SH": _df(momentum_20d=0.2),
            "high.SH": _df(momentum_20d=0.3),
        },
        pd.Timestamp("2024-03-01"),
        {},
        {},
    )

    assert set(result) == {"mid.SH", "high.SH"}
    assert result == {"high.SH": 0.5, "mid.SH": 0.5}


def test_adapter_equal_weights_do_not_exceed_max_total_weight():
    adapter = FactorStrategyAdapter(lambda features: features["momentum_20d"], top_k=3, max_total_weight=0.75)

    result = adapter.compute_strategy(
        {
            "a.SH": _df(momentum_20d=0.3),
            "b.SH": _df(momentum_20d=0.2),
            "c.SH": _df(momentum_20d=0.1),
        },
        pd.Timestamp("2024-03-01"),
        {},
        {},
    )

    assert math.isclose(sum(result.values()), 0.75)
    assert all(math.isclose(weight, 0.25) for weight in result.values())


def test_adapter_inverse_volatility_weighting_prefers_lower_volatility():
    adapter = FactorStrategyAdapter(
        lambda features: features["momentum_20d"],
        top_k=2,
        max_total_weight=0.8,
        weight_mode="inverse_volatility",
    )

    result = adapter.compute_strategy(
        {
            "low_vol.SH": _df(momentum_20d=0.3, volatility_20d=0.1),
            "high_vol.SH": _df(momentum_20d=0.2, volatility_20d=0.3),
        },
        pd.Timestamp("2024-03-01"),
        {},
        {},
    )

    assert math.isclose(sum(result.values()), 0.8)
    assert result["low_vol.SH"] > result["high_vol.SH"]


def test_adapter_keeps_current_holdings_between_rebalance_dates():
    adapter = FactorStrategyAdapter(
        lambda features: features["momentum_20d"],
        top_k=1,
        max_total_weight=0.8,
        rebalance_interval_days=20,
    )

    initial = adapter.compute_strategy(
        {
            "old_leader.SH": _df(momentum_20d=0.3),
            "new_leader.SH": _df(momentum_20d=0.1),
        },
        pd.Timestamp("2024-03-01"),
        {},
        {},
    )
    held = adapter.compute_strategy(
        {
            "old_leader.SH": _df(momentum_20d=0.1),
            "new_leader.SH": _df(momentum_20d=0.4),
        },
        pd.Timestamp("2024-03-08"),
        initial,
        {},
    )
    rebalanced = adapter.compute_strategy(
        {
            "old_leader.SH": _df(momentum_20d=0.1),
            "new_leader.SH": _df(momentum_20d=0.4),
        },
        pd.Timestamp("2024-03-25"),
        held,
        {},
    )

    assert initial == {"old_leader.SH": 0.8}
    assert held == initial
    assert rebalanced == {"new_leader.SH": 0.8}
