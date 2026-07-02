import logging
import sys
import textwrap
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluator import ETFStrategyEvaluator


class FailingStressBacktester:
    def run_backtest(self, strategy_func, start_date, end_date):
        if start_date.startswith("2022"):
            raise RuntimeError("stress backtest exploded")
        return {
            "metrics": {
                "annual_return": 0.1,
                "max_drawdown": -0.1,
                "calmar": 1.0,
                "sharpe": 1.0,
            },
            "trades": 10,
        }


def test_evaluate_logs_fast_precheck_exceptions(caplog):
    evaluator = object.__new__(ETFStrategyEvaluator)
    evaluator.backtester = FailingStressBacktester()

    # Mock _load_module to return a module with compute_strategy
    class _MockModule:
        @staticmethod
        def compute_strategy(etf_data, current_date, current_holdings, entry_prices):
            return {}
    evaluator._load_module = lambda path: _MockModule
    evaluator._sanity_check = lambda strategy_func: (True, "", "")

    with caplog.at_level(logging.WARNING):
        result = evaluator.evaluate("unused.py")

    assert result["score"] > 0
    assert "快速预评估 2022 回测异常" in caplog.text
    assert "stress backtest exploded" in caplog.text


def test_load_strategy_provides_standard_strategy_globals(tmp_path):
    strategy_path = tmp_path / "generated_strategy.py"
    strategy_path.write_text(
        textwrap.dedent(
            """
            def compute_strategy(etf_data, current_date, current_holdings, entry_prices):
                values = np.array([1.0, 2.0, 3.0])
                frame = pd.DataFrame({"value": values})
                annotations = Dict[str, float]
                return {next(iter(etf_data.keys())): float(frame["value"].mean() / len(annotations.__args__))}
            """
        ),
        encoding="utf-8",
    )
    evaluator = object.__new__(ETFStrategyEvaluator)

    strategy_func = evaluator._load_strategy(str(strategy_path))
    result = strategy_func(
        {"510300.SH": pd.DataFrame({"close": [1.0]}, index=pd.date_range("2024-01-01", periods=1))},
        pd.Timestamp("2024-01-01"),
        {},
        {},
    )

    assert result == {"510300.SH": 1.0}


def test_load_strategy_provides_math_to_generated_factor(tmp_path):
    strategy_path = tmp_path / "generated_factor_math.py"
    strategy_path.write_text(
        textwrap.dedent(
            """
            def compute_factor(features):
                score = features.get("momentum_20d", 0.0)
                if math.isnan(score) or math.isinf(score):
                    return 0.0
                return float(score)
            """
        ),
        encoding="utf-8",
    )
    evaluator = object.__new__(ETFStrategyEvaluator)

    strategy_func = evaluator._load_strategy(str(strategy_path))
    result = strategy_func(
        {
            "high.SH": pd.DataFrame(
                {
                    "close": [1.0] * 60,
                    "momentum_20d": [0.4] * 60,
                    "volatility_20d": [0.1] * 60,
                },
                index=pd.date_range("2024-01-01", periods=60),
            )
        },
        pd.Timestamp("2024-03-01"),
        {},
        {},
    )

    assert result == {"high.SH": 0.85}


def test_load_strategy_wraps_compute_factor_with_adapter(tmp_path):
    strategy_path = tmp_path / "generated_factor.py"
    strategy_path.write_text(
        textwrap.dedent(
            """
            def compute_factor(features):
                values = np.array([features.get("momentum_20d", 0.0), features.get("share_chg_pct", 0.0)])
                frame = pd.DataFrame({"value": values})
                return float(frame["value"].sum() - features.get("volatility_20d", 0.0))
            """
        ),
        encoding="utf-8",
    )
    evaluator = object.__new__(ETFStrategyEvaluator)

    strategy_func = evaluator._load_strategy(str(strategy_path))
    result = strategy_func(
        {
            "low.SH": pd.DataFrame(
                {
                    "close": [1.0] * 60,
                    "momentum_20d": [0.1] * 60,
                    "share_chg_pct": [0.0] * 60,
                    "volatility_20d": [0.1] * 60,
                },
                index=pd.date_range("2024-01-01", periods=60),
            ),
            "high.SH": pd.DataFrame(
                {
                    "close": [1.0] * 60,
                    "momentum_20d": [0.4] * 60,
                    "share_chg_pct": [0.1] * 60,
                    "volatility_20d": [0.1] * 60,
                },
                index=pd.date_range("2024-01-01", periods=60),
            ),
        },
        pd.Timestamp("2024-03-01"),
        {},
        {},
    )

    assert result["high.SH"] == 0.425
    assert result["low.SH"] == 0.425


# ── ML 路径快速预评估测试 ──────────────────────────────────


class _MockMLAdapter:
    """Mock MLStrategyAdapter for pre-eval testing."""

    def __init__(self, stress_dd: float = -0.1, stress_ret: float = 0.1, raise_on_stress: bool = False):
        self._stress_dd = stress_dd
        self._stress_ret = stress_ret
        self._raise_on_stress = raise_on_stress
        self.fold_calls: list = []

    def train_and_backtest(self, etf_data, test_start, test_end):
        if test_start.startswith("2022"):
            if self._raise_on_stress:
                raise RuntimeError("ML pre-eval exploded")
            return {
                "metrics": {
                    "annual_return": self._stress_ret,
                    "max_drawdown": self._stress_dd,
                    "calmar": 0.5,
                    "sharpe": 0.5,
                },
                "trades": 10,
            }
        # Non-stress fold
        self.fold_calls.append(test_start)
        return {
            "metrics": {
                "annual_return": 0.15,
                "max_drawdown": -0.12,
                "calmar": 1.2,
                "sharpe": 1.0,
            },
            "trades": 12,
        }


def test_ml_pre_eval_short_circuits_on_large_drawdown(monkeypatch):
    """ML pre-eval should return early_fail when 2022 drawdown < -30%."""
    import evaluator as ev_mod

    evaluator = object.__new__(ETFStrategyEvaluator)
    evaluator.etf_data = {}

    bad_adapter = _MockMLAdapter(stress_dd=-0.35, stress_ret=-0.2)
    monkeypatch.setattr(ev_mod, "MLStrategyAdapter", lambda func: bad_adapter)

    result = evaluator._evaluate_ml(lambda rf: {"x": 1.0})

    assert result["score"] == 0.02
    assert result["metrics"]["failure_type"] == "early_drawdown_fail"
    # Should NOT have run full CV folds
    assert len(bad_adapter.fold_calls) == 0


def test_ml_pre_eval_falls_back_on_exception(monkeypatch, caplog):
    """ML pre-eval exception should fall back to full 6-fold CV."""
    import evaluator as ev_mod

    evaluator = object.__new__(ETFStrategyEvaluator)
    evaluator.etf_data = {}

    exploding_adapter = _MockMLAdapter(raise_on_stress=True)
    monkeypatch.setattr(ev_mod, "MLStrategyAdapter", lambda func: exploding_adapter)

    with caplog.at_level(logging.WARNING):
        result = evaluator._evaluate_ml(lambda rf: {"x": 1.0})

    # Should have continued to full CV
    assert result["score"] > 0
    assert len(exploding_adapter.fold_calls) > 0
    assert "ML 快速预评估异常" in caplog.text
