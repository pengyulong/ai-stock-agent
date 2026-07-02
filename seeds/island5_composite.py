"""岛屿5种子：复合稳健方向"""
import math


# EVOLVE-BLOCK-START
def compute_features(raw_features):
    mom20 = raw_features.get("momentum_20d", 0.0)
    mom60 = raw_features.get("momentum_60d", 0.0)
    vol20 = raw_features.get("volatility_20d", 0.0)
    amp = raw_features.get("amplitude", 0.0)
    bias20 = raw_features.get("ma20_bias", 0.0)
    flow = raw_features.get("share_chg_pct", 0.0)

    trend = mom20 * 0.3 + mom60 * 0.4
    support = bias20 * (1.0 if flow > 0 else 0.0) + max(0.0, flow)
    defense = 1.0 / (1.0 + 3.0 * vol20 + 2.0 * amp)
    composite = trend * defense + support * 0.3

    return {
        "trend": trend,
        "support": support,
        "defense": defense,
        "composite": composite,
    }
# EVOLVE-BLOCK-END
