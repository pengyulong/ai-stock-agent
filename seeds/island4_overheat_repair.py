"""岛屿4种子：过热修复方向"""
import math


# EVOLVE-BLOCK-START
def compute_features(raw_features):
    bias20 = raw_features.get("ma20_bias", 0.0)
    bias60 = raw_features.get("ma60_bias", 0.0)
    premium = raw_features.get("nav_premium", 0.0)
    mom60 = raw_features.get("momentum_60d", 0.0)
    vol20 = raw_features.get("volatility_20d", 0.0)

    overheat = max(0.0, bias20 - 0.08) + max(0.0, premium - 0.01)
    discount = max(0.0, -premium - 0.005) * (1.0 if mom60 > 0 else 0.0)
    revert_signal = -bias20 * (1.0 if bias20 < -0.05 else 0.0)
    stable = 1.0 / (1.0 + 5.0 * vol20)

    return {
        "overheat": overheat,
        "discount": discount,
        "revert_signal": revert_signal,
        "stable": stable,
    }
# EVOLVE-BLOCK-END
