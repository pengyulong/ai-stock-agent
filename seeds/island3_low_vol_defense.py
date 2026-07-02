"""岛屿3种子：低波防御方向"""
import math


# EVOLVE-BLOCK-START
def compute_features(raw_features):
    vol20 = raw_features.get("volatility_20d", 0.0)
    vol60 = raw_features.get("volatility_60d", 0.0)
    amp_ma5 = raw_features.get("amplitude_ma5", 0.0)
    mom20 = raw_features.get("momentum_20d", 0.0)
    mom60 = raw_features.get("momentum_60d", 0.0)

    low_vol = 1.0 / (1.0 + 8.0 * (vol20 + vol60))
    calm = 1.0 / (1.0 + 10.0 * amp_ma5)
    trend_alive = 1.0 if mom20 > -0.03 and mom60 > -0.05 else 0.3
    vol_decay = vol60 - vol20

    return {
        "low_vol": low_vol,
        "calm": calm,
        "trend_alive": trend_alive,
        "vol_decay": vol_decay,
    }
# EVOLVE-BLOCK-END
