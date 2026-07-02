"""岛屿2种子：风险调整动量方向"""
import math


# EVOLVE-BLOCK-START
def compute_features(raw_features):
    mom20 = raw_features.get("momentum_20d", 0.0)
    mom60 = raw_features.get("momentum_60d", 0.0)
    vol20 = raw_features.get("volatility_20d", 0.0)
    vol60 = raw_features.get("volatility_60d", 0.0)
    amp = raw_features.get("amplitude", 0.0)

    raw_mom = mom20 * 0.4 + mom60 * 0.6
    risk = vol20 * 0.5 + vol60 * 0.3 + amp * 0.2
    risk_adj_mom = raw_mom / (1.0 + 4.0 * risk)
    vol_regime = 1.0 if vol20 < 0.03 else (0.5 if vol20 < 0.06 else 0.2)

    return {
        "risk_adj_mom": risk_adj_mom,
        "raw_mom": raw_mom,
        "risk": risk,
        "vol_regime": vol_regime,
    }
# EVOLVE-BLOCK-END
