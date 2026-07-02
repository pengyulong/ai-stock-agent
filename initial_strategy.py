"""
ETF 因子特征演化种子

OpenEvolve 演化 compute_features(raw_features) 中的特征工程逻辑，
LGBMRanker 负责学习最优排序权重。
"""

import math


# EVOLVE-BLOCK-START
def compute_features(raw_features):
    """从原始特征构造自定义因子列"""
    mom20 = raw_features.get("momentum_20d", 0.0)
    mom60 = raw_features.get("momentum_60d", 0.0)
    vol20 = raw_features.get("volatility_20d", 0.0)
    bias20 = raw_features.get("ma20_bias", 0.0)
    flow = raw_features.get("share_chg_pct", 0.0)
    amp = raw_features.get("amplitude", 0.0)

    risk_adj_mom = mom20 / (1.0 + 3.0 * vol20) if vol20 > 0 else mom20
    trend_strength = mom60 * 0.4 + mom20 * 0.6
    flow_confirm = flow * (1.0 if bias20 > 0 else 0.0)
    low_vol_pref = 1.0 / (1.0 + 5.0 * vol20)
    calm_signal = -amp * (1.0 if amp > 0.03 else 0.0)

    return {
        "risk_adj_mom": risk_adj_mom,
        "trend_strength": trend_strength,
        "flow_confirm": flow_confirm,
        "low_vol_pref": low_vol_pref,
        "calm_signal": calm_signal,
    }
# EVOLVE-BLOCK-END
