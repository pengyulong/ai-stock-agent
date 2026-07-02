"""岛屿1种子：资金流确认方向"""
import math


# EVOLVE-BLOCK-START
def compute_features(raw_features):
    flow = raw_features.get("share_chg_pct", 0.0)
    mom20 = raw_features.get("momentum_20d", 0.0)
    mom60 = raw_features.get("momentum_60d", 0.0)
    vol20 = raw_features.get("volatility_20d", 0.0)
    vol_ratio = raw_features.get("vol_ratio", 0.0)

    trend = mom20 * 0.5 + mom60 * 0.5
    flow_confirm = flow * (1.0 if trend > 0 else 0.0)
    divergence = flow - trend
    vol_scale = 1.0 / (1.0 + 5.0 * vol20)
    volume_surge = max(vol_ratio - 1.5, 0.0)

    return {
        "flow_confirm": flow_confirm,
        "divergence": divergence,
        "vol_scale": vol_scale,
        "volume_surge": volume_surge,
    }
# EVOLVE-BLOCK-END
