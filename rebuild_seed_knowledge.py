#!/usr/bin/env python3
"""重建 seed_knowledge.json — 原则驱动、结构多样化的种子知识库."""
import json
import os

OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_base", "seed_knowledge.json")

entries = []

# ============================================================
# DESIGN PRINCIPLES (10 entries)
# ============================================================

entries.append({
    "id": "principle_signal_risk_separation",
    "problem_codes": ["DRAWDOWN_HIGH", "CALMAR_LOW"],
    "factor_category": "design_principle",
    "tags": ["architecture", "risk_scaling", "signal_design"],
    "market_condition": "all",
    "context_before": "因子设计中进攻信号和防守信号混在一起，无法独立调优风险控制力度。",
    "improvement_action": "将因子分解为 signal_component * risk_scaling 或 signal - penalty 结构，进攻和防守模块独立设计。风险模块用乘法缩放（0~1区间）可实现一票否决。",
    "improvement_result": "风控力度可独立增强而不牺牲信号灵敏度，回撤显著改善。",
    "code_example": "",
    "search_text": "signal risk separation 信号风险分离 进攻防守 multiplicative penalty 乘法缩放",
    "success_rating": 0.85,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "principle_nonlinear_over_linear",
    "problem_codes": ["CALMAR_LOW", "CONSISTENCY_LOW"],
    "factor_category": "design_principle",
    "tags": ["architecture", "nonlinear", "threshold"],
    "market_condition": "all",
    "context_before": "简单加权求和（线性组合）对极端值缺乏控制，中间地带区分度不足。",
    "improvement_action": "优先使用条件分支、阈值判断、min/max/clip等非线性结构。非线性让因子在关键区域（如过热、超跌）有更强表达力和截断能力。",
    "improvement_result": "因子在极端市场状态下表现更稳健，减少线性外推带来的误判。",
    "code_example": "",
    "search_text": "nonlinear threshold conditional 非线性 阈值 条件分支 clip min max 截断",
    "success_rating": 0.8,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "principle_cross_dimension_confirmation",
    "problem_codes": ["CONSISTENCY_LOW", "PROFIT_FOLDS_LOW"],
    "factor_category": "design_principle",
    "tags": ["architecture", "confirmation", "multi_dimension"],
    "market_condition": "all",
    "context_before": "单维度信号容易被噪声误导，缺乏鲁棒性。",
    "improvement_action": "组合来自不同类别的字段（价格+成交量、趋势+微观结构），要求多维度交叉确认才输出高分。单一维度的极端值应被其他维度validate。",
    "improvement_result": "信号假阳性率降低，在不同fold间一致性提升。",
    "code_example": "",
    "search_text": "cross dimension confirmation 交叉确认 多维度 价量配合 趋势确认 鲁棒",
    "success_rating": 0.82,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "principle_asymmetric_response",
    "problem_codes": ["DRAWDOWN_HIGH", "WORST_PERIOD_LOSS"],
    "factor_category": "design_principle",
    "tags": ["architecture", "asymmetry", "risk_penalty"],
    "market_condition": "all",
    "context_before": "风险惩罚和收益奖励使用相同力度或相同函数形式，导致下行保护不足。",
    "improvement_action": "让风险惩罚的响应速度和力度显著大于收益奖励。例如：风险项用平方/指数增长，收益项用线性/对数增长。危险信号应该触发更快、更猛烈的反应。",
    "improvement_result": "在保持收益捕获能力的同时，大幅降低尾部风险和最差期回撤。",
    "code_example": "",
    "search_text": "asymmetric response 不对称响应 风险惩罚 exponential penalty 平方惩罚 尾部风险",
    "success_rating": 0.83,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "principle_regime_awareness",
    "problem_codes": ["CALMAR_LOW", "WORST_PERIOD_LOSS", "CONSISTENCY_LOW"],
    "factor_category": "design_principle",
    "tags": ["architecture", "regime", "adaptive"],
    "market_condition": "all",
    "context_before": "单一参数集在不同市场阶段表现差异大，牛市有效的逻辑在熊市失效。",
    "improvement_action": "利用可观测特征（波动率水平、MA偏离幅度、量能趋势）作为隐式状态代理，让因子行为随市场状态自动切换。不需要显式牛熊判断，用连续变量渐变即可。",
    "improvement_result": "因子在不同市场阶段都有合理表现，跨fold一致性提升。",
    "code_example": "",
    "search_text": "regime awareness 市场状态 自适应 隐式状态 波动率状态 牛熊 adaptive",
    "success_rating": 0.8,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})
entries.append({
    "id": "principle_anti_overfitting",
    "problem_codes": ["CONSISTENCY_LOW", "PROFIT_FOLDS_LOW"],
    "factor_category": "design_principle",
    "tags": ["architecture", "overfitting", "simplicity"],
    "market_condition": "all",
    "context_before": "参数过多、阈值过于精确的因子在回测中表现好但实盘泛化差。",
    "improvement_action": "限制使用5-8个特征字段，系数用整数或简单分数（0.5, 1.0, 2.0），阈值基于自然分界（0, 均值, 中位数）。每个分支都应有直觉解释。",
    "improvement_result": "因子在不同时间窗口表现更一致，样本外衰减更小。",
    "code_example": "",
    "search_text": "anti overfitting 防过拟合 简单系数 自然阈值 泛化 字段数量限制 simplicity",
    "success_rating": 0.85,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "principle_scale_awareness",
    "problem_codes": ["RETURN_LOW", "CALMAR_LOW"],
    "factor_category": "design_principle",
    "tags": ["architecture", "scale", "coefficient"],
    "market_condition": "all",
    "context_before": "不同特征数值范围差异巨大，某些项被淹没无法发挥作用。",
    "improvement_action": "确保系数量级匹配特征范围，让每个加项对最终得分有可感知的贡献。momentum范围约±0.3，volatility约0.1-0.5，bias约±0.1。乘法系数应使各项贡献在同一数量级。",
    "improvement_result": "各信号维度都能有效参与排序，因子区分度提升。",
    "code_example": "",
    "search_text": "scale awareness 量纲匹配 系数匹配 特征范围 归一化 贡献度 coefficient magnitude",
    "success_rating": 0.75,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "principle_temporal_hierarchy",
    "problem_codes": ["CONSISTENCY_LOW", "CALMAR_LOW"],
    "factor_category": "design_principle",
    "tags": ["architecture", "temporal", "multi_timeframe"],
    "market_condition": "all",
    "context_before": "混合使用不同时间尺度的信号时缺乏优先级，短期噪声干扰长期判断。",
    "improvement_action": "建立时间层级：长期（60d）设定方向权重最大，中期（20d）确认趋势，短期（5d）仅用于风险预警。长期信号决定基调，短期信号只能减分不能加分。",
    "improvement_result": "减少频繁翻转，趋势跟踪稳定性提升，换手率下降。",
    "code_example": "",
    "search_text": "temporal hierarchy 时间层级 多周期 长期方向 短期预警 multi timeframe",
    "success_rating": 0.78,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "principle_defense_dominance",
    "problem_codes": ["DRAWDOWN_HIGH", "WORST_PERIOD_LOSS"],
    "factor_category": "design_principle",
    "tags": ["architecture", "defense", "veto", "risk_gate"],
    "market_condition": "all",
    "context_before": "风险信号仅作为减分项时，极端情况下减分不够，仍会持有危险标的。",
    "improvement_action": "风险信号应具有一票否决权，通过乘法缩放（0~1区间乘子）实现。当风险指标超过阈值时，乘子趋近于0，直接压制整体得分，而非仅线性扣减。",
    "improvement_result": "极端风险事件中自动大幅降仓，最大回撤改善显著。",
    "code_example": "",
    "search_text": "defense dominance 防守优先 一票否决 乘法缩放 risk gate veto 极端风险",
    "success_rating": 0.85,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "principle_crowding_detection",
    "problem_codes": ["DRAWDOWN_HIGH", "WORST_PERIOD_LOSS"],
    "factor_category": "design_principle",
    "tags": ["architecture", "crowding", "overheat", "exponential"],
    "market_condition": "all",
    "context_before": "多个过热信号同时出现时仅做线性累加，低估了拥挤交易的系统性风险。",
    "improvement_action": "当多个过热指标（高动量+高波动+高换手+高溢价）同时触发时，惩罚应指数增长而非线性累加。2个过热信号的风险远大于1个的2倍。",
    "improvement_result": "在市场顶部区域大幅减仓，避免拥挤踩踏带来的急跌损失。",
    "code_example": "",
    "search_text": "crowding detection 拥挤检测 过热 指数惩罚 多信号共振 系统性风险 overheat",
    "success_rating": 0.82,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

# ============================================================
# FEATURE INSIGHTS (20 entries)
# ============================================================
entries.append({
    "id": "insight_momentum_family",
    "problem_codes": ["RETURN_LOW", "CALMAR_LOW"],
    "factor_category": "feature_insight",
    "tags": ["momentum_5d", "momentum_20d", "momentum_60d", "trend"],
    "market_condition": "all",
    "context_before": "动量家族（5d/20d/60d）是最核心的趋势信号，但不同周期含义不同。",
    "improvement_action": "60d动量反映中长期趋势方向，权重应最大；20d确认趋势延续性；5d捕捉短期加速/减速。关键模式：短期加速（5d>20d>0）= 趋势强化；短期减速（5d<20d）= 趋势可能见顶；多周期背离 = 转折预警。",
    "improvement_result": "合理利用动量层级，趋势判断更精准，减少追顶。",
    "code_example": "",
    "search_text": "momentum family 动量家族 5d 20d 60d 加速 减速 背离 趋势强度 acceleration",
    "success_rating": 0.8,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "insight_returns_family",
    "problem_codes": ["RETURN_LOW", "CONSISTENCY_LOW"],
    "factor_category": "feature_insight",
    "tags": ["returns_5d", "returns_10d", "returns_20d", "returns_60d"],
    "market_condition": "all",
    "context_before": "returns系列与momentum高度相关但有微妙区别：returns是区间收益率，momentum是价格变化率。",
    "improvement_action": "returns_5d/10d更适合做短期过热/超跌检测（绝对值大=极端状态）；returns_60d与momentum_60d近似可互换。避免同时使用momentum_20d和returns_20d造成信息冗余。选择一个周期的returns做极端值检测，其余用momentum即可。",
    "improvement_result": "减少特征冗余，每个字段有明确独立作用。",
    "code_example": "",
    "search_text": "returns family 收益率 区间收益 过热检测 超跌 冗余 与momentum区别",
    "success_rating": 0.7,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "insight_volatility_family",
    "problem_codes": ["DRAWDOWN_HIGH", "WORST_PERIOD_LOSS"],
    "factor_category": "feature_insight",
    "tags": ["volatility_20d", "volatility_60d", "risk"],
    "market_condition": "all",
    "context_before": "波动率是最重要的风险度量，但其含义取决于当前水平和变化方向。",
    "improvement_action": "vol从低位快速扩张 = 危险信号（市场恐慌或趋势末端加速）；vol持续高位 = 不确定性大，应降低仓位；vol从高位收缩 = 市场企稳，是布局机会。vol_20d反映近期风险状态，vol_60d反映风险基准。两者之比反映风险是否在恶化。",
    "improvement_result": "对波动率变化做出正确的非对称响应，回撤控制改善。",
    "code_example": "",
    "search_text": "volatility family 波动率 风险 扩张 收缩 恐慌 企稳 vol_20d vol_60d 波动率比值",
    "success_rating": 0.85,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "insight_ma_bias_family",
    "problem_codes": ["DRAWDOWN_HIGH", "RETURN_LOW", "CALMAR_LOW"],
    "factor_category": "feature_insight",
    "tags": ["ma5_bias", "ma10_bias", "ma20_bias", "ma60_bias", "mean_reversion"],
    "market_condition": "all",
    "context_before": "MA偏离度反映价格相对均线的位置，是趋势强度和均值回归的核心指标。",
    "improvement_action": "正偏离 = 价格在均线上方（趋势向上但可能超买）；负偏离 = 价格在均线下方（趋势向下但可能超卖）。ma60_bias大正值 = 长期过热危险；ma5_bias急跌为大负值 = 短期恐慌可能是机会。多均线偏离同向 = 趋势强烈；偏离方向分歧 = 震荡市。",
    "improvement_result": "正确识别超买超卖区域，减少追涨杀跌。",
    "code_example": "",
    "search_text": "MA bias 均线偏离 超买超卖 趋势位置 mean reversion 均值回归 多均线",
    "success_rating": 0.8,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "insight_volume_energy",
    "problem_codes": ["CONSISTENCY_LOW", "RETURN_LOW"],
    "factor_category": "feature_insight",
    "tags": ["vol_ratio", "vol_momentum_5d", "vol_ma5_ratio", "volume"],
    "market_condition": "all",
    "context_before": "成交量是价格运动的能量来源，但量能信号的含义取决于价格配合。",
    "improvement_action": "vol_ratio（当日量/均量）>1.5且价格上涨 = 放量突破确认；vol_ratio>2且价格下跌 = 恐慌抛售；vol_momentum_5d反映量能趋势。量能的核心作用是确认而非独立预测：价涨量增=健康；价涨量缩=动能衰竭；价跌量增=加速下跌。",
    "improvement_result": "通过量价配合过滤虚假突破，趋势判断可靠性提升。",
    "code_example": "",
    "search_text": "volume energy 量能 成交量 放量 缩量 量价配合 vol_ratio vol_momentum 确认",
    "success_rating": 0.75,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "insight_amplitude_family",
    "problem_codes": ["DRAWDOWN_HIGH", "WORST_PERIOD_LOSS"],
    "factor_category": "feature_insight",
    "tags": ["amplitude", "amplitude_ma5", "intraday_risk"],
    "market_condition": "all",
    "context_before": "振幅（日内最高-最低价幅度）反映日内波动和市场分歧程度。",
    "improvement_action": "amplitude高 = 多空分歧大、日内风险高；amplitude_ma5反映近期日内波动趋势。振幅扩大通常先于趋势反转出现。振幅持续低 = 市场平静，可能酝酿突破。振幅配合趋势：上升趋势+振幅扩大 = 趋势加速但接近顶部。",
    "improvement_result": "利用振幅作为日内风险代理，提前减仓于波动扩大阶段。",
    "code_example": "",
    "search_text": "amplitude 振幅 日内波动 分歧 风险代理 amplitude_ma5 趋势质量",
    "success_rating": 0.72,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "insight_kline_body_shadow",
    "problem_codes": ["DRAWDOWN_HIGH", "CALMAR_LOW"],
    "factor_category": "feature_insight",
    "tags": ["upper_shadow_ratio", "lower_shadow_ratio", "body_ratio", "microstructure"],
    "market_condition": "all",
    "context_before": "K线形态（上下影线、实体比例）反映日内多空博弈的微观结构。",
    "improvement_action": "upper_shadow_ratio高 = 上方抛压重（冲高回落）；lower_shadow_ratio高 = 下方有支撑（探底回升）；body_ratio高 = 方向明确无犹豫。组合解读：上影+实体小 = 见顶压力；下影+实体小 = 支撑试探；实体大+无影 = 强势单边。",
    "improvement_result": "微观结构信号为趋势判断提供短期确认/预警。",
    "code_example": "",
    "search_text": "K-line shadow body 上影线 下影线 实体 微观结构 抛压 支撑 多空博弈",
    "success_rating": 0.7,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "insight_kline_position_gap",
    "problem_codes": ["RETURN_LOW", "CONSISTENCY_LOW"],
    "factor_category": "feature_insight",
    "tags": ["close_position", "gap", "intraday"],
    "market_condition": "all",
    "context_before": "close_position（收盘在日内区间的位置）和gap（跳空幅度）反映日内强弱和隔夜情绪。",
    "improvement_action": "close_position接近1 = 日内强势收盘（买方主导）；接近0 = 日内弱势（卖方主导）。gap正值 = 隔夜利好/情绪亢奋；gap负值 = 隔夜利空/恐慌。持续高close_position = 趋势健康；gap过大 = 可能过度反应需回补。",
    "improvement_result": "日内强弱和隔夜情绪提供趋势健康度的辅助判断。",
    "code_example": "",
    "search_text": "close position gap 收盘位置 跳空 日内强弱 隔夜情绪 趋势健康",
    "success_rating": 0.68,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "insight_kline_statistics",
    "problem_codes": ["CONSISTENCY_LOW", "RETURN_LOW"],
    "factor_category": "feature_insight",
    "tags": ["bullish_ratio_5d", "bullish_ratio_20d", "conviction"],
    "market_condition": "all",
    "context_before": "阳线比例（5日/20日）反映市场近期的方向一致性和多头信念。",
    "improvement_action": "bullish_ratio_20d>0.7 = 过去20天大多上涨，趋势信念强但可能过热；<0.3 = 持续阴跌，悲观但可能见底。5d与20d对比：5d骤降而20d仍高 = 短期回调但中期趋势未破。作为趋势健康度的统计确认，而非独立信号。",
    "improvement_result": "阳线比例辅助判断趋势的持续性和转折点。",
    "code_example": "",
    "search_text": "bullish ratio 阳线比例 方向一致性 信念 趋势健康 过热 见底",
    "success_rating": 0.68,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "insight_flow_signals",
    "problem_codes": ["RETURN_LOW", "CONSISTENCY_LOW"],
    "factor_category": "feature_insight",
    "tags": ["share_chg_pct", "flow", "institutional"],
    "market_condition": "all",
    "context_before": "份额变化率（share_chg_pct）反映资金净流入/流出，是机构行为的代理变量。",
    "improvement_action": "share_chg_pct正值 = 资金净流入（机构在买入）；负值 = 资金流出。此信号有滞后性（T+1或更久），不适合做主信号，只作为确认角色。大幅流入+价格上涨 = 机构认可趋势；大幅流入+价格滞涨 = 可能是防御性配置。",
    "improvement_result": "资金流作为辅助确认信号，提高主信号的可靠性。",
    "code_example": "",
    "search_text": "flow share_chg_pct 资金流 份额变化 机构 净流入 确认信号 滞后",
    "success_rating": 0.65,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "insight_premium_signals",
    "problem_codes": ["DRAWDOWN_HIGH", "WORST_PERIOD_LOSS"],
    "factor_category": "feature_insight",
    "tags": ["nav_premium", "sentiment", "mean_reversion"],
    "market_condition": "all",
    "context_before": "溢价率（nav_premium）反映市场情绪极端程度，是均值回归的强信号。",
    "improvement_action": "高溢价 = 市场过度乐观/拥挤买入 → 回调风险高；深度折价 = 市场过度恐慌 → 反弹机会。溢价率是少数具有均值回归特性的信号，适合做反向指标。但不能单独使用——需配合趋势信号确认转折时机。",
    "improvement_result": "在情绪极端时做出反向操作，捕获均值回归收益。",
    "code_example": "",
    "search_text": "nav premium 溢价率 折价 情绪极端 均值回归 反向指标 拥挤 sentiment",
    "success_rating": 0.75,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "insight_cross_field_synergies",
    "problem_codes": ["CALMAR_LOW", "CONSISTENCY_LOW"],
    "factor_category": "feature_insight",
    "tags": ["synergy", "combination", "multi_dimension"],
    "market_condition": "all",
    "context_before": "单一特征信息有限，不同维度特征的组合能产生远超单体的信息量。",
    "improvement_action": "高质量组合：momentum+vol_ratio = 趋势质量（动量有量能支撑）；ma_bias+amplitude = 拥挤度检测（偏离大+波动大=拥挤）；share_chg_pct+nav_premium = 情绪极端综合。组合原则：选不同维度、互补而非冗余的字段乘/加在一起。",
    "improvement_result": "多维度组合信号比单一维度更稳定、更有区分度。",
    "code_example": "",
    "search_text": "cross field synergy 交叉组合 协同 多维度 趋势质量 拥挤度 情绪极端",
    "success_rating": 0.8,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "insight_danger_combinations",
    "problem_codes": ["DRAWDOWN_HIGH", "WORST_PERIOD_LOSS"],
    "factor_category": "feature_insight",
    "tags": ["danger", "drawdown_precursor", "multi_signal"],
    "market_condition": "weak_trend_high_volatility",
    "context_before": "大回撤通常不是单一信号触发，而是多个危险信号同时出现。",
    "improvement_action": "历史大回撤前的共性模式：(1) 高动量+波动率扩张+高振幅 = 趋势末端加速；(2) 高溢价+份额流入放缓+上影线增多 = 顶部拥挤；(3) 短期动量反转+量能放大+ma5_bias急跌 = 趋势崩溃初期。检测到2个以上危险信号应大幅降低得分。",
    "improvement_result": "提前识别系统性风险聚集，在回撤前减仓。",
    "code_example": "",
    "search_text": "danger combination 危险组合 回撤前兆 多信号 系统性风险 顶部信号 趋势崩溃",
    "success_rating": 0.85,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "insight_recovery_patterns",
    "problem_codes": ["RETURN_LOW", "PROFIT_FOLDS_LOW"],
    "factor_category": "feature_insight",
    "tags": ["recovery", "bottom", "opportunity"],
    "market_condition": "recovery",
    "context_before": "底部和早期复苏的特征模式与顶部不同，需要专门识别。",
    "improvement_action": "底部特征：波动率从高位开始收缩、振幅缩小、下影线增多（支撑出现）、份额变化转正（聪明钱进场）、短期动量由负转零。早期复苏：5d动量转正但60d仍负、量能温和放大、close_position持续偏高。在这些模式下应适度加分。",
    "improvement_result": "更早参与复苏行情，提升盈利fold数量。",
    "code_example": "",
    "search_text": "recovery pattern 底部特征 复苏 波动收缩 下影线 支撑 早期复苏 见底",
    "success_rating": 0.75,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "insight_momentum_volume_divergence",
    "problem_codes": ["DRAWDOWN_HIGH", "CALMAR_LOW"],
    "factor_category": "feature_insight",
    "tags": ["momentum", "volume", "divergence", "exhaustion"],
    "market_condition": "strong_trend_weakening",
    "context_before": "价格继续上涨但成交量萎缩，是经典的趋势衰竭信号。",
    "improvement_action": "量价背离检测：momentum_20d>0但vol_momentum_5d<0（价涨量缩）= 趋势动能衰竭，上涨难以持续。反向：价跌但量缩 = 抛压减弱，下跌可能接近尾声。量价背离是趋势转折的领先指标，应作为减分/加分的重要依据。",
    "improvement_result": "在趋势动能衰竭时及时减仓，避免趋势反转的损失。",
    "code_example": "",
    "search_text": "momentum volume divergence 量价背离 动能衰竭 趋势衰竭 price volume 领先指标",
    "success_rating": 0.8,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "insight_volatility_regime_shifts",
    "problem_codes": ["WORST_PERIOD_LOSS", "DRAWDOWN_HIGH"],
    "factor_category": "feature_insight",
    "tags": ["volatility_20d", "volatility_60d", "regime_shift"],
    "market_condition": "all",
    "context_before": "波动率的绝对水平和变化方向对风险的含义完全不同。",
    "improvement_action": "从低波动快速上升（vol_20d >> vol_60d）= 最危险，市场从平静突然进入恐慌；从高波动继续上升 = 风险持续但已被市场定价；从高波动下降 = 风险释放中。波动率的变化率（vol_20d/vol_60d比值）比绝对值更有预测力。基于波动率状态切换风险权重。",
    "improvement_result": "在波动率急剧扩张初期快速减仓，避免最差区间损失。",
    "code_example": "",
    "search_text": "volatility regime shift 波动率突变 恐慌 低波向高波 风险释放 vol ratio change",
    "success_rating": 0.82,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "insight_kline_reversal_patterns",
    "problem_codes": ["DRAWDOWN_HIGH", "RETURN_LOW"],
    "factor_category": "feature_insight",
    "tags": ["upper_shadow_ratio", "close_position", "gap", "reversal"],
    "market_condition": "all",
    "context_before": "K线组合特征可以识别潜在的反转信号，提供短期警示。",
    "improvement_action": "顶部反转模式：上影线增大+close_position下降+gap缩小或转负 = 上方压力增大。底部反转模式：下影线增大+close_position回升+body_ratio增大 = 买方开始控制。这些是短期（1-5天）信号，作为风险调节因子而非趋势判断。",
    "improvement_result": "K线微观结构提供趋势判断的短期辅助确认。",
    "code_example": "",
    "search_text": "K-line reversal 反转形态 上影线 下影线 close_position 顶部 底部 微观结构",
    "success_rating": 0.7,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "insight_ma_alignment_patterns",
    "problem_codes": ["CALMAR_LOW", "CONSISTENCY_LOW"],
    "factor_category": "feature_insight",
    "tags": ["ma5_bias", "ma20_bias", "ma60_bias", "alignment"],
    "market_condition": "all",
    "context_before": "多条均线的偏离方向和大小关系反映趋势的强度和阶段。",
    "improvement_action": "多头排列（ma5>ma10>ma20>ma60 bias均正且递减）= 强势趋势中；空头排列（全部为负且短期更负）= 下跌趋势中；偏离方向分歧（短正长负或短负长正）= 震荡/转折阶段。长短期偏离差值的绝对大小反映趋势速率和可能的超买超卖。",
    "improvement_result": "通过均线排列状态判断趋势阶段，选择合适的策略模式。",
    "code_example": "",
    "search_text": "MA alignment 均线排列 多头排列 空头排列 偏离分歧 趋势阶段 超买超卖",
    "success_rating": 0.75,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "insight_feature_interaction_principles",
    "problem_codes": ["CALMAR_LOW", "RETURN_LOW"],
    "factor_category": "feature_insight",
    "tags": ["interaction", "multiplication", "combination_rules"],
    "market_condition": "all",
    "context_before": "特征组合的方式（加法vs乘法vs条件）对因子效果影响巨大。",
    "improvement_action": "乘法适合：确认关系（趋势*量能=有量趋势）、风险门控（信号*风险系数）；加法适合：独立信息源累加（不同维度各贡献一部分得分）；条件适合：阈值触发（超过某值才启用某逻辑）。避免：同源信息乘法（动量*收益≈平方，放大噪声）、反向信号加法（互相抵消失去意义）。",
    "improvement_result": "选择正确的组合方式，让特征信息量最大化。",
    "code_example": "",
    "search_text": "feature interaction 特征交互 乘法 加法 条件 组合方式 信息量 同源冗余",
    "success_rating": 0.78,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "insight_temporal_feature_interpretation",
    "problem_codes": ["CONSISTENCY_LOW", "PROFIT_FOLDS_LOW"],
    "factor_category": "feature_insight",
    "tags": ["temporal", "context_dependent", "trend_stage"],
    "market_condition": "all",
    "context_before": "同一个特征值在不同趋势阶段含义可能完全不同。",
    "improvement_action": "例：momentum_20d=0.05在上升趋势初期=正常加速，在长期上涨后=动能衰减；volatility_20d=0.2在低波环境=危险扩张，在高波环境=正常水平。解读特征时需要参考长期基准（60d指标）来判断当前值的含义。因子设计应包含相对比较而非仅用绝对值。",
    "improvement_result": "避免固定阈值的刻板解读，因子适应性更强。",
    "code_example": "",
    "search_text": "temporal interpretation 时间依赖 上下文 趋势阶段 相对比较 绝对值 基准",
    "success_rating": 0.75,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

# ============================================================
# REFERENCE IMPLEMENTATIONS (8 entries with code)
# ============================================================
entries.append({
    "id": "ref_multiplicative_risk_gate",
    "problem_codes": ["DRAWDOWN_HIGH", "WORST_PERIOD_LOSS"],
    "factor_category": "reference_implementation",
    "tags": ["architecture", "multiplicative", "risk_gate", "volatility_20d", "momentum_20d"],
    "market_condition": "all",
    "context_before": "需要一个风险信号可以一票否决进攻信号的结构模板。",
    "improvement_action": "用乘法风险门控：signal * 1/(1+k*risk)，risk越大乘子越小，实现平滑否决。",
    "improvement_result": "高风险时自动压制得分接近零，极端回撤大幅减少。",
    "code_example": """mom = features.get("momentum_20d", 0.0)
mom60 = features.get("momentum_60d", 0.0)
vol = features.get("volatility_20d", 0.0)
amp = features.get("amplitude_ma5", 0.0)

signal = 0.6 * mom + 0.4 * mom60
risk = vol + 0.5 * amp
risk_gate = 1.0 / (1.0 + 3.0 * max(risk - 0.15, 0))

score = signal * risk_gate""",
    "search_text": "multiplicative risk gate 乘法风险门控 一票否决 signal*gate 平滑压制",
    "success_rating": 0.82,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "ref_conditional_regime_switch",
    "problem_codes": ["CALMAR_LOW", "CONSISTENCY_LOW"],
    "factor_category": "reference_implementation",
    "tags": ["architecture", "regime", "conditional", "ma60_bias", "volatility_60d"],
    "market_condition": "all",
    "context_before": "需要因子在不同市场状态下使用不同评分逻辑。",
    "improvement_action": "用可观测特征判断趋势状态，分支执行不同的评分逻辑。",
    "improvement_result": "牛市和熊市各自使用最优逻辑，跨fold一致性提升。",
    "code_example": """mom20 = features.get("momentum_20d", 0.0)
mom60 = features.get("momentum_60d", 0.0)
ma60_bias = features.get("ma60_bias", 0.0)
vol20 = features.get("volatility_20d", 0.0)
vol_ratio = features.get("vol_ratio", 1.0)

trend_intact = ma60_bias > 0 and mom60 > 0

if trend_intact:
    score = mom20 + 0.3 * (vol_ratio - 1.0)
else:
    score = -vol20 + 0.5 * max(-ma60_bias - 0.05, 0)
    score = min(score, 0.1)""",
    "search_text": "conditional regime switch 条件分支 市场状态切换 牛熊分支 趋势判断 if else",
    "success_rating": 0.8,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "ref_multi_stage_pipeline",
    "problem_codes": ["CALMAR_LOW", "RETURN_LOW"],
    "factor_category": "reference_implementation",
    "tags": ["architecture", "pipeline", "booster", "penalty", "momentum_20d", "vol_ratio"],
    "market_condition": "all",
    "context_before": "需要一个分阶段计算的结构：基础分→加分→减分→截断。",
    "improvement_action": "多阶段管道：先算基础得分，再叠加加分项，再扣减风险项，最后clip到合理范围。",
    "improvement_result": "逻辑层次清晰，各阶段可独立调优。",
    "code_example": """mom20 = features.get("momentum_20d", 0.0)
mom5 = features.get("momentum_5d", 0.0)
vol_ratio = features.get("vol_ratio", 1.0)
vol20 = features.get("volatility_20d", 0.0)
amp = features.get("amplitude", 0.0)

base = mom20
booster = 0.3 * max(mom5 - mom20, 0) + 0.2 * max(vol_ratio - 1.0, 0)
penalty = 0.5 * max(vol20 - 0.2, 0) ** 2 + 0.3 * max(amp - 0.03, 0)

score = max(min(base + booster - penalty, 0.5), -0.3)""",
    "search_text": "multi stage pipeline 多阶段 管道 base booster penalty clip 分阶段计算",
    "success_rating": 0.78,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "ref_confirmation_gate",
    "problem_codes": ["CONSISTENCY_LOW", "PROFIT_FOLDS_LOW"],
    "factor_category": "reference_implementation",
    "tags": ["architecture", "confirmation", "gate", "multi_condition"],
    "market_condition": "all",
    "context_before": "需要多个条件同时满足才给出高分的结构，减少假信号。",
    "improvement_action": "设置多个确认条件，只有N个以上同时满足时才输出正分。",
    "improvement_result": "信号触发频率降低但精准度大幅提升，一致性改善。",
    "code_example": """mom20 = features.get("momentum_20d", 0.0)
ma20_bias = features.get("ma20_bias", 0.0)
vol_ratio = features.get("vol_ratio", 1.0)
close_pos = features.get("close_position", 0.5)
bullish = features.get("bullish_ratio_5d", 0.5)

confirms = 0
if mom20 > 0.02: confirms += 1
if ma20_bias > 0: confirms += 1
if vol_ratio > 0.8: confirms += 1
if close_pos > 0.5: confirms += 1
if bullish > 0.5: confirms += 1

score = (mom20 + 0.5 * ma20_bias) if confirms >= 3 else -0.05""",
    "search_text": "confirmation gate 确认门控 多条件 同时满足 精准度 confirms count",
    "success_rating": 0.78,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "ref_composite_momentum_nonlinear_risk",
    "problem_codes": ["CALMAR_LOW", "DRAWDOWN_HIGH"],
    "factor_category": "reference_implementation",
    "tags": ["architecture", "composite", "exponential_penalty", "momentum_5d", "momentum_60d"],
    "market_condition": "all",
    "context_before": "需要加权动量得分配合非线性（指数）风险惩罚的结构。",
    "improvement_action": "多周期动量加权求和作为信号，波动率做指数惩罚确保高风险时惩罚急剧增大。",
    "improvement_result": "中等风险时仍有区分度，高风险时惩罚猛烈，Calmar改善。",
    "code_example": """import math
mom5 = features.get("momentum_5d", 0.0)
mom20 = features.get("momentum_20d", 0.0)
mom60 = features.get("momentum_60d", 0.0)
vol20 = features.get("volatility_20d", 0.0)
vol60 = features.get("volatility_60d", 0.0)

signal = 0.2 * mom5 + 0.5 * mom20 + 0.3 * mom60
vol_excess = max(vol20 / max(vol60, 0.01) - 1.0, 0)
penalty = math.exp(2.0 * vol_excess) - 1.0

score = signal - 0.5 * penalty""",
    "search_text": "composite momentum exponential risk 复合动量 指数惩罚 非线性风险 weighted momentum",
    "success_rating": 0.8,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "ref_microstructure_enhanced_trend",
    "problem_codes": ["CALMAR_LOW", "RETURN_LOW"],
    "factor_category": "reference_implementation",
    "tags": ["architecture", "microstructure", "kline", "upper_shadow_ratio", "close_position"],
    "market_condition": "all",
    "context_before": "需要用K线微观结构信号修正基础趋势得分的结构。",
    "improvement_action": "基础趋势得分由动量/均线给出，K线形态作为质量修正因子：有利形态加分，不利形态减分。",
    "improvement_result": "趋势判断加入日内多空博弈信息，对转折点更敏感。",
    "code_example": """mom20 = features.get("momentum_20d", 0.0)
ma20_bias = features.get("ma20_bias", 0.0)
upper_shadow = features.get("upper_shadow_ratio", 0.0)
lower_shadow = features.get("lower_shadow_ratio", 0.0)
close_pos = features.get("close_position", 0.5)
body = features.get("body_ratio", 0.5)

trend_base = 0.6 * mom20 + 0.4 * ma20_bias
micro_quality = 0.3 * (close_pos - 0.5) + 0.2 * body - 0.4 * upper_shadow + 0.2 * lower_shadow

score = trend_base + 0.5 * micro_quality""",
    "search_text": "microstructure enhanced trend K线修正 微观结构 上影线 收盘位置 趋势质量 kline",
    "success_rating": 0.75,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "ref_mean_reversion_with_guard",
    "problem_codes": ["RETURN_LOW", "PROFIT_FOLDS_LOW"],
    "factor_category": "reference_implementation",
    "tags": ["architecture", "mean_reversion", "guard", "ma20_bias", "nav_premium"],
    "market_condition": "oversold_recovery",
    "context_before": "需要在超跌时捕获反弹机会，但必须有风险保护防止接飞刀。",
    "improvement_action": "计算折价/超跌程度作为机会分，但用波动率和趋势破坏作为保护门控，只在风险可控时才给正分。",
    "improvement_result": "在真实底部区域参与反弹，同时避免在持续下跌中抄底。",
    "code_example": """ma20_bias = features.get("ma20_bias", 0.0)
premium = features.get("nav_premium", 0.0)
vol20 = features.get("volatility_20d", 0.0)
mom5 = features.get("momentum_5d", 0.0)
lower_shadow = features.get("lower_shadow_ratio", 0.0)

discount = -min(ma20_bias, 0) + max(-premium, 0)
stabilizing = mom5 > -0.02 and lower_shadow > 0.3
risk_ok = vol20 < 0.3

if discount > 0.03 and stabilizing and risk_ok:
    score = 0.5 * discount + 0.2 * lower_shadow
else:
    score = -0.1 * vol20""",
    "search_text": "mean reversion guard 均值回归 保护 超跌反弹 折价 风险门控 抄底保护",
    "success_rating": 0.75,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

entries.append({
    "id": "ref_adaptive_weighting",
    "problem_codes": ["CONSISTENCY_LOW", "CALMAR_LOW"],
    "factor_category": "reference_implementation",
    "tags": ["architecture", "adaptive", "regime_proxy", "dynamic_weight"],
    "market_condition": "all",
    "context_before": "需要根据市场状态动态调整各信号权重的结构。",
    "improvement_action": "用波动率水平作为状态代理，动态调整动量信号vs防御信号的权重比例。高波时防御权重大，低波时进攻权重大。",
    "improvement_result": "在不同市场环境下自动适配最优权重，跨fold表现更一致。",
    "code_example": """mom20 = features.get("momentum_20d", 0.0)
mom60 = features.get("momentum_60d", 0.0)
vol20 = features.get("volatility_20d", 0.0)
vol60 = features.get("volatility_60d", 0.0)
share_chg = features.get("share_chg_pct", 0.0)

vol_regime = min(max(vol20 / max(vol60, 0.01), 0.5), 2.0)
offense_weight = max(1.5 - vol_regime, 0.3)
defense_weight = min(vol_regime, 1.5)

offense = offense_weight * (0.5 * mom20 + 0.3 * mom60 + 0.2 * share_chg)
defense = defense_weight * (-vol20 + 0.3 * min(mom60, 0))

score = offense + defense""",
    "search_text": "adaptive weighting 自适应权重 动态权重 状态代理 regime proxy 波动率切换",
    "success_rating": 0.8,
    "source": "seed", "source_url": "", "status": "active", "change_log": ""
})

# ============================================================
# Write output
# ============================================================
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(entries, f, ensure_ascii=False, indent=2)

print(f"Written {len(entries)} entries to {OUTPUT_PATH}")
