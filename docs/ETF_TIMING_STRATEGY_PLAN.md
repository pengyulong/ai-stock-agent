# ETF择时策略 + 量化因子演化：完整可实施方案

## 一、方案概述

### 核心思路

将三个已验证的组件组合成一个完整的 ETF 交易系统：

1. **量化因子演化**（已验证）：用 OpenEvolve 自动发现 alpha 因子，决定"买什么"
2. **市场 Regime 检测**（需改造）：判断当前市场状态，决定"仓位多少"
3. **ETF 轮动策略**（已有框架）：执行层，决定"怎么买卖"

### 已有基础

| 组件 | 状态 | 关键指标 |
|------|------|----------|
| 截面因子演化 | ✅ 已验证 | IC=0.142, IR=0.851, 2026年2-3月超额+23% |
| ETF 评估器 | ✅ 已就绪 | 6折CV, 2019-2024, Calmar/Sharpe/回撤 |
| ETF 策略种子 | ✅ 已有 | 动量+红利+止损，可演化 |
| 演化框架 | ✅ 已配置 | 6岛, 60种群, DeepSeek LLM |
| 牛熊检测(HMM+LGB) | ⚠️ 滞后 | 分类100%准确但信号滞后，不能直接择时 |
| 旧 Regime Detector | ⚠️ 弱 | bull/bear F1 < 0.22 |

### 方案结论：可行

ETF 策略演化框架已经完整，核心瓶颈是**择时信号质量**。方案是：不依赖单一择时模型，而是把多个市场状态信号作为策略输入特征，让演化系统自己学习最优使用方式。

---

## 二、系统架构

```
┌─────────────────────────────────────────────────────────┐
│                    OpenEvolve 演化引擎                     │
│  (LLM变异 + MAP-Elites + 岛屿模型 + 知识库)              │
└────────────────────────┬────────────────────────────────┘
                         │ 生成/变异 compute_strategy()
                         ▼
┌─────────────────────────────────────────────────────────┐
│              compute_strategy(etf_data, date,            │
│                current_holdings, entry_prices,           │
│                market_signals)          ← 新增参数        │
│                                                         │
│  策略逻辑（LLM演化目标）：                                │
│  1. 读取 market_signals 判断仓位上限                      │
│  2. 计算 ETF 动量/价值/波动率评分                         │
│  3. 止损/调仓/权重分配                                   │
│  4. 返回目标权重 Dict[str, float]                        │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│              ETFBacktester (etf_evaluator.py)            │
│                                                         │
│  - 6折CV: 2019-2024 每年轮做测试集                       │
│  - 快速预评估: 先跑2022/2023熊市年                       │
│  - 适应度: Calmar + 一致性 + 收益 + 风控                 │
│  - 交易成本: 单边0.1%                                   │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│              Market Signal Provider (新增)               │
│                                                         │
│  预计算并缓存，回测时按日期查询：                          │
│  - bull_prob: HMM+LGB模型的牛市概率                      │
│  - vol_regime: 波动率状态 (低/中/高)                     │
│  - trend_score: 均线趋势得分                             │
│  - breadth: 市场宽度（上涨ETF占比）                      │
└─────────────────────────────────────────────────────────┘
```

---

## 三、实施步骤

### Phase 1: 预计算市场信号（1天）

**目标**：把牛熊模型和其他市场状态指标预计算为按日期索引的 DataFrame，供回测时查询。

**实现**：

```python
# market_signal_provider.py
class MarketSignalProvider:
    """预计算市场信号，回测时按日期查询"""

    def __init__(self, csi300_df, etf_data):
        self.signals = self._compute_all_signals(csi300_df, etf_data)

    def get_signals(self, date) -> Dict[str, float]:
        """返回截止date的市场信号（无未来信息泄露）"""
        return self.signals.loc[:date].iloc[-1].to_dict()

    def _compute_all_signals(self, csi300, etf_data):
        signals = pd.DataFrame(index=csi300.index)

        # 1. HMM+LGB 牛市概率（你的新模型）
        signals['bull_prob'] = self._compute_bull_prob(csi300)

        # 2. 波动率状态
        ret = csi300['close'].pct_change()
        vol20 = ret.rolling(20).std() * np.sqrt(252)
        signals['vol_regime'] = vol20.rank(pct=True)  # 0~1, 越高越波动

        # 3. 趋势得分（均线多头排列程度）
        c = csi300['close']
        ma5 = c.rolling(5).mean()
        ma20 = c.rolling(20).mean()
        ma60 = c.rolling(60).mean()
        signals['trend_score'] = (
            (c > ma5).astype(float) * 0.2 +
            (c > ma20).astype(float) * 0.3 +
            (c > ma60).astype(float) * 0.3 +
            (ma5 > ma20).astype(float) * 0.1 +
            (ma20 > ma60).astype(float) * 0.1
        )

        # 4. 市场宽度
        signals['breadth'] = self._compute_breadth(etf_data)

        return signals
```

**关键设计**：
- 所有信号只用截止当日的数据，无未来泄露
- 预计算一次，回测时 O(1) 查询
- `bull_prob` 虽然滞后，但作为多信号之一仍有价值（确认趋势）

### Phase 2: 改造 ETF 评估器（0.5天）

**目标**：在回测循环中注入 `market_signals`，让策略函数可以使用。

**改动点**（`etf_evaluator.py`）：

```python
# ETFBacktester.run_backtest() 中：
for i, date in enumerate(trading_dates):
    # 新增：获取当日市场信号
    market_signals = self.signal_provider.get_signals(date)

    target_weights = strategy_func(
        etf_snapshot,
        date,
        current_holdings.copy(),
        entry_prices.copy(),
        market_signals,  # 新增参数
    )
```

**向后兼容**：旧策略不接受第5个参数会报错 → 用 `**kwargs` 或 `inspect` 检测参数数量，旧策略不传。

### Phase 3: 改造策略种子（0.5天）

**目标**：让初始策略使用 `market_signals` 做仓位控制，作为演化起点。

```python
def compute_strategy(etf_data, current_date, current_holdings, entry_prices,
                     market_signals=None):
    # ... 止损逻辑不变 ...

    # 市场状态驱动仓位上限
    if market_signals:
        bull_p = market_signals.get('bull_prob', 0.5)
        trend = market_signals.get('trend_score', 0.5)
        vol = market_signals.get('vol_regime', 0.5)

        # 综合信号 → 仓位上限
        # 趋势强+低波动 → 高仓位; 趋势弱+高波动 → 低仓位
        signal = 0.4 * trend + 0.3 * (1 - vol) + 0.3 * bull_p
        max_weight = 0.3 + signal * 0.6  # 0.3 ~ 0.9
    else:
        max_weight = 0.85

    # ... 选标的、分配权重逻辑不变，但受 max_weight 约束 ...
```

### Phase 4: 运行演化（2-7天）

**目标**：用 OpenEvolve 演化 `compute_strategy`，让 LLM 自动探索最优的信号使用方式。

**运行命令**：
```bash
cd examples/factor_evolution
bash run_etf_evolution.sh 200
```

**演化配置调整**（`etf_config.yaml`）：
- 保持 6 岛策略不变（Regime/资金流/风险平价/动量/红利/自由探索）
- `exploration_interval: 8` 保持
- 知识库种子中增加 market_signals 使用经验

**预期**：
- LLM 会探索不同的信号组合方式和阈值
- 岛1（Regime Detection）会重点优化 `bull_prob` 和 `trend_score` 的使用
- 岛3（风险平价）会重点优化 `vol_regime` 的使用
- 200轮后应能找到 Calmar > 1.5 的策略

### Phase 5: 验证和部署（1天）

**验证步骤**：
1. 用 2026年1-5月数据做样本外验证（不参与演化评估）
2. 对比基准：沪深300、等权ETF、纯动量策略
3. 检查关键年份表现：2022（熊市）、2024（结构市）、2025（反弹）

**部署形态**：
- 每日收盘后运行一次策略，输出次日目标持仓
- 信号更新：每日重新计算 `market_signals`
- 调仓频率：由策略自行决定（演化结果）

---

## 四、成功标准

| 指标 | 目标 | 说明 |
|------|------|------|
| 年化收益 | > 15% | 6折CV平均 |
| 最大回撤 | < 15% | 任何单年 |
| Calmar | > 1.5 | 6折CV平均 |
| 2022年收益 | > -5% | 熊市防守 |
| 一致性 | > 0.6 | 年度收益标准差低 |
| 交易频次 | 10-60次/年 | 不过度交易 |

---

## 五、风险和应对

| 风险 | 概率 | 应对 |
|------|------|------|
| 演化过拟合2019-2024 | 中 | 2026样本外验证；评估器已有熊市预评估 |
| bull_prob滞后导致策略追涨杀跌 | 高 | 不单独依赖，作为多信号之一；演化会自动降低无效信号权重 |
| LLM生成无效策略 | 低 | 已有sanity check + 快速预评估 |
| 交易成本侵蚀收益 | 中 | 评估器已计入0.1%单边成本；适应度惩罚过度交易 |
| ETF流动性不足 | 低 | 只选高流动性ETF（日均成交>1亿） |

---

## 六、时间线

| 阶段 | 工作量 | 产出 |
|------|--------|------|
| Phase 1: 市场信号预计算 | 1天 | `market_signal_provider.py` |
| Phase 2: 评估器改造 | 0.5天 | `etf_evaluator.py` 修改 |
| Phase 3: 策略种子改造 | 0.5天 | `initial_strategy.py` 修改 |
| Phase 4: 运行演化 | 2-7天 | 200轮演化结果 |
| Phase 5: 验证部署 | 1天 | 样本外回测报告 |
| **总计** | **5-10天** | |

---

## 七、与现有系统的关系

### 不改动的部分
- OpenEvolve 核心框架（controller, database, iteration, llm）
- 知识库系统（RAG检索+回写）
- MAP-Elites + 岛屿模型
- ETF 数据加载器（`etf_data_loader.py`）
- 评估器适应度函数逻辑

### 需要改动的部分
- `etf_evaluator.py`：回测循环中注入 market_signals
- `initial_strategy.py`：策略接口增加 market_signals 参数
- 新增 `market_signal_provider.py`：预计算市场信号

### 可选改进（后续迭代）
- 用前瞻性标签重新训练牛熊模型（替代 HMM 回顾性标签）
- 把截面因子演化结果（IC排名）作为 ETF 选择的辅助信号
- 加入北向资金、融资融券等另类数据信号

---

## 八、快速验证路径（推荐先做）

在启动完整演化之前，先用固定规则验证框架可行性：

```bash
# 1. 生成市场信号文件
python market_signal_provider.py --output market_signals_cache.parquet

# 2. 用现有策略种子 + 市场信号跑一次完整6折CV
python etf_evaluator.py initial_strategy.py

# 3. 对比有/无市场信号的策略表现差异
```

如果加入市场信号后，2022年回撤从 -20% 改善到 -12% 以内，说明信号有效，值得启动演化。
