# ETF 策略演化系统迁移方案

## 背景

当前 `examples/factor_evolution/` 目录混杂了截面因子演化、ETF策略演化、牛熊检测实验、多次对比测试等内容，文件超过 50 个，输出目录超过 10 个。需要将 **ETF 策略演化** 这条线迁移到一个干净的独立项目中。

---

## 迁移范围

### 带走的（核心可复用组件）

| 类别 | 文件 | 用途 |
|------|------|------|
| 演化框架 | `framework/` 整个目录 | BaseEvaluator, Diagnostics, Backtest, PromptBuilder, ConfigSchema |
| 知识库 | `knowledge_base/*.py` + `kb_schema.sql` | RAG检索+回写闭环 |
| 数据加载 | `etf_data_loader.py` | Tushare ETF/指数数据加载+parquet缓存 |
| 评估器 | `etf_evaluator.py` | 6折CV回测引擎+适应度函数 |
| 策略种子 | `initial_strategy.py` | 演化起点 |
| ETF配置 | `etf_config.yaml` | 演化参数、岛屿、LLM、知识库配置 |
| Prompt模板 | `prompts_etf/` | system_message + user_message |
| 运行脚本 | `run_etf_evolution.sh` | 一键启动 |
| 市场信号 | `bear_bull_regime_detector/` | HMM+LGB牛熊模型（作为信号源） |

### 不带走的

| 类别 | 说明 |
|------|------|
| 截面因子演化 | `evaluator.py`, `data_loader.py`, `initial_factor.py`, `config.yaml`, `prompts/` |
| STST实验 | `stst_*.py`, `train_stst_*.py`, `compare_models*.py` |
| 旧regime检测 | `regime_detector.py`, `test_regime_*.py` |
| 所有输出目录 | `output*/`, `data_cache/` |
| 回测脚本 | `backtest_*.py`, `evaluate_best_factor.py` |
| 打包目录 | `regime_model_package/` |
| 复盘文档 | `RETROSPECTIVE.md`（经验已内化到方案中） |

---

## 新项目目录结构

```
etf-evolution/
├── README.md                    # 项目说明
├── requirements.txt             # Python依赖
├── .env.example                 # 环境变量模板
├── config.yaml                  # 演化配置
├── initial_strategy.py          # 策略种子（EVOLVE-BLOCK）
├── evaluator.py                 # ETF回测评估器
├── market_signals.py            # 市场信号预计算（新增）
├── data_loader.py               # ETF数据加载器
├── run.sh                       # 一键运行
├── prompts/
│   ├── system_message.txt       # LLM系统提示
│   ├── full_rewrite_user.txt    # 全量重写提示
│   └── exploration_user.txt     # 探索性变异提示
├── framework/                   # 通用演化框架
│   ├── __init__.py
│   ├── base_evaluator.py
│   ├── diagnostics.py
│   ├── backtest.py
│   ├── config_schema.py
│   └── prompt_builder.py
├── knowledge_base/              # RAG知识库
│   ├── __init__.py
│   ├── kb_manager.py
│   ├── kb_embedder.py
│   ├── kb_retriever.py
│   ├── kb_writer.py
│   ├── kb_schema.sql
│   └── seed_knowledge.json      # ETF策略领域种子
├── models/                      # 预训练模型
│   └── bull_bear/               # 牛熊检测模型
│       ├── lgb_bull_bear.pkl
│       ├── hmm_model.pkl
│       ├── feat_cols.pkl
│       └── README.md            # 模型说明
└── data_cache/                  # 运行时自动生成
```

---

## 迁移步骤

### Step 1: 创建新项目

```bash
mkdir -p ~/workspace/etf-evolution
cd ~/workspace/etf-evolution
git init
```

### Step 2: 复制核心文件

```bash
SRC=~/workspace/openevolve/examples/factor_evolution

# 框架
cp -r $SRC/framework .
rm -rf framework/__pycache__

# 知识库（只要代码和schema，不要db和embedding）
mkdir -p knowledge_base
cp $SRC/knowledge_base/__init__.py knowledge_base/
cp $SRC/knowledge_base/kb_manager.py knowledge_base/
cp $SRC/knowledge_base/kb_embedder.py knowledge_base/
cp $SRC/knowledge_base/kb_retriever.py knowledge_base/
cp $SRC/knowledge_base/kb_writer.py knowledge_base/
cp $SRC/knowledge_base/kb_schema.sql knowledge_base/

# 数据加载器
cp $SRC/etf_data_loader.py data_loader.py

# 评估器
cp $SRC/etf_evaluator.py evaluator.py

# 策略种子
cp $SRC/initial_strategy.py .

# 配置
cp $SRC/etf_config.yaml config.yaml

# Prompt模板
mkdir -p prompts
cp $SRC/prompts_etf/* prompts/

# 运行脚本
cp $SRC/run_etf_evolution.sh run.sh

# 牛熊模型
mkdir -p models/bull_bear
cp $SRC/bear_bull_regime_detector/lgb_bull_bear.pkl models/bull_bear/
cp $SRC/bear_bull_regime_detector/hmm_model.pkl models/bull_bear/
cp $SRC/bear_bull_regime_detector/feat_cols.pkl models/bull_bear/
```

### Step 3: 调整导入路径

迁移后需要修改的导入：

```python
# evaluator.py 中：
# 旧: from etf_data_loader import ETFDataLoader
# 新:
from data_loader import ETFDataLoader

# config.yaml 中：
# 旧: template_dir: "./prompts_etf"
# 新:
#   template_dir: "./prompts"
#
# 旧: module_dir: "./knowledge_base"
#     db_path: "./knowledge_base_etf/kb_store.db"
#     seed_file: "./knowledge_base_etf/seed_knowledge.json"
# 新:
#   module_dir: "./knowledge_base"
#   db_path: "./knowledge_base/kb_store.db"
#   seed_file: "./knowledge_base/seed_knowledge.json"

# run.sh 中：
# 旧: OPENEVOLVE_RUN="$(cd "$SCRIPT_DIR/../.." && pwd)/openevolve-run.py"
# 新: 需要指向 openevolve 安装位置，或直接用 pip install 后的命令
```

### Step 4: 安装 OpenEvolve 依赖

```bash
# 方式A: pip安装（推荐）
pip install openevolve

# 方式B: 开发模式引用
pip install -e ~/workspace/openevolve
```

### Step 5: 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 填入：
# TUSHARE_TOKEN=你的token
# LLM_API_KEY=你的key
# LLM_API_BASE=你的endpoint
```

### Step 6: 初始化知识库

```bash
python -c "from knowledge_base import KBManager; KBManager('knowledge_base/kb_store.db').init_db()"
```

### Step 7: 验证

```bash
# 验证数据加载
python -c "from data_loader import ETFDataLoader; print('ok')"

# 验证评估器
python evaluator.py initial_strategy.py

# 验证演化（跑5轮）
bash run.sh 5
```

---

## 迁移后需要新写的文件

### `requirements.txt`

```
openevolve>=0.1.0
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
lightgbm>=4.0
tushare>=1.2
python-dotenv>=1.0
joblib>=1.3
```

### `.env.example`

```
TUSHARE_TOKEN=
LLM_API_KEY=
LLM_API_BASE=
```

### `knowledge_base/seed_knowledge.json`

需要为 ETF 策略领域重新编写种子知识（10-20条），覆盖：
- 动量轮动经验（回看窗口、衰减、行业轮动节奏）
- 风控经验（止损阈值、波动率自适应仓位）
- 熊市防守经验（2022年教训、减仓时机）
- 红利底仓经验（配置比例、再平衡频率）
- 市场信号使用经验（趋势确认、波动率过滤）

### `market_signals.py`（新增）

预计算市场状态信号，供策略函数使用。参考 `ETF_TIMING_STRATEGY_PLAN.md` Phase 1 的设计。

### `models/bull_bear/README.md`

```markdown
# 牛熊检测模型

HMM标注 + LightGBM 二分类模型。

## 输入
沪深300日线数据，31个技术特征（Z-score标准化，窗口250日）。

## 输出
- bull_prob: 牛市概率 (0~1)
- 判定规则: >0.65 牛市, <0.35 熊市, 中间震荡

## 注意事项
- 模型检测的是"当前状态"而非"未来方向"
- 信号有滞后性，不能单独用于择时
- 建议作为多信号之一，配合趋势和波动率使用
- 特征列表见 feat_cols.pkl
```

---

## 与 OpenEvolve 的关系

新项目**依赖** OpenEvolve 但不包含它：

```
openevolve (pip包)          etf-evolution (新项目)
├── controller.py           ├── config.yaml
├── database.py             ├── initial_strategy.py  ← 演化目标
├── evaluator.py            ├── evaluator.py         ← 适应度函数
├── iteration.py            ├── data_loader.py
├── llm/                    ├── market_signals.py
├── prompt/                 ├── framework/
└── openevolve-run.py       ├── knowledge_base/
    ↑                       └── models/
    │
    └── run.sh 调用 openevolve-run.py
```

运行时 `openevolve-run.py` 读取 `config.yaml`，加载 `initial_strategy.py` 和 `evaluator.py`，启动演化循环。新项目只需要提供这两个入口文件和配置。

---

## 后续迭代方向

迁移完成后，在新项目中按优先级推进：

1. **Phase 1**：加入 `market_signals.py`，改造 evaluator 注入信号
2. **Phase 2**：编写 ETF 领域种子知识（10-20条）
3. **Phase 3**：运行 200 轮演化，建立 baseline
4. **Phase 4**：用前瞻性标签重训牛熊模型（替代 HMM 滞后标签）
5. **Phase 5**：2026 样本外验证 + 实盘信号输出
