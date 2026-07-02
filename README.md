# AI Stock Agent

基于 OpenEvolve 的 A 股 ETF 策略自动演化系统。项目使用 LLM 生成和改进 ETF 横截面特征工程函数，并通过 LightGBM LambdaRank 在 2019-2024 年 6 折交叉验证中评估策略表现。

## 核心思路

- `initial_strategy.py` 提供演化种子函数 `compute_features(raw_features)`。
- `evaluator.py` 负责构造训练样本、训练 LambdaRank、回测 Top-K ETF 组合并计算综合评分。
- `data_loader.py` 从 Tushare 加载 ETF 行情、份额、净值等数据，并生成动量、波动率、量价、K 线形态、折溢价和资金流特征。
- `prompts/` 与 `knowledge_base/` 为 LLM 演化提供约束、历史经验和专家知识。

## 快速开始

```bash
pip install -r requirements.txt
cp .env.example .env
# 编辑 .env，填入 TUSHARE_TOKEN、DEEPSEEK_API_KEY 等本地密钥
bash run.sh 200
```

## 常用命令

```bash
# 运行 200 轮演化
bash run.sh 200

# 从最新 checkpoint 恢复演化
bash run.sh --resume 200

# 单次评估当前种子策略
python evaluator.py initial_strategy.py

# 生成日度信号，不更新状态、不发送飞书
python daily_signal.py --dry-run --no-feishu

# 查看演化可视化
streamlit run visualize_evolution.py
```

## 环境变量

所有密钥都应放在本地 `.env` 文件中，`.env` 已被 `.gitignore` 忽略，不应提交到代码库。公开仓库只保留 `.env.example` 作为模板。

主要变量：

- `TUSHARE_TOKEN` 或 `TUSHARE_PRO_TOKEN`：Tushare 数据 API token。
- `DEEPSEEK_API_KEY`：演化和日度信号使用的 LLM API key。
- `DEEPSEEK_MODEL_NAME`、`DEEPSEEK_FAST_MODEL_NAME`：主模型和快速模型名称。
- `TAVILY_API_KEY`、`EXA_API_KEY`、`BAIDU_SEARCH_API_KEY`：Expert Advisor 可选搜索服务。
- `FEISHU_WEBHOOK_URL`、`FEISHU_SECRET`：日度信号飞书通知，可选。

## 项目结构

```text
├── initial_strategy.py       # 演化种子：compute_features(raw_features)
├── evaluator.py              # 6 折 CV + LambdaRank + ETF 回测评估器
├── data_loader.py            # Tushare ETF 数据加载与衍生特征
├── factor_strategy_adapter.py# 因子策略适配器
├── ml_strategy_adapter.py    # ML 排序策略适配器
├── daily_signal.py           # 日度实盘信号生成脚本
├── config.yaml               # 演化、知识库、专家顾问配置
├── run.sh                    # 一键运行演化脚本
├── prompts/                  # LLM 提示词模板
├── seeds/                    # 多岛屿初始种子
├── framework/                # 诊断、配置、回测等通用框架
├── knowledge_base/           # RAG 知识库源码与种子知识
├── models/                   # 可选模型组件
├── tests/                    # 单元测试
└── docs/                     # 设计文档与归档说明
```

## 不提交的本地文件

以下内容属于本地运行状态或私密配置，不应上传到 GitHub：

- `.env`、`.env.*`：真实密钥。
- `.claude/`、`.comate/`、`.vscode/`、`.idea/`、`CLAUDE.md`：本地 IDE 或 Agent 配置。
- `data_cache/`、`openevolve_etf_output/`、`daily_signal_reports/`：数据缓存和运行输出。
- `knowledge_base/*.db`、`knowledge_base/*.npy`、`knowledge_base_etf/*.db`、`*.jsonl`：运行时数据库、embedding 与 trace。
- `findings.md`、`progress.md`、`task_plan.md`、`IMPLEMENTATION_PLAN.md`：本地进度和任务计划。

## 验证

```bash
python -m compileall -q evaluator.py data_loader.py factor_strategy_adapter.py daily_signal.py initial_strategy.py knowledge_base framework models
python -m pytest
```

注意：完整测试和演化运行需要本地 `.env` 中配置可用的 Tushare 与 LLM API key。
