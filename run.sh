#!/bin/bash
# ETF策略演化运行脚本
# 用法: bash run.sh [--resume] [iterations]

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

RESUME=${OPENEVOLVE_RESUME:-0}
if [ "${1:-}" = "--resume" ]; then
    RESUME=1
    shift
fi

# 默认迭代次数
ITERATIONS=${1:-200}

# 检查环境变量
if [ -f .env ]; then
    source .env 2>/dev/null || true
fi

if [ -z "$TUSHARE_TOKEN" ]; then
    echo "错误: 缺少 TUSHARE_TOKEN 环境变量"
    echo "请在 .env 文件中设置: TUSHARE_TOKEN=你的token"
    exit 1
fi

if [ -z "$DEEPSEEK_API_KEY" ]; then
    echo "错误: 缺少 DEEPSEEK_API_KEY 环境变量"
    echo "请在 .env 文件中设置: DEEPSEEK_API_KEY=你的key"
    exit 1
fi

echo "=========================================="
echo "  A股ETF策略自动演化"
echo "=========================================="
echo "迭代次数: $ITERATIONS"
echo "数据范围: 2019-2024 (6折CV)"
echo "目标: 年化25%+, 回撤<15%"
echo "启动模式: $([ "$RESUME" = "1" ] && echo "resume" || echo "clean start")"
echo "=========================================="

CHECKPOINT_DIR="./openevolve_etf_output/checkpoints"
LATEST_CHECKPOINT=""
if [ "$RESUME" = "1" ] && [ -d "$CHECKPOINT_DIR" ]; then
    LATEST_CHECKPOINT=$(ls -d ${CHECKPOINT_DIR}/checkpoint_* 2>/dev/null | sort -V | tail -1)
fi

OPENEVOLVE_RUN="openevolve-run"

if [ "$RESUME" = "1" ] && [ -n "$LATEST_CHECKPOINT" ]; then
    echo "从检查点恢复: $LATEST_CHECKPOINT"
    "$OPENEVOLVE_RUN" \
        initial_strategy.py \
        evaluator.py \
        --config config.yaml \
        --checkpoint "$LATEST_CHECKPOINT" \
        --iterations "$ITERATIONS" \
        --output ./openevolve_etf_output
else
    if [ "$RESUME" = "1" ]; then
        echo "未找到 checkpoint，改为全新启动演化"
    else
        echo "全新启动演化"
    fi
    "$OPENEVOLVE_RUN" \
        initial_strategy.py \
        evaluator.py \
        --config config.yaml \
        --iterations "$ITERATIONS" \
        --output ./openevolve_etf_output
fi

echo ""
echo "演化完成！结果保存在 ./openevolve_etf_output/"
