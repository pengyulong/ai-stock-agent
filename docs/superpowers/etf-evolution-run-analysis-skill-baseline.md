# ETF Evolution Run Analysis Skill Baseline

## Purpose
记录创建 skill 前的基线失败模式，用于指导 `etf-evolution-run-analysis` 技能内容。

## Baseline Failure Modes Observed

1. **Trace append 混淆**
   - `llm_traces/llm_generation_traces.jsonl` 是 append 文件。
   - 如果直接全量统计，会把多个 run 混在一起。
   - 必须按最新日志时间窗口或最新 run 的 iteration 时间过滤。

2. **Checkpoint programs 目录残留旧程序**
   - `checkpoints/checkpoint_200/programs/` 可能保留旧 run 的 JSON 文件。
   - 如果直接扫描目录，会把历史 0.568 程序误判为当前 run 程序。
   - 必须用 `checkpoint_200/metadata.json` 中 `archive` 和 `islands` 的 ID 过滤。

3. **日志无 ERROR 不代表无问题**
   - evaluator/adapter 可能把异常转成低分或空仓。
   - 必须检查低分簇、failure_type、0.05 保底分、trace response 中未定义变量/非法字段。

4. **运行结束判断不能只看 best 文件**
   - best 文件可能来自部分完成的 run。
   - 必须同时检查 checkpoint_200、日志 completion marker、进程状态。

5. **知识库状态会被回写快速污染**
   - seed-only run 后 active 会迅速混入 evolution/expert_advisor。
   - 必须检查 source 分布、embedding 维度、zero_norm_count、旧协议词/旧指标污染。
