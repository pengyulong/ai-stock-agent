# Repository Archive Checklist

Last reviewed: 2026-06-25

## Purpose

This repository is intended to be publishable as a runnable AI Stock Agent codebase while keeping local secrets, runtime artifacts, experiment outputs, and IDE/agent state out of Git.

## Runnable Entry Points

- Install dependencies: `pip install -r requirements.txt`
- Configure environment: `cp .env.example .env`, then fill local secrets.
- Run evolution: `bash run.sh 200`
- Resume evolution: `bash run.sh --resume 200`
- Evaluate a strategy: `python evaluator.py initial_strategy.py`
- Generate daily signal dry run: `python daily_signal.py --dry-run --no-feishu`
- Visualize evolution output: `streamlit run visualize_evolution.py`

## Required Environment Variables

- `TUSHARE_TOKEN` or `TUSHARE_PRO_TOKEN`: market data access.
- `DEEPSEEK_API_KEY`: LLM calls for evolution and daily signal advice.
- `DEEPSEEK_MODEL_NAME`, `DEEPSEEK_FAST_MODEL_NAME`: model names.
- `TAVILY_API_KEY`, `EXA_API_KEY`, `BAIDU_SEARCH_API_KEY`: optional Expert Advisor search providers.
- `FEISHU_WEBHOOK_URL`, `FEISHU_SECRET`, `FEISHU_BOT_SECRET`: optional Feishu notification.

## Files Safe to Publish

- Source code: `*.py`, `framework/`, `knowledge_base/` source modules, `models/` source modules.
- Configuration templates: `config.yaml`, `.env.example`, `requirements.txt`.
- Prompt and seed templates: `prompts/`, `seeds/`, `knowledge_base/seed_knowledge.json`.
- Public docs: `README.md`, `docs/` design and archive notes.
- Tests: `tests/`.

## Files to Keep Local

- Secrets: `.env`, `.env.*` except `.env.example`.
- IDE and agent state: `.claude/`, `.comate/`, `.vscode/`, `.idea/`, `CLAUDE.md`.
- Market data and generated outputs: `data_cache/`, `openevolve_etf_output/`, `bak.eft_output/`, `_archived_evolution_outputs/`, `_backups/`, `daily_signal_reports/`.
- Runtime knowledge-base state: `knowledge_base/*.db`, `knowledge_base/*.npy`, `knowledge_base/*.lock`, `knowledge_base/backups/`, `knowledge_base_etf/*.db`, `knowledge_base_etf/*.jsonl`.
- Local progress notes: `findings.md`, `progress.md`, `task_plan.md`, `IMPLEMENTATION_PLAN.md`.
- Logs and trace files: `*.log`, `*.jsonl` runtime traces.

## Scan Results

- A local `.env` file was detected during cleanup. Secret values were not copied into docs or code.
- `.env.example` contains placeholders only and is safe to publish.
- `.gitignore` now excludes secrets, IDE/agent state, local progress notes, runtime outputs, caches, trace files, and knowledge-base runtime data.
- Python syntax check passed with `python -m compileall -q evaluator.py data_loader.py factor_strategy_adapter.py daily_signal.py initial_strategy.py knowledge_base framework models`.
- `pytest` is installed. Full test run still requires deciding whether to include or untrack existing runtime artifacts before publishing.

## Pre-Push Checklist

1. Run `git status --short` and inspect every tracked change.
2. Remove tracked runtime artifacts from Git index with `git rm --cached` after confirming they should stay local.
3. Re-run a secret scan on tracked files only.
4. Run syntax check and, if local API/data dependencies are available, run `python -m pytest`.
5. Confirm the GitHub remote and target branch.
6. Commit only source, public configs, docs, prompts, seeds, and tests.
7. Push after verifying no real `.env` value or runtime database/trace file remains tracked.
