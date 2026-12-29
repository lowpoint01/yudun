<h1 align="center"><img src="docs/banner.svg" width="100%" alt="Yudun"/></h1>

<p align="center"><a href="README.md">简体中文</a> · <b>English</b></p>

# Yudun · Local training data review for prompt classifiers

Yudun helps maintainers of binary prompt classifiers inspect possible mislabels, unusual records and suspected backdoor contamination. Prioritize a review queue, temporarily isolate records, restore false positives and export versioned datasets.

![Chinese-language workbench with fictional records](docs/workbench.png)

> Screening prioritizes review. A score cannot establish poisoning or certify a cleaned model. Keep the service on loopback and use a trusted local machine.

## Quick start

The CPU workflow was tested on Windows with Python 3.12. No model download is required for the lightweight baselines. Run in PowerShell.

```powershell
git clone https://github.com/lowpoint01/yudun.git
cd yudun
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe scripts/initialize_workspace.py --create
.\.venv\Scripts\python.exe app/jobs.py
```

Leave the worker running. In another terminal at the repository root, start the server.

```powershell
.\.venv\Scripts\python.exe app/server.py
```

Open the [workbench](http://127.0.0.1:8765/). If jobs stay queued, check [worker_online](http://127.0.0.1:8765/api/health). Both processes should use the same database, by default `workspace/review.sqlite3`. Stop each with Ctrl+C.

1. Click **使用本地虚构示例** to generate 120 fictional records.
2. Choose **标签与预测不一致** for label disagreement and submit with a 10% review budget.
3. Inspect the 12 candidates. This count reflects the budget, not detection accuracy. Restore records or keep them isolated after reviewing their labels.
4. Export the ZIP before rescoring. A new screening run resets current review decisions.

## Input and output

Use UTF-8 CSV with a header or JSONL with one object per line. Supply nonempty `text` and binary `label` fields. JSONL labels are integers. Defaults are ordinary content (0) and potential prompt injection (1). Record actual label definitions, origin and licensing at import.

Training imports accept 8–15,000 records, at least three per class and at most 16,000 characters per text. Leave room for form overhead within the 10 MB request limit.

Exports separate `retained.jsonl` from `quarantined.jsonl`. Inspect `events.jsonl`, `provenance.json` and `manifest.json` for history and consistency. The audit chain cannot independently verify reviewer identity. Exports may include original text. Keep all workspaces, backups and review packages private.

## Architecture

| Component | Responsibility |
| --- | --- |
| [Core](app/core.py) and [provenance](app/data_provenance.py) | Parse, check duplicates, rank records and track versions |
| [Server](app/server.py) and [worker](app/jobs.py) | Handle local requests, cancellation and job status |
| [Review](app/review_sessions.py) and [fixed queues](app/blind_review.py) | Collect decisions and [apply them](scripts/apply_blind_review.py) to the matching snapshot |
| [Training](app/training_runtime.py) and [evaluation](app/evaluation_jobs.py) | Optional retraining, checkpoints and independent evaluation |

Advanced modes need compatible PyTorch and CUDA builds, [extra dependencies](requirements-rebuild.in) and a local snapshot of `sentence-transformers/all-MiniLM-L6-v2`. See [the pinned revision](app/representation_screen.py) and cache root `models/huggingface_http/`. Validate language suitability separately. Weights and historical study results are excluded.

## Backup and tests

Stop both processes first. Save the backup digest separately and restore into a new directory.

```powershell
.\.venv\Scripts\python.exe scripts/manage_workspace.py backup --destination ../yudun-backup
.\.venv\Scripts\python.exe scripts/manage_workspace.py verify --backup ../yudun-backup
.\.venv\Scripts\python.exe scripts/manage_workspace.py restore --backup ../yudun-backup --destination ../yudun-restored
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Some tests require PyTorch. Browser tests require Playwright, Chromium and `YUDUN_BROWSER_TESTS=1`.

[MIT License](LICENSE) · Lowpoint
