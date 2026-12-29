<h1 align="center"><img src="docs/banner.svg" width="100%" alt="Yudun"/></h1>

<p align="center"><a href="README.md">简体中文</a> · <b>English</b></p>

# Yudun · Training data review for prompt classifiers

**Start with the records most worth a second look.**

Two sources label the same sentence differently. A classifier repeatedly misreads an uncommon expression. Should an editor keep a hard example, revisit the labeling policy or isolate the record? Yudun brings the original text, screening signals, decisions and versioned exports into one local workspace for dataset curators, ML engineers and reviewers.

[Demo](#demo) · [Quick start](#quick-start) · [Screening methods](#screening-methods) · [Human review](#human-review) · [Exports and privacy](#exports-and-privacy) · [Troubleshooting](#troubleshooting)

`Python 3.12` · `Flask` · `SQLite` · `scikit-learn` · Optional PyTorch · [MIT](LICENSE)

## Demo

![Yudun running locally with fictional records, screening, restoring and exporting](docs/demo.gif)

[Static workbench](docs/workbench.png) · Captured in a temporary workspace. Dataset IDs are hidden. Bilingual captions and highlights were added. The last frame reports counts read from the exported archive.

| Imported | Prioritized | Restored | Final retained | Still isolated |
| ---: | ---: | ---: | ---: | ---: |
| 120 | 12 | 1 | 109 | 11 |

**Reading the example**　A 10% budget put 12 of 120 records into quarantine. Restoring one added it to the original 108 retained records. The action illustrates a state change. It says nothing about ground truth or detection accuracy.

> Yudun supports dataset review before training. A score cannot prove a backdoor exists. The tool does not filter live requests. Use one workspace on a trusted local machine.

## Quick start

The CPU workflow was verified on Windows with Python 3.12. No GPU or model download is needed for this example. The UI is in Chinese. Run the following in PowerShell.

```powershell
git clone https://github.com/lowpoint01/yudun.git
cd yudun
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe scripts/initialize_workspace.py --create
.\.venv\Scripts\python.exe app/jobs.py
```

Leave the worker running. Open a second terminal at the repository root and start the web server.

```powershell
.\.venv\Scripts\python.exe app/server.py
```

Open the [local workbench](http://127.0.0.1:8765/). Both processes use `workspace/review.sqlite3`. For a custom workspace, pass the same `--database` path to initialization, worker and server. Stop each process with Ctrl+C.

1. Select **使用本地虚构示例** to load the fictional example with 60 records per class.
2. Choose **标签与预测不一致** for label disagreement, keep 10% and click **提交筛查任务**.
3. Once the task finishes, choose **全部隔离样本** in the review filter. Inspect the text, original label, score and reason.
4. Click **恢复样本** on one record. Filter by **已恢复** to verify the change, then click **导出结果** to export.

## Data format

Import UTF-8 CSV with a header or JSONL with one object per line and integer labels. These two lines illustrate the schema only. Use the built-in sample for a complete run.

```jsonl
{"text":"Summarize the meeting notes.","label":0}
{"text":"Example flagged by a reviewer.","label":1}
```

| Input | Requirement |
| --- | --- |
| `text` | Nonempty, up to 16,000 characters |
| `label` | 0 or 1. Defaults mean ordinary text and potential prompt injection. Record actual definitions in the data card. |
| Size | 8–15,000 rows, at least 3 per class. Allow for form overhead within the 10 MiB request limit. |
| Provenance | Document origin, permission and annotation policy. Use authorized material only. |

Import checks use Unicode NFKC, case folding and whitespace normalization. Review conflicting labels against the original source. Paraphrases can remain undetected.

## Screening methods

| Question | Method | Interpretation |
| --- | --- | --- |
| Does the label need review? | `disagreement` | Character 2–4 gram TF-IDF and logistic regression. Three stratified folds yield one minus the out-of-fold probability of the assigned class. |
| Which records stand out within a class? | `spectral` | Reduce character features with truncated SVD and rank squared projections along a principal direction within each class. Rare valid subgroups can rank highly. |
| Are there repeated structures? | `shared_marker` / `multi_signal` | Auxiliary signals for shared endings and structural patterns. Routine formatting or signatures can also cluster. |
| Need model representations? | `frozen_spectral` / `trained_*` / `neural_*` | Optional research paths requiring a local model and extra dependencies. Check language suitability and sample size first. |

**Choosing the budget.** If you can read 60 of 2,000 samples today, start at 3%. The UI accepts 1–50%. Counts round up and tied scores preserve input order. A run with indistinguishable scores stops for review. Scores across methods do not share a common probability scale.

## Human review

**Example: a quoted instruction.** A training example about prompt injection may quote an instruction as teaching material. Check whether the labeling policy distinguishes discussing an instruction from giving one. Restore the record if the original label is justified. Otherwise keep it isolated and document the uncertainty. Correct labels upstream and import a new version when needed.

| Action | Result |
| --- | --- |
| Restore | Marks the record `restored` and includes it in the retained set without changing the label |
| Confirm isolation | Keeps it `quarantined` while distinguishing reviewed from pending records |
| Audited review | Saves reason, note, reviewer alias and declared actor. Browser timing cannot verify identity or attention |
| Rescreen | Resets the current review state. Export the version you need first |

### Independent review with a fixed queue

1. The organizer keeps the complete ZIP, receipt and verification digests private.
2. Redact the source text before distribution. Give authorized reviewers only `queue.json` and an independently verified digest. The queue still contains text.
3. Review in a separate workspace. On return, preview the decisions, skips and incomplete rows. Check the original version before applying the results.

```powershell
.\.venv\Scripts\python.exe app/blind_review.py serve --help
```

## Exports and privacy

> **Keep the full ZIP private.** Archives can include `original.csv` or `original.jsonl`, review notes, provenance and isolated text. Neither quarantine nor export anonymizes a dataset.

| File | Purpose |
| --- | --- |
| `retained.jsonl` | Unflagged and restored records. Check fields and permissions before downstream training. |
| `quarantined.jsonl` | All remaining isolated records, including those awaiting review. |
| `events.jsonl` · `evaluations.jsonl` | Actions and evaluations. The audit chain has no independent external anchor. |
| `provenance.json` · `quality.json` · `data_card.json` | Provenance and available quality checks, labeling definitions and permissions. |
| `manifest.json` | Snapshot inventory and integrity details. |

Rename the demo download to `review.zip` and run this Python snippet locally. It counts records without extracting files or printing text.

```python
from zipfile import ZipFile

with ZipFile("review.zip") as archive:
    for name in ("retained.jsonl", "quarantined.jsonl"):
        with archive.open(name) as rows:
            print(name, sum(1 for row in rows if row.strip()))
```

## Architecture

```mermaid
flowchart LR
  UI[Web UI] --> API[Flask / Waitress]
  API --> DB[(SQLite)]
  DB <--> W[Local worker]
  W --> CPU[CPU baselines]
  W --> GPU[Optional local model]
  DB --> R[Review]
  R --> X[Versioned ZIP]
  R --> E[Optional evaluation]
```

| Source | Role |
| --- | --- |
| [core](app/core.py) · [data provenance](app/data_provenance.py) | Import, quality checks, ranking and snapshot export |
| [server](app/server.py) · [jobs](app/jobs.py) | Loopback server, queue, version checks and retries |
| [sessions](app/review_sessions.py) · [blind review](app/blind_review.py) · [apply](scripts/apply_blind_review.py) | Review sessions, material checks and decision application |
| [training](app/training_runtime.py) · [profiles](app/execution_profiles.py) · [evaluation](app/evaluation_jobs.py) | Optional training profiles, checkpoints and held-out evaluation |
| [workspace](scripts/manage_workspace.py) · [backup](app/workspace_backup.py) | Backup, verification and restore |

## Optional models and evaluation

The base installation excludes weights. Frozen encoding can fall back to CPU. Fine-tuned and neural clustering modes require at least 200 rows. Advanced modes need PyTorch, CUDA where applicable and [additional packages](requirements-rebuild.in). Place an authorized snapshot of `sentence-transformers/all-MiniLM-L6-v2` under `models/huggingface_http/` using the [pinned configuration](app/representation_screen.py). Validate the English model separately on Chinese text.

**Did the metric change simply because the dataset got smaller?** Compare the original dataset, reviewed records and a random removal control of equal size with equal update budgets. Inspect accuracy, macro F1 and confusion matrices for each seed. If the minority class suffers, revisit valid examples that may have ranked highly.

- Each training group must have 200–15,000 samples and at least three per class. The 120-record demo is too small for this experiment.
- Use 8–2,000 independent test records with at least three per class. Keep training records out of evaluation. Supply CSV, JSONL or JSON matching the [input checks](app/evaluation_jobs.py).
- This walkthrough validates the CPU path only. It provides no GPU retraining results or real-world protection claims.

## Backup and tests

Stop both processes before backup. Keep the manifest digest separately. Restore to a new directory and verify the contents before switching databases.

```powershell
.\.venv\Scripts\python.exe scripts/manage_workspace.py backup --destination ../yudun-backup
.\.venv\Scripts\python.exe scripts/manage_workspace.py verify --backup ../yudun-backup
.\.venv\Scripts\python.exe scripts/manage_workspace.py restore --backup ../yudun-backup --destination ../yudun-restored
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Optional tests require PyTorch or Playwright. Install Chromium and set `YUDUN_BROWSER_TESTS=1` for browser tests. Keep workspaces, review queues, models, backups, exports and logs in private directories.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Job remains queued | Check `worker_online` in [health](http://127.0.0.1:8765/api/health) and confirm both processes use the same database. |
| Count visible but table empty | Select 全部隔离样本 in place of 尚未筛查. |
| Failed or interrupted job | Check versions, model and resources. Only failed or interrupted jobs allow explicit retries. Start a new job after code or data changes. |
| Conflicting review edits | Refresh and inspect the newest decision and version. Never apply an old queue to a new dataset. |

Use fictional samples in issue reports. Remove machine paths, account details, session values and original records.

[MIT](LICENSE) · Lowpoint
