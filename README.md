<h1 align="center"><img src="docs/banner.svg" width="100%" alt="语盾 · Yudun"></h1>

<p align="center"><b>简体中文</b> · <a href="README_EN.md">English</a></p>

# 语盾 · 恶意提示识别模型的训练数据筛查与清洗

语盾面向维护二分类提示识别模型的开发者和数据审核人员。它把可能存在错标、文本异常或后门污染的训练样本排成复核队列。你可以检查原文、记录决定、恢复误隔离的样本，并导出可追溯的训练数据版本。

[快速开始](#快速开始) · [数据格式](#数据格式) · [工作原理](#工作原理) · [备份与测试](#备份与测试) · [MIT](LICENSE)

![语盾本地工作台，使用程序生成的虚构样本](docs/workbench.png)

> 分数用于安排复核顺序。仅凭排序无法确认投毒，也无法证明清洗后的模型安全。请在受信任的个人电脑上使用，保持服务仅监听本机。

## 快速开始

基础版在 Windows、Python 3.12 下验证。建议先使用 CPU 轻量筛查，无须下载模型。以下命令在 PowerShell 中执行。

```powershell
git clone https://github.com/lowpoint01/yudun.git
cd yudun
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe scripts/initialize_workspace.py --create
.\.venv\Scripts\python.exe app/jobs.py
```

保留任务进程，在仓库根目录另开一个终端运行网页服务。

```powershell
.\.venv\Scripts\python.exe app/server.py
```

访问 [本地工作台](http://127.0.0.1:8765/)。如果任务一直在排队，检查 [健康状态](http://127.0.0.1:8765/api/health) 中的 `worker_online`。两个进程应指向同一数据库，默认路径为 `workspace/review.sqlite3`。退出时在两个终端分别按 Ctrl+C。

### 第一次复核

1. 点击「使用本地虚构示例」，确认导入 120 条样本。
2. 选择「标签与预测不一致 · 轻量基线」，保持 10% 的优先复核比例，提交任务。
3. 在隔离区查看 12 条候选样本，对照标签定义决定保留隔离或恢复。此处的 12 是复核预算，不能当作检出数。
4. 导出 ZIP，核对保留集、隔离集和决定记录。再次筛查会重置当前复核状态，请先保存需要留存的版本。

## 数据格式

支持 UTF-8 CSV 和 JSONL，必需字段为 `text` 与 `label`。CSV 第一行是表头，JSONL 每行一个对象，标签使用整数 0 或 1。默认解释为正常内容和潜在提示注入。实际标签含义请在导入数据卡中明确填写。

| 项目 | 约束 |
| --- | --- |
| 训练样本 | 8 至 15,000 条，每类至少 3 条 |
| 单条文本 | 非空，最多 16,000 字符 |
| 常规上传 | 请求上限 10 MB，需预留表单开销 |
| 推荐记录 | 来源、许可、标签含义、采集范围 |

同一文本出现不同标签时，先核对来源与标注规范。质量检查会提示重复和冲突，是否修改由复核者判断。

## 工作原理

```mermaid
flowchart LR
  A[导入与质量检查] --> B[本地筛查]
  B --> C[候选隔离]
  C --> D[人工复核]
  D --> E[保留隔离]
  D --> F[恢复到保留集]
  E --> G[版本化导出]
  F --> G
  G --> H[可选独立评估]
```

| 模块 | 职责 |
| --- | --- |
| [数据与筛查](app/core.py) · [来源检查](app/data_provenance.py) | 解析样本、核对标签冲突、按分数排序，记录版本与操作 |
| [网页服务](app/server.py) · [任务进程](app/jobs.py) | 本地交互、排队、取消、任务状态与版本冲突检查 |
| [复核会话](app/review_sessions.py) · [固定队列](app/blind_review.py) | 逐条记录决定，支持固定顺序和独立复核 |
| [复核回写](scripts/apply_blind_review.py) | 校验材料和原始版本，避免将旧决定写入已更改的数据集 |
| [训练运行时](app/training_runtime.py) · [独立评估](app/evaluation_jobs.py) | 可选模型训练、检查点及对照评估 |

轻量模式可以检查标签与预测的分歧，或使用字符表示寻找异常。高分也可能来自稀有词汇、正常的长尾文本或标注规范差异。按比例隔离前，先估算可用的人工复核时间。

### 模型与运行环境

进阶模式保留了神经表征和重训评估代码。需要另配兼容的 PyTorch、CUDA 和 [额外依赖](requirements-rebuild.in)。本地模型为 `sentence-transformers/all-MiniLM-L6-v2`，修订号与缓存路径见 [模型配置](app/representation_screen.py)。需要自行准备合法取得的匹配快照，缓存根目录为 `models/huggingface_http/`。基础安装不包含这些资源。英文模型在中文任务上的表现需要单独评估。

### 导出文件与隐私

- `retained.jsonl` 和 `quarantined.jsonl` 分别保存保留和隔离记录。
- `events.jsonl`、`provenance.json` 和 `manifest.json` 用于复核操作、来源与文件一致性。审计链没有独立外部锚点，无法独立核实操作者身份。
- 导出包可能包含原文、复核说明及来源信息。隔离并不会从磁盘擦除原文。不要把工作区、备份、复核材料或导出包提交到公开仓库。

## 备份与测试

先停止服务和任务进程。保管好备份命令输出的清单摘要。恢复时使用尚不存在的新目录。

```powershell
.\.venv\Scripts\python.exe scripts/manage_workspace.py backup --destination ../yudun-backup
.\.venv\Scripts\python.exe scripts/manage_workspace.py verify --backup ../yudun-backup
.\.venv\Scripts\python.exe scripts/manage_workspace.py restore --backup ../yudun-backup --destination ../yudun-restored
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

基础测试覆盖导入、复核、导出、并发、审计与备份。部分测试需要 PyTorch。浏览器测试需安装 Playwright 和 Chromium，并设置 `YUDUN_BROWSER_TESTS=1`。仓库只提供工具源码、测试和虚构示例生成逻辑，不附带真实样本、权重、历史实验结果或工作区。

## 许可证

[MIT](LICENSE) · Lowpoint
