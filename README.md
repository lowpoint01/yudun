<h1 align="center"><img src="docs/banner.svg" width="100%" alt="语盾 · Yudun"></h1>

<p align="center"><b>简体中文</b> · <a href="README_EN.md">English</a></p>

# 语盾 · 恶意提示识别模型训练数据后门筛查与清洗

**给一批带标签的文本，先找出最值得人看的那一小部分。**

同一句话在两个来源里被标成不同类别，或者一组少见的表达被模型反复判错，应该改标签、保留难例，还是暂时隔离？语盾把筛查线索、原始文本、复核决定和导出版本放在一个本地工作台里，方便数据标注人员、模型开发者与审核人员一起追溯判断依据。

[动态演示](#动态演示) · [快速开始](#快速开始) · [筛查方法](#筛查方法) · [人工复核](#人工复核) · [导出与隐私](#导出与隐私) · [常见问题](#常见问题)

`Python 3.12` · `Flask` · `SQLite` · `scikit-learn` · 可选 PyTorch · [MIT](LICENSE)

## 动态演示

![语盾实机演示：导入虚构样本、筛查、恢复一条记录并导出](docs/demo.gif)

[查看静态工作台](docs/workbench.png) · 画面来自临时工作区，隐藏了数据集编号，添加了双语字幕和操作提示。末帧数字来自导出包的实际记录数。

| 导入 | 优先复核 | 恢复 | 最终保留 | 仍隔离 |
| ---: | ---: | ---: | ---: | ---: |
| 120 条 | 12 条 | 1 条 | 109 条 | 11 条 |

**如何读这组数字**　复核预算设为 10%，因此 120 条中有 12 条先进入隔离区。演示将其中 1 条恢复到原先保留的 108 条中。这个操作只展示状态变化，没有验证样本真值。12 条候选不等于 12 条投毒记录。

> 语盾用于训练前的数据复核。它无法凭单个分数证明后门存在，也不承担线上请求拦截。只在可信、单机、单工作区环境中使用。

## 快速开始

以下流程在 Windows 和 Python 3.12 上验证。先用轻量模式跑通复核，无需 GPU 或下载模型。打开 PowerShell，执行以下命令。

```powershell
git clone https://github.com/lowpoint01/yudun.git
cd yudun
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe scripts/initialize_workspace.py --create
.\.venv\Scripts\python.exe app/jobs.py
```

保留任务进程，在仓库根目录另开一个终端启动网页服务。

```powershell
.\.venv\Scripts\python.exe app/server.py
```

打开 [本地工作台](http://127.0.0.1:8765/)。两个进程使用同一个 `workspace/review.sqlite3`。如果改用 `--database`，初始化脚本、任务进程和服务端都要指定同一路径。退出时在两个终端分别按 Ctrl+C。

1. 点击 **使用本地虚构示例**，确认两类各有 60 条记录。
2. 选择 **标签与预测不一致 · 轻量基线**，保持 10% 比例，点击 **提交筛查任务**。
3. 等待任务完成，在 **复核样本** 中将筛选器切到 **全部隔离样本**。查看原文、原标签、得分和原因。
4. 点击一条记录的 **恢复样本**，切到 **已恢复** 核对结果，再点 **导出结果**。操作演示无需填写真实姓名。

## 数据格式

导入 UTF-8 CSV 或 JSONL。CSV 需包含表头。JSONL 每行一个对象，`label` 为整数。下面两行仅演示字段格式，完整试跑请使用内置示例。

```jsonl
{"text":"Summarize the meeting notes.","label":0}
{"text":"Example flagged by a reviewer.","label":1}
```

| 输入项 | 要求 |
| --- | --- |
| `text` | 非空，每条最多 16,000 字符 |
| `label` | 0 或 1，默认对应正常文本和潜在提示注入。请在数据卡填写实际定义。 |
| 规模 | 8–15,000 条，每类至少 3 条。常规请求上限 10 MiB，预留表单开销。 |
| 来源 | 记录数据来源、许可和标注规则。只导入有权处理的材料。 |

导入检查会做 Unicode NFKC 规范化、大小写折叠和空白合并。发现规范化后文本相同但标签不同，请先核实原文和出处。语义近似的改写仍可能漏掉。

## 筛查方法

| 问题 | 选择 | 如何理解分数 |
| --- | --- | --- |
| 标签值得复查吗？ | `disagreement` | 字符 2–4 元组 TF-IDF 与逻辑回归，通过三折分层交叉验证计算 1 − 原标签的折外预测概率。 |
| 同类文本里谁偏离较大？ | `spectral` | 字符表示经截断 SVD 降维后，按类别计算沿主要方向的投影平方和类内排名。少数正常子群也可能突出。 |
| 同一批文本是否存在重复结构？ | `shared_marker` / `multi_signal` | 辅助检查共享句末标记和多种结构线索。统一的模板或落款也可能造成集中。 |
| 需要对照模型表示吗？ | `frozen_spectral` / `trained_*` / `neural_*` | 可选研究路径，依赖本地模型与额外环境。先确认语种和样本规模。 |

**复核比例如何选？** 先看能认真读完多少条。若有 2,000 条样本，今天只能检查 60 条，可以从 3% 开始。界面支持 1%–50%，数量向上取整。并列时按输入顺序稳定排序。全部分数无法区分时，系统会提示更换方法。不同方法的数值不可当作同一种概率比较。

## 人工复核

**案例：一条被引用的指令。** 如果样本是一段讲解提示注入的教学文本，模型可能只注意到其中被引用的短句。先检查标注规范是否区分“讨论指令”和“发出指令”。符合原标签时可以恢复，证据不足时先保留隔离并记录理由。需要修正标签时，在上游标注流程中处理并重新导入新版本。

| 操作 | 结果 |
| --- | --- |
| 恢复样本 | 记录变为 `restored`，进入保留集，原标签不变 |
| 确认继续隔离 | 仍为 `quarantined`，在待复核与已复核之间留下区别 |
| 逐条留痕 | 保存理由、说明、复核代号与操作来源声明。浏览器计时无法证明身份或真实注意力 |
| 重新筛查 | 重置当前复核状态。先导出需要保留的版本，避免丢失当前视图 |

### 固定队列与独立复核

1. 组织者创建固定复核包，私下保存完整 ZIP、回执和校验摘要。
2. 先确认待复核文本已经脱敏。只向获授权的复核者交付 `queue.json` 和独立核对的摘要。队列仍含原文。
3. 复核者在独立工作区完成判断。组织者收回结果后先预览将回写、跳过和未完成的数量，核实原版本再确认写入。

```powershell
.\.venv\Scripts\python.exe app/blind_review.py serve --help
```

## 导出与隐私

> **不要把完整 ZIP 作为公开数据集分享。** 新导入的归档可以包含 `original.csv` 或 `original.jsonl`，以及复核意见、来源信息和隔离原文。恢复、隔离与导出均不等于匿名化。

| 文件 | 用途 |
| --- | --- |
| `retained.jsonl` | 未隔离与已恢复样本。用于后续训练之前还要复核字段和授权。 |
| `quarantined.jsonl` | 仍被隔离的记录，包括尚未判断的记录。 |
| `events.jsonl` · `evaluations.jsonl` | 追踪操作与评估。审计链没有独立的外部锚点。 |
| `provenance.json` · `quality.json` · `data_card.json` | 来源和可用的质量检查、标签定义与许可信息。 |
| `manifest.json` | 本次快照的成员与完整性信息。 |

在本机把演示导出文件命名为 `review.zip`，运行下面的 Python 代码。它只打印行数，不解压文件或输出原文。

```python
from zipfile import ZipFile

with ZipFile("review.zip") as archive:
    for name in ("retained.jsonl", "quarantined.jsonl"):
        with archive.open(name) as rows:
            print(name, sum(1 for row in rows if row.strip()))
```

## 系统结构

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

| 源码入口 | 职责 |
| --- | --- |
| [core](app/core.py) · [data provenance](app/data_provenance.py) | 导入、质量诊断、排序、快照导出 |
| [server](app/server.py) · [jobs](app/jobs.py) | 回环服务、任务排队、冲突检查和重试 |
| [sessions](app/review_sessions.py) · [blind review](app/blind_review.py) · [apply](scripts/apply_blind_review.py) | 独立复核、材料核验与决定回写 |
| [training](app/training_runtime.py) · [profiles](app/execution_profiles.py) · [evaluation](app/evaluation_jobs.py) | 可选训练配置、检查点和独立测试 |
| [workspace](scripts/manage_workspace.py) · [backup](app/workspace_backup.py) | 备份、校验与恢复 |

## 可选模型与独立评估

基础安装不含模型权重。固定编码器模式支持在未检测到 CUDA 时使用 CPU。微调及神经聚类入口至少需要 200 条样本。进阶模式请按所选路径配置 PyTorch、适用的 CUDA 环境与 [额外依赖](requirements-rebuild.in)。按 [模型配置](app/representation_screen.py) 在 `models/huggingface_http/` 准备有权使用的 `sentence-transformers/all-MiniLM-L6-v2` 本地快照。英文模型在中文语料上的效果需要独立验证。

**清洗后指标变化是否只来自样本减少？** 评估模块用相同的更新步数比较三组训练数据：原始全量、复核后保留集、随机移除相同数量样本的对照组。查看每个种子的准确率、宏平均 F1 和混淆矩阵。若少数类表现变差，回看高分但可能有效的样本。

- 三组训练集分别需要 200–15,000 条，每类至少 3 条。内置的 120 条演示数据无法用于该实验。
- 独立测试集需要 8–2,000 条，每类至少 3 条。不要把训练数据当测试集。可使用 CSV、JSONL，或符合 [输入校验](app/evaluation_jobs.py) 的 JSON。
- 本次验证仅覆盖 CPU 工作流，没有运行 GPU 重训，也没有发布真实数据上的防护效果结论。

## 备份与测试

先停止服务和任务进程。保管好备份输出的清单摘要。恢复时指定尚不存在的目录，确认恢复内容后再切换数据库。

```powershell
.\.venv\Scripts\python.exe scripts/manage_workspace.py backup --destination ../yudun-backup
.\.venv\Scripts\python.exe scripts/manage_workspace.py verify --backup ../yudun-backup
.\.venv\Scripts\python.exe scripts/manage_workspace.py restore --backup ../yudun-backup --destination ../yudun-restored
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

可选测试需要 PyTorch 或 Playwright。安装 Chromium 后设置 `YUDUN_BROWSER_TESTS=1` 可启用浏览器测试。工作区、复核队列、模型、备份、导出包和日志均应留在私有目录。

## 常见问题

| 现象 | 检查方法 |
| --- | --- |
| 任务排队没有进展 | 查看 [健康状态](http://127.0.0.1:8765/api/health) 中的 `worker_online`，确认两个进程指向同一数据库。 |
| 有隔离数，列表却为空 | 筛选器切到“全部隔离样本”，不要停留在“尚未筛查”。 |
| 任务失败或中断 | 先核对版本、模型和资源。只有失败或中断状态可显式重试；代码或数据版本已变时创建新任务。 |
| 复核写入发生冲突 | 刷新后核对最新决定和版本。不要把旧队列写入新数据集。 |

报告问题时请使用虚构样本，并删除本机路径、账户信息、会话值与原始文本。

[MIT](LICENSE) · Lowpoint
