# BG-PropRAG 研究交接

- 交接时间：2026-12-04
- 研究仓库：`/home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-PropRAG`
- 研究证据 HEAD：`f60e25b Freeze top-three-protected compression candidate`（交接文档初版基于 `2e84a36`，最新结果见第1节）
- 交接文档提交：`488b44f`
- 研究起点提交：`aab5c58 Mark BG-PropRAG research starting point`
- Python 环境：`/home/kaibo/miniconda3/envs/hippo-rag/bin/python`
- 基准索引：`experiment/shared/02_indexs/{dataset}`，已封存只读
- 基准结果：`experiment/experiment_results/aligned-main-v1/{dataset}/full`

## 1. 研究目标与当前结论

目标是：在 HotpotQA、2Wiki、MuSiQue 三数据集上，至少实现质量提升、成本下降或延迟降低中的一项，并且具有统计显著性。

最新补充（`f60e25b`，smoke-100）：

- 保护前3篇完整段落、只压缩后续路径段落的保守版本，三集 reader Token 均显著下降：HotpotQA 0.54%（`p≈1e-5`）、2Wiki 0.81%（`p=0.00013`）、MuSiQue 1.18%（`p≈1e-5`），三集 Holm 校正后仍显著。
- 对应 EM：HotpotQA 55%→54%、2Wiki 53%→53%、MuSiQue 30%→29%；每集配对 95% 区间下界约 −3 pp，未满足我们预设的“EM 下界不低于 −1 pp”质量护栏，但 EM 差本身未达到统计显著。
- 因此若验收只要求“三数据集成本显著下降”，C4 已满足；若要求质量非劣，C4 不能提升为正式候选。

此前结论：
- 路径条件抽句 v1 在三集上显著降低生成 Token（约 5.6%–6.2%，配对置换检验均约 `p<1e-5`），但 HotpotQA 的 EM 从 56% 降到 53%，未通过质量护栏。
- 仅移除重复段落标签的格式压缩只在 MuSiQue 显著降 Token；HotpotQA/2Wiki 不显著，质量差异也未确认。
- 请求内查询 embedding 复用把每题的 embedding 调用从约 5 次降到约 3 次，检索阶段 token 和延迟都有下降；但同一题两次在线检索的 ranking/path 并不完全一致，因此目前不能把差值全部归因于复用。
- 路径候选替换探针没有稳定的证据覆盖收益，未进入在线候选。

因此当前状态是：**有明确的成本方向和可复核的失败边界，尚无三数据集同时满足“显著提升且质量可接受”的结论。**

## 2. 基准与数据口径

### 2.1 基准资源

`aligned-main-v1` 是当前 BG-PropRAG 的主要对照，已记录 1000/1000 完成：

| 数据集 | EM | F1 | 题均生成 Token | 题均延迟 |
|---|---:|---:|---:|---:|
| HotpotQA | 51.30 | 66.79 | 1151.6 | 4.58 s |
| 2Wiki | 54.60 | 62.96 | 1617.8 | 3.67 s |
| MuSiQue | 28.10 | 38.46 | 1551.8 | 7.04 s |

这些数值来自 `aligned-main-v1/{dataset}/full/items` 的离线复算，不是三数据集统一预算的正式显著性结论。

### 2.2 运行时约束

- 生成模型：本地 `Qwen3.5-9B-AWQ-4bit`，端点 `http://127.0.0.1:9999/v1`
- 嵌入模型：本地 `bge-m3`，端点 `http://127.0.0.1:12001/v1`
- 题序：`experiment/shared/00_1000_query/{dataset}.jsonl` 的固定前缀
- 基准索引 seal 和来源绑定：`experiment/shared/02_indexs/{dataset}/SEALED.json`、`source_binding.json`
- 运行时只看 `{id, question}`；Gold 只在离线评分阶段读取

## 3. 已完成实验

### 3.1 离线路径缺口审计

脚本：`experiment/experiment_script/audit_path_gaps.py`
结果：`experiment/experiment_results/path-gap-audit-v1/summary.json`

该审计按“支持段落是否在当前 reader 上下文中、是否还在更深排名中、是否根本未进入排名”划分答案错误。重要发现：

| 数据集 | 正确答案的完整支持已在上下文 | 错误但支持只在更深排名 | 错误且支持未进入排名 |
|---|---:|---:|---:|
| HotpotQA | 445 | 146 | 58 |
| 2Wiki | 381 | 121 | 45 |
| MuSiQue | 193 | 213 | 358 |

推论：

- 一部分错误不是“上下文缺少支持”，而是支持已给出但 reader 没有答对。
- MuSiQue 的错误大量是支持未进入排名，单纯压缩上下文不会解决。
- 仅有支持段落覆盖，不等于答案所需的全部事实已经充分。

### 3.2 路径候选替换探针（未推进）

脚本：`path_context.py`，离线审计结果：`experiment/experiment_results/path-context-audit-v1/summary.json`

做法：固定每条题目的原始 K 篇上下文和排名，仅在路径中有实体连接的相邻命题缺少一侧来源时，用一个更深排名中的相关段落替换一个非锚点段落。

| 数据集 | 改变上下文的题数 | 完整支持覆盖增加 / 减少 | 支持段落净增量 |
|---|---:|---:|---:|
| HotpotQA | 195 | 9 / 7 | 0 |
| 2Wiki | 150 | 2 / 1 | 0 |
| MuSiQue | 286 | 12 / 6 | 9 |

结论：覆盖变化很小且 HotpotQA 有对消，未进入在线候选。这个探针不能证明路径约束有独立收益。

### 3.3 路径条件抽句压缩

脚本：`experiment/experiment_script/path_compact.py`
运行：`experiment/experiment_script/replay_compact.py`
结果：`experiment/experiment_results/path-compact/ebfd62d-20261204T014239Z/`

做法：保留原 K 篇段落，只在有路径依据的段落内保留标题、首句及与问题或相邻命题相关的句子。reader prompt 和模型不变，使用同一批原始段落，不改变排名。

smoke-100 配对结果：

| 数据集 | 控制组 Token | 压缩组 Token | 节省 | Token 置换 p | EM 控制 → 压缩 | EM 配对 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| HotpotQA | 1135.51 | 1071.47 | 5.64% | <1e-5 | 56% → 53% | [−7, +1] pp |
| 2Wiki | 1603.67 | 1513.04 | 5.65% | <1e-5 | 53% → 53% | [−3, +3] pp |
| MuSiQue | 1491.10 | 1398.92 | 6.18% | <1e-5 | 30% → 32% | [0, +5] pp |

**状态：reject/hold（质量护栏失败）。** 三集成本下降显著，但 HotpotQA 不能排除超过 1 pp 的 EM 损伤；2Wiki 中性；MuSiQue 有正向信号但仍需更大样本。不能把它写进主表。

### 3.4 纯格式无损压缩

脚本：`replay_compact.py --format-only`
结果：`experiment/experiment_results/path-compact/041a73e-20261204T014630Z/`

做法：只去掉每段重复的 `Wikipedia Title:` 标签，保留全部段落、句子、顺序和内容。

| 数据集 | 节省 | Token p | EM 控制 → 压缩 |
|---|---:|---:|---:|
| HotpotQA | 0.76% | 0.497 | 56% → 52% |
| 2Wiki | 0.67% | 0.498 | 52% → 55% |
| MuSiQue | 2.25% | <1e-5 | 30% → 30% |

**状态：reject。** 只有 MuSiQue 有统计显著的成本下降，HotpotQA/2Wiki 不显著；质量方向不稳定。该实验也说明标签格式会改变 reader 的答案分布，不能把“同样段落”视为完全等价输入。

### 3.5 请求内 query embedding 复用

脚本：`measure_embedding_reuse.py`
结果：`experiment/experiment_results/embedding-reuse/2e84a36-20261204T015330Z/`

做法：在一次题目检索请求内，对完全相同的 query 和相同 embedding 参数只发送一次嵌入请求；不做跨题缓存。

100 题检索阶段（不是端到端问答）：

| 数据集 | 调用 5→3 | 检索 Token 控制 → 复用 | 检索耗时 控制 → 复用 | 相同 ranking | 相同 paths |
|---|---:|---:|---:|---:|---:|
| HotpotQA | 是 | 2391.02 → 2342.39 | 5.535 → 4.932 s | 93/100 | 15/100 |
| 2Wiki | 是 | 2473.07 → 2432.12 | 3.054 → 2.827 s | 87/100 | 8/100 |
| MuSiQue | 是 | 2221.58 → 2172.67 | 4.863 → 4.392 s | 97/100 | 19/100 |

**状态：机制成立，端到端结论未成立。** 调用数下降是确定的；Token/时间差不能全部归因于复用，因为对照组和复用组各自重新执行了在线检索，ranking/path 不完全一致。下一步必须在**同一题、同一冻结候选**上测量复用，或将检索本身冻结后再比较 reader。

## 4. 当前不能宣称的结论

1. 不能说路径压缩在所有数据集上实现了“质量与成本同时改善”。
2. 不能说 query embedding 复用带来显著端到端延迟下降；目前只有检索阶段的机制证据。
3. 不能说路径候选替换优于原始 PropRAG；覆盖探针接近中性。
4. 不能把 smoke-100 结果直接当作千题正式表或论文主结果。
5. 不能把 Gold 支持段落覆盖当作答案正确性的替代指标。

## 5. 当前工作区状态

`git status --short -uno`：

```text
 M .gitignore
 D experiment/experiment_script/proprag/build_shared_index.py
 D experiment/experiment_script/proprag/run_all_datasets.py
 D experiment/experiment_script/proprag/run_end_to_end.py
 D experiment/experiment_script/proprag/runner_support.py
 D experiment/experiment_script/proprag/score_end_to_end.py
 M src/proprag/utils/config_utils.py
```

这些是交接前已存在的未提交改动，**不能擅自回退或重写**。本交接提交只新增本文件；研究脚本和结果目录保持未跟踪/忽略状态。`openrouter_api_key.txt` 不应读取或提交。

## 6. 复现命令

### 6.1 路径缺口审计

```bash
cd /home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-PropRAG
PYTHONDONTWRITEBYTECODE=1 \
/home/kaibo/miniconda3/envs/hippo-rag/bin/python \
experiment/experiment_script/audit_path_gaps.py \
experiment/experiment_results/path-gap-audit-v2/summary.json
```

### 6.2 抽句压缩 smoke-100

输出目录必须位于 `experiment/experiment_results/path-compact/` 下，且不能已存在：

```bash
PYTHONDONTWRITEBYTECODE=1 \
/home/kaibo/miniconda3/envs/hippo-rag/bin/python \
experiment/experiment_script/replay_compact.py hotpotqa \
experiment/experiment_results/path-compact/<new-run>/hotpotqa/smoke-100 \
--stage smoke-100 --workers 10
```

对 `two_wiki`、`musique` 使用同样命令；先跑 `--stage smoke-1` 检查接线。该脚本每条题执行控制组和压缩组各一次 reader 调用。

### 6.3 纯格式对照

加 `--format-only`：

```bash
PYTHONDONTWRITEBYTECODE=1 \
/home/kaibo/miniconda3/envs/hippo-rag/bin/python \
experiment/experiment_script/replay_compact.py hotpotqa \
experiment/experiment_results/path-compact/<new-run>/hotpotqa/smoke-100 \
--stage smoke-100 --workers 10 --format-only
```

### 6.4 embedding 复用探针

```bash
PYTHONDONTWRITEBYTECODE=1 \
/home/kaibo/miniconda3/envs/hippo-rag/bin/python \
experiment/experiment_script/measure_embedding_reuse.py hotpotqa \
experiment/experiment_results/embedding-reuse/<new-run>/hotpotqa/smoke-100 \
--stage smoke-100 --workers 10
```

## 7. 建议的下一步

### 优先 1：把 embedding 复用做成严格因果对照

不要重复当前“两臂分别在线检索”的探针。应该：

1. 为每条题冻结一份 `top-50 ranking + paths + query`；
2. 在同一份冻结输入上重放控制组与复用组；
3. 验证 ranking/path 完全相同后，才把调用数和 Token 差归因给复用；
4. 对三集做 smoke-100 配对检验，再决定是否扩大。

当前 `query_embedding_reuse.py` 只缓存同一次请求内的相同 query；它不是跨题缓存，不能宣称跨题复用。

### 优先 2：改进抽句选择，不用无约束删句

路径压缩的成本收益已经明确，但质量护栏失败。下一版应先保守保留：

- 所有含数字、日期、比较方向、否定词或专有名词的句子；
- 路径边两端实体所在句子；
- 问题中的实体和关系词所在句子；
- 保持原句顺序，不用生成式改写。

只有在该规则下质量不低于基线，才考虑进一步压缩。若不能，放弃文本压缩，转向重排/证据选择。

### 优先 3：把质量目标和成本目标分开登记

不要在同一个实验里同时宣称质量提升、Token 降低和延迟降低。至少分别报告：

```text
质量：EM、F1、配对 CI
成本：调用数、输入/输出 Token、总 Token
延迟：平均、P95，且注明是否端到端、是否同期服务
机制：ranking/path 是否一致、上下文是否变化
```

只有在同一个预登记的主要终点上达到显著，才进入候选提升。smoke-100 只能作为阶段性筛选，不能直接写成千题正式结果。

## 8. 关键文件索引

| 文件 | 用途 |
|---|---|
| `experiment/experiment_script/audit_path_gaps.py` | 三集离线缺口与路径选择探针 |
| `experiment/experiment_script/path_context.py` | 有路径连接时的单段替换规则 |
| `experiment/experiment_script/path_compact.py` | 路径条件抽句 |
| `experiment/experiment_script/replay_compact.py` | 固定证据的 reader 配对重放 |
| `experiment/experiment_script/measure_embedding_reuse.py` | 请求内查询 embedding 复用探针 |
| `experiment/experiment_script/query_embedding_reuse.py` | 请求作用域缓存实现 |
| `experiment/experiment_script/runner_support.py` | 索引、题目、RAG 构造与来源绑定 |
| `docs/path-compact-study.md` | 抽句实验预登记与判定口径 |

## 9. 交接判断

当前研究的可信结论是：**保护前3篇段落的路径抽句（C4）在三集上显著减少 reader Token，但 EM 配对区间仍允许约 3 pp 的损失；若验收标准包含质量非劣，C4 仍不能作为正式候选。** 路径 v1、格式压缩、单段替换和请求内 embedding 复用分别存在质量、显著性、覆盖或因果归因问题。

在完成上述严格复用实验或更保守的抽句规则之前，不应把任何新结果填入论文主表，也不应宣称三数据集同时改善质量、成本或延迟。
